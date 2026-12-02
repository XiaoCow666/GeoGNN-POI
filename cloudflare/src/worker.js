/**
 * Cloudflare Worker for GeoGNN-POI (Edge Inference + D1 Persistence + Static Assets)
 */

const EARTH_RADIUS_KM = 6371.0088;
const COOKIE_NAME = "poi_session";
const TOKEN_TTL_SEC = 7 * 24 * 3600;
const PBKDF2_ITERS = 100000;

const enc = new TextEncoder();
const dec = new TextDecoder();

// ---------------- Helpers: JSON, Crypto, Auth ----------------

function jsonRes(data, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...extraHeaders,
    },
  });
}

function nowUtcStr() {
  return new Date().toISOString().slice(0, 19).replace("T", " ");
}

function toHex(buf) {
  return Array.from(new Uint8Array(buf))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function fromHex(hex) {
  const bytes = new Uint8Array(hex.length / 2);
  for (let i = 0; i < bytes.length; i++) {
    bytes[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return bytes;
}

function b64UrlEncode(bytes) {
  let bin = "";
  for (let i = 0; i < bytes.length; i++) {
    bin += String.fromCharCode(bytes[i]);
  }
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function b64UrlDecode(str) {
  const padded = str.replace(/-/g, "+").replace(/_/g, "/") + "=".repeat((4 - (str.length % 4)) % 4);
  const bin = atob(padded);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

async function timingSafeStrEqual(a, b) {
  const [ha, hb] = await Promise.all([
    crypto.subtle.digest("SHA-256", enc.encode(a)),
    crypto.subtle.digest("SHA-256", enc.encode(b)),
  ]);
  return crypto.subtle.timingSafeEqual(ha, hb);
}

async function hashPassword(password) {
  const salt = new Uint8Array(16);
  crypto.getRandomValues(salt);
  const key = await crypto.subtle.importKey("raw", enc.encode(password), "PBKDF2", false, ["deriveBits"]);
  const bits = await crypto.subtle.deriveBits(
    { name: "PBKDF2", salt, iterations: PBKDF2_ITERS, hash: "SHA-256" },
    key,
    256
  );
  return `pbkdf2_sha256$${PBKDF2_ITERS}$${toHex(salt)}$${toHex(bits)}`;
}

async function verifyPassword(password, storedHash) {
  try {
    const parts = storedHash.split("$");
    if (parts.length !== 4 || parts[0] !== "pbkdf2_sha256") return false;
    const iters = parseInt(parts[1], 10);
    if (!Number.isFinite(iters) || iters < 1 || iters > PBKDF2_ITERS) return false;
    const salt = fromHex(parts[2]);
    const expectedHex = parts[3];

    const key = await crypto.subtle.importKey("raw", enc.encode(password), "PBKDF2", false, ["deriveBits"]);
    const bits = await crypto.subtle.deriveBits(
      { name: "PBKDF2", salt, iterations: iters, hash: "SHA-256" },
      key,
      256
    );
    return await timingSafeStrEqual(toHex(bits), expectedHex);
  } catch {
    return false;
  }
}

async function signHmacHex(secret, message) {
  const key = await crypto.subtle.importKey(
    "raw",
    enc.encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
  const sig = await crypto.subtle.sign("HMAC", key, enc.encode(message));
  return toHex(sig);
}

async function createSessionToken(user, secret) {
  const payload = {
    uid: Number(user.user_id),
    usr: String(user.username),
    role: String(user.role),
    exp: Math.floor(Date.now() / 1000) + TOKEN_TTL_SEC,
  };
  const b64 = b64UrlEncode(enc.encode(JSON.stringify(payload)));
  const sig = await signHmacHex(secret, b64);
  return `${b64}.${sig}`;
}

async function verifySessionToken(token, secret) {
  try {
    const dotIdx = token.lastIndexOf(".");
    if (dotIdx <= 0) return null;
    const b64 = token.slice(0, dotIdx);
    const sig = token.slice(dotIdx + 1);
    const expected = await signHmacHex(secret, b64);
    if (!(await timingSafeStrEqual(sig, expected))) return null;
    const payload = JSON.parse(dec.decode(b64UrlDecode(b64)));
    if (Number(payload.exp || 0) < Math.floor(Date.now() / 1000)) return null;
    return payload;
  } catch {
    return null;
  }
}

function parseCookies(request) {
  const raw = request.headers.get("Cookie") || "";
  const out = {};
  for (const part of raw.split(";")) {
    const idx = part.indexOf("=");
    if (idx > 0) {
      out[part.slice(0, idx).trim()] = part.slice(idx + 1).trim();
    }
  }
  return out;
}

async function getCurrentUser(request, env) {
  if (!env.SESSION_SECRET) {
    throw new Error("SESSION_SECRET binding is missing");
  }
  const authHeader = request.headers.get("Authorization") || "";
  let token = "";
  if (authHeader.toLowerCase().startsWith("bearer ")) {
    token = authHeader.slice(7).trim();
  } else {
    token = parseCookies(request)[COOKIE_NAME] || "";
  }
  if (!token) return null;

  const payload = await verifySessionToken(token, env.SESSION_SECRET);
  if (!payload) return null;

  const row = await env.DB.prepare(
    "SELECT user_id, username, role FROM users WHERE user_id = ?"
  )
    .bind(payload.uid)
    .first();
  return row || null;
}

// ---------------- Helpers: Asset Loaders & Geospatial ----------------

async function fetchEdgeJson(env, relPath) {
  const resp = await env.ASSETS.fetch(new Request(`https://assets.local/edge-data/${relPath}`));
  if (!resp.ok) {
    throw new Error(`Missing edge asset: ${relPath} (${resp.status})`);
  }
  return await resp.json();
}

async function fetchEdgeFloat32(env, relPath) {
  const resp = await env.ASSETS.fetch(new Request(`https://assets.local/edge-data/${relPath}`));
  if (!resp.ok) {
    throw new Error(`Missing edge binary: ${relPath} (${resp.status})`);
  }
  const buf = await resp.arrayBuffer();
  return new Float32Array(buf);
}

function haversineKm(lat1, lon1, lat2, lon2) {
  const toRad = Math.PI / 180.0;
  const rlat1 = lat1 * toRad;
  const rlon1 = lon1 * toRad;
  const rlat2 = lat2 * toRad;
  const rlon2 = lon2 * toRad;
  const dlat = rlat2 - rlat1;
  const dlon = rlon2 - rlon1;
  const s1 = Math.sin(dlat * 0.5);
  const s2 = Math.sin(dlon * 0.5);
  let a = s1 * s1 + Math.cos(rlat1) * Math.cos(rlat2) * s2 * s2;
  if (a > 1.0) a = 1.0;
  if (a < 0.0) a = 0.0;
  return EARTH_RADIUS_KM * 2.0 * Math.asin(Math.sqrt(a));
}

function computeAdaptiveBeta(alpha, userDensity, medianDensity) {
  const d = Math.max(userDensity, 1.0);
  const m = Math.max(medianDensity, 1.0);
  const ratio = Math.pow(Math.log1p(d) / Math.log1p(m), 0.6);
  const scale = Math.min(1.45, Math.max(0.65, ratio));
  return alpha * scale;
}

function computeDecay(distKm, mode, alpha, userDensity, medianDensity) {
  const d = Math.max(distKm, 0.0);
  if (mode === "exponential") return Math.exp(-alpha * d);
  if (mode === "powerlaw") return Math.pow(1.0 + d, -alpha);
  if (mode === "gaussian") {
    const sigma = Math.max(alpha, 1e-4);
    return Math.exp(-(d * d) / (2.0 * sigma * sigma));
  }
  if (mode === "adaptive") {
    const beta = computeAdaptiveBeta(alpha, userDensity, medianDensity);
    return Math.pow(1.0 + d, -beta);
  }
  throw new Error(`Unsupported decay_type: ${mode}`);
}

function roundNum(val, digits) {
  const p = Math.pow(10, digits);
  return Math.round(val * p) / p;
}

// ---------------- Route Handlers ----------------

async function handleRecommend(request, env, user) {
  const body = await request.json();
  const userIdx = Number(body.user_idx ?? 0);
  const modelName = String(body.model_name ?? "gcn_spatial");
  const decayType = String(body.decay_type ?? "powerlaw");
  const decayAlpha = Number(body.decay_alpha ?? 0.35);
  const weightGeo = Math.min(1.0, Math.max(0.0, Number(body.weight_geo ?? 0.09)));
  const topK = Math.min(30, Math.max(3, Number(body.top_k ?? 10)));
  const customLat = body.custom_lat !== null && body.custom_lat !== undefined ? Number(body.custom_lat) : null;
  const customLon = body.custom_lon !== null && body.custom_lon !== undefined ? Number(body.custom_lon) : null;
  const saveHistory = body.save_history !== false;

  if (!["exponential", "powerlaw", "gaussian", "adaptive"].includes(decayType)) {
    return jsonRes({ detail: `Unsupported decay_type: ${decayType}` }, 400);
  }
  if (!(decayAlpha > 0 && decayAlpha <= 20)) {
    return jsonRes({ detail: "decay_alpha must be in (0, 20]" }, 400);
  }

  const [meta, users, pois] = await Promise.all([
    fetchEdgeJson(env, "meta.json"),
    fetchEdgeJson(env, "users.json"),
    fetchEdgeJson(env, "pois.json"),
  ]);

  if (!Number.isInteger(userIdx) || userIdx < 0 || userIdx >= users.length) {
    return jsonRes({ detail: `Invalid user_idx: ${userIdx}` }, 400);
  }
  const modelMeta = meta.models.find((m) => m.key === modelName);
  if (!modelMeta) {
    return jsonRes({ detail: `Unknown model: ${modelName}` }, 400);
  }

  const chunkId = Math.floor(userIdx / 100);
  const [emb, trajChunk] = await Promise.all([
    fetchEdgeFloat32(env, `emb_${modelName}.bin`),
    fetchEdgeJson(env, `traj/chunk_${chunkId}.json`),
  ]);

  const uRow = users[userIdx];
  const isCustom = customLat !== null && customLon !== null && Number.isFinite(customLat) && Number.isFinite(customLon);
  const anchorLat = isCustom ? customLat : uRow.anchor_lat;
  const anchorLon = isCustom ? customLon : uRow.anchor_lon;

  // User preferences from D1 if authenticated
  const blockedSet = new Set();
  const favSet = new Set();
  if (user) {
    const prefRows = await env.DB.prepare(
      "SELECT poi_idx, pref_type FROM poi_preferences WHERE user_id = ?"
    )
      .bind(user.user_id)
      .all();
    for (const pr of prefRows.results || []) {
      if (pr.pref_type === "blocked") blockedSet.add(Number(pr.poi_idx));
      else if (pr.pref_type === "favorite") favSet.add(Number(pr.poi_idx));
    }
  }

  // Test ground truth set
  const gtSet = new Set();
  const uTraj = trajChunk[String(userIdx)] || { te: [] };
  for (const row of uTraj.te || []) {
    gtSet.add(Number(row[0]));
  }

  const numUsers = meta.num_users;
  const numPois = meta.num_pois;
  const dim = meta.embed_dim;
  const uBase = userIdx * dim;
  const pStart = numUsers * dim;

  const rawInterest = new Float64Array(numPois);
  const distances = new Float64Array(numPois);
  let sMin = Infinity;
  let sMax = -Infinity;
  let customLocalDensity = 0.0;

  const lats = pois.lats;
  const lons = pois.lons;
  const checkins = pois.checkins;

  for (let p = 0; p < numPois; p++) {
    let dot = 0.0;
    const pOff = pStart + p * dim;
    for (let d = 0; d < dim; d++) {
      dot += emb[uBase + d] * emb[pOff + d];
    }
    rawInterest[p] = dot;
    if (dot < sMin) sMin = dot;
    if (dot > sMax) sMax = dot;

    const dk = haversineKm(anchorLat, anchorLon, lats[p], lons[p]);
    distances[p] = dk;
    if (isCustom && dk <= 1.0) {
      customLocalDensity += checkins[p];
    }
  }

  const localDensity = isCustom ? customLocalDensity : uRow.anchor_density;
  const medianDensity = meta.median_density;
  const denom = sMax - sMin > 1e-12 ? sMax - sMin : 1.0;

  const normInterest = new Float64Array(numPois);
  const geoDecay = new Float64Array(numPois);
  const fusedScores = new Float64Array(numPois);

  for (let p = 0; p < numPois; p++) {
    const ni = sMax - sMin > 1e-12 ? (rawInterest[p] - sMin) / denom : 0.0;
    const gd = computeDecay(distances[p], decayType, decayAlpha, localDensity, medianDensity);
    normInterest[p] = ni;
    geoDecay[p] = gd;
    fusedScores[p] = (1.0 - weightGeo) * ni + weightGeo * gd;
  }

  for (const bp of blockedSet) {
    if (bp >= 0 && bp < numPois) {
      normInterest[bp] = -1e9;
      fusedScores[bp] = -1e9;
    }
  }

  const indices = Array.from({ length: numPois }, (_, i) => i);
  const pureOrder = indices.slice().sort((a, b) => normInterest[b] - normInterest[a] || a - b);
  const fusedOrder = indices.slice().sort((a, b) => fusedScores[b] - fusedScores[a] || a - b);

  const pureRankLookup = new Int32Array(numPois);
  for (let i = 0; i < numPois; i++) {
    pureRankLookup[pureOrder[i]] = i + 1;
  }

  const formatItems = (order, isFused) => {
    const items = [];
    for (let r = 0; r < topK; r++) {
      const p = order[r];
      const rankPos = r + 1;
      const catName = meta.categories[pois.cat_idx[p]] || "Unknown";
      items.push({
        rank: rankPos,
        poi_idx: p,
        venue_id: pois.venue_ids[p],
        name: `${catName} #${p}`,
        category: catName,
        lat: lats[p],
        lon: lons[p],
        region_type: pois.regions[p] === 1 ? "dense" : "sparse",
        distance_km: roundNum(distances[p], 3),
        interest_score: roundNum(Math.max(normInterest[p], 0.0), 4),
        geo_score: roundNum(geoDecay[p], 4),
        final_score: roundNum(isFused ? fusedScores[p] : Math.max(normInterest[p], 0.0), 4),
        rank_delta: isFused ? pureRankLookup[p] - rankPos : 0,
        hit_test: gtSet.has(p),
        is_favorite: favSet.has(p),
        total_checkins: checkins[p],
      });
    }
    return items;
  };

  const pureItems = formatItems(pureOrder, false);
  const fusedItems = formatItems(fusedOrder, true);
  const pureAvgDist = roundNum(pureItems.reduce((acc, it) => acc + it.distance_km, 0) / topK, 3);
  const fusedAvgDist = roundNum(fusedItems.reduce((acc, it) => acc + it.distance_km, 0) / topK, 3);
  const pureHits = pureItems.filter((it) => it.hit_test).length;
  const fusedHits = fusedItems.filter((it) => it.hit_test).length;

  const result = {
    user_idx: userIdx,
    user_region: uRow.region_type,
    model_name: modelName,
    decay_type: decayType,
    decay_alpha: decayAlpha,
    weight_geo: weightGeo,
    top_k: topK,
    anchor: {
      lat: anchorLat,
      lon: anchorLon,
      is_custom: isCustom,
      local_density: roundNum(localDensity, 1),
    },
    summary: {
      pure_avg_dist_km: pureAvgDist,
      fused_avg_dist_km: fusedAvgDist,
      dist_reduction_pct: roundNum(((pureAvgDist - fusedAvgDist) / Math.max(pureAvgDist, 1e-6)) * 100.0, 2),
      pure_hits: pureHits,
      fused_hits: fusedHits,
      test_ground_truth_count: gtSet.size,
      blocked_filtered_count: blockedSet.size,
    },
    pure_top_k: pureItems,
    fused_top_k: fusedItems,
    saved_log_id: null,
  };

  if (user && saveHistory) {
    const ins = await env.DB.prepare(
      `INSERT INTO recommendation_logs
       (user_id, target_dataset_user_idx, model_name, decay_type, decay_alpha, weight_geo, top_k,
        anchor_lat, anchor_lon, pure_avg_dist, fused_avg_dist, result_json, created_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
    )
      .bind(
        user.user_id,
        userIdx,
        modelName,
        decayType,
        decayAlpha,
        weightGeo,
        topK,
        anchorLat,
        anchorLon,
        pureAvgDist,
        fusedAvgDist,
        JSON.stringify(result),
        nowUtcStr()
      )
      .run();
    result.saved_log_id = ins.meta?.last_row_id ?? null;
  }

  return jsonRes(result);
}

// ---------------- Main Worker Fetch Entrypoint ----------------

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const path = url.pathname;
    const method = request.method.toUpperCase();

    try {
      // Prevent external direct fetches of raw edge-data files
      if (path.startsWith("/edge-data/")) {
        return jsonRes({ detail: "Forbidden" }, 403);
      }

      // Non-API routes fall through directly to Workers Static Assets
      if (!path.startsWith("/api/")) {
        return env.ASSETS.fetch(request);
      }

      // ---- Auth APIs ----
      if (path === "/api/auth/me" && method === "GET") {
        const user = await getCurrentUser(request, env);
        if (!user) return jsonRes({ authenticated: false, user: null });
        return jsonRes({ authenticated: true, user });
      }

      if (path === "/api/auth/register" && method === "POST") {
        const body = await request.json();
        const uname = String(body.username || "").trim();
        const password = String(body.password || "");
        if (!/^[A-Za-z0-9_]{3,32}$/.test(uname)) {
          return jsonRes({ detail: "用户名须为 3-32 位字母、数字或下划线" }, 400);
        }
        if (password.length < 6 || password.length > 64) {
          return jsonRes({ detail: "密码长度须为 6-64 位" }, 400);
        }
        const existing = await env.DB.prepare("SELECT user_id FROM users WHERE username = ?").bind(uname).first();
        if (existing) {
          return jsonRes({ detail: "用户名已存在" }, 409);
        }
        const pwdHash = await hashPassword(password);
        const ins = await env.DB.prepare(
          "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, 'user', ?)"
        )
          .bind(uname, pwdHash, nowUtcStr())
          .run();
        return jsonRes({ message: "注册成功", user_id: ins.meta?.last_row_id, username: uname });
      }

      if (path === "/api/auth/login" && method === "POST") {
        const body = await request.json();
        const uname = String(body.username || "").trim();
        const password = String(body.password || "");
        const row = await env.DB.prepare(
          "SELECT user_id, username, password_hash, role FROM users WHERE username = ?"
        )
          .bind(uname)
          .first();
        if (!row || !(await verifyPassword(password, row.password_hash))) {
          return jsonRes({ detail: "用户名或密码错误" }, 401);
        }
        const userObj = { user_id: row.user_id, username: row.username, role: row.role };
        const token = await createSessionToken(userObj, env.SESSION_SECRET);
        const secureAttr = url.protocol === "https:" ? "; Secure" : "";
        return jsonRes(
          { message: "登录成功", token, user: userObj },
          200,
          {
            "Set-Cookie": `${COOKIE_NAME}=${token}; HttpOnly; Path=/; SameSite=Lax; Max-Age=${TOKEN_TTL_SEC}${secureAttr}`,
          }
        );
      }

      if (path === "/api/auth/logout" && method === "POST") {
        return jsonRes(
          { message: "已安全退出登录" },
          200,
          { "Set-Cookie": `${COOKIE_NAME}=; HttpOnly; Path=/; SameSite=Lax; Max-Age=0` }
        );
      }

      // ---- Dataset & Benchmark APIs ----
      if (path === "/api/overview" && method === "GET") {
        const meta = await fetchEdgeJson(env, "meta.json");
        return jsonRes({
          dataset_stats: meta.dataset_stats,
          models: meta.models,
          default_fusion: meta.default_fusion,
        });
      }

      if (path === "/api/metrics" && method === "GET") {
        const meta = await fetchEdgeJson(env, "meta.json");
        return jsonRes(meta.evaluation_results);
      }

      if (path === "/api/users/sample" && method === "GET") {
        const region = url.searchParams.get("region") || "all";
        const limit = Math.min(200, Math.max(5, Number(url.searchParams.get("limit") || 50)));
        const users = await fetchEdgeJson(env, "users.json");
        let filtered = users;
        if (region === "dense" || region === "sparse") {
          filtered = users.filter((u) => u.region_type === region);
        }
        const sorted = filtered
          .slice()
          .sort((a, b) => b.test_count - a.test_count || b.train_count - a.train_count)
          .slice(0, limit);
        return jsonRes({ users: sorted });
      }

      const trajMatch = path.match(/^\/api\/user\/(\d+)\/trajectory$/);
      if (trajMatch && method === "GET") {
        const uid = Number(trajMatch[1]);
        const [meta, users] = await Promise.all([
          fetchEdgeJson(env, "meta.json"),
          fetchEdgeJson(env, "users.json"),
        ]);
        if (uid < 0 || uid >= users.length) {
          return jsonRes({ detail: `Invalid user_idx: ${uid}` }, 404);
        }
        const chunk = await fetchEdgeJson(env, `traj/chunk_${Math.floor(uid / 100)}.json`);
        const pois = await fetchEdgeJson(env, "pois.json");
        const uRow = users[uid];
        const rawTraj = chunk[String(uid)] || { tr: [], te: [] };
        const mapPoint = (arr) => {
          const p = arr[0];
          const cat = meta.categories[pois.cat_idx[p]] || "Unknown";
          return {
            poi_idx: p,
            name: `${cat} #${p}`,
            category: cat,
            lat: arr[1],
            lon: arr[2],
            local_time: arr[3],
          };
        };
        const aPoi = uRow.anchor_poi_idx;
        const aCat = meta.categories[pois.cat_idx[aPoi]] || "Unknown";
        return jsonRes({
          user_idx: uid,
          region_type: uRow.region_type,
          train_count: uRow.train_count,
          test_count: uRow.test_count,
          anchor: {
            poi_idx: aPoi,
            name: `${aCat} #${aPoi}`,
            lat: uRow.anchor_lat,
            lon: uRow.anchor_lon,
            local_time: uRow.anchor_time,
            density: uRow.anchor_density,
          },
          train_trajectory: (rawTraj.tr || []).map(mapPoint),
          test_ground_truth: (rawTraj.te || []).map(mapPoint),
        });
      }

      if (path === "/api/map/pois" && method === "GET") {
        const limit = Math.min(5000, Math.max(200, Number(url.searchParams.get("limit") || 2400)));
        const [meta, pois] = await Promise.all([
          fetchEdgeJson(env, "meta.json"),
          fetchEdgeJson(env, "pois.json"),
        ]);
        const total = pois.lats.length;
        const step = Math.max(1, Math.floor(total / limit));
        const out = [];
        for (let i = 0; i < total && out.length < limit; i += step) {
          out.push({
            poi_idx: i,
            lat: roundNum(pois.lats[i], 5),
            lon: roundNum(pois.lons[i], 5),
            region_type: pois.regions[i] === 1 ? "dense" : "sparse",
            total_checkins: pois.checkins[i],
            category: meta.categories[pois.cat_idx[i]] || "Unknown",
          });
        }
        return jsonRes({ pois: out });
      }

      if (path === "/api/pois/search" && method === "GET") {
        const q = (url.searchParams.get("q") || "").trim().toLowerCase();
        const region = url.searchParams.get("region") || "all";
        const limit = Math.min(200, Math.max(5, Number(url.searchParams.get("limit") || 60)));
        const [meta, pois] = await Promise.all([
          fetchEdgeJson(env, "meta.json"),
          fetchEdgeJson(env, "pois.json"),
        ]);
        const matches = [];
        for (let i = 0; i < pois.lats.length; i++) {
          const reg = pois.regions[i] === 1 ? "dense" : "sparse";
          if ((region === "dense" || region === "sparse") && reg !== region) continue;
          const cat = meta.categories[pois.cat_idx[i]] || "Unknown";
          if (
            q &&
            !cat.toLowerCase().includes(q) &&
            !String(i).includes(q) &&
            !pois.venue_ids[i].toLowerCase().includes(q)
          ) {
            continue;
          }
          matches.push({
            poi_idx: i,
            venue_id: pois.venue_ids[i],
            name: `${cat} #${i}`,
            category: cat,
            lat: pois.lats[i],
            lon: pois.lons[i],
            region_type: reg,
            total_checkins: pois.checkins[i],
            density_1km: pois.densities[i],
          });
        }
        matches.sort((a, b) => b.total_checkins - a.total_checkins);
        return jsonRes({ pois: matches.slice(0, limit) });
      }

      // ---- Core Recommendation API ----
      if (path === "/api/recommend" && method === "POST") {
        const user = await getCurrentUser(request, env);
        return await handleRecommend(request, env, user);
      }

      // ---- Protected Preferences & History APIs ----
      const user = await getCurrentUser(request, env);
      if (!user) {
        return jsonRes({ detail: "请先登录后再执行此操作" }, 401);
      }

      if (path === "/api/preferences" && method === "GET") {
        const res = await env.DB.prepare(
          "SELECT pref_id, poi_idx, poi_name, pref_type, note, created_at FROM poi_preferences WHERE user_id = ? ORDER BY created_at DESC, pref_id DESC"
        )
          .bind(user.user_id)
          .all();
        return jsonRes({ preferences: res.results || [] });
      }

      if (path === "/api/preferences" && method === "POST") {
        const body = await request.json();
        const poiIdx = Number(body.poi_idx);
        const prefType = String(body.pref_type || "");
        const note = String(body.note || "").trim().slice(0, 200);
        if (!["favorite", "blocked"].includes(prefType)) {
          return jsonRes({ detail: "无效的规则类型" }, 400);
        }
        const [meta, pois] = await Promise.all([
          fetchEdgeJson(env, "meta.json"),
          fetchEdgeJson(env, "pois.json"),
        ]);
        if (!Number.isInteger(poiIdx) || poiIdx < 0 || poiIdx >= pois.lats.length) {
          return jsonRes({ detail: "指定的 POI 不存在" }, 404);
        }
        const dup = await env.DB.prepare(
          "SELECT pref_id FROM poi_preferences WHERE user_id = ? AND poi_idx = ? AND pref_type = ?"
        )
          .bind(user.user_id, poiIdx, prefType)
          .first();
        if (dup) {
          return jsonRes({ detail: "该兴趣点已存在于对应名单中" }, 409);
        }

        await env.DB.prepare("DELETE FROM poi_preferences WHERE user_id = ? AND poi_idx = ?")
          .bind(user.user_id, poiIdx)
          .run();

        const cat = meta.categories[pois.cat_idx[poiIdx]] || "Unknown";
        const poiName = `${cat} #${poiIdx}`;
        const createdAt = nowUtcStr();
        const ins = await env.DB.prepare(
          "INSERT INTO poi_preferences (user_id, poi_idx, poi_name, pref_type, note, created_at) VALUES (?, ?, ?, ?, ?, ?)"
        )
          .bind(user.user_id, poiIdx, poiName, prefType, note, createdAt)
          .run();

        return jsonRes({
          message: "添加成功",
          preference: {
            pref_id: ins.meta?.last_row_id,
            poi_idx: poiIdx,
            poi_name: poiName,
            pref_type: prefType,
            note,
            created_at: createdAt,
          },
        });
      }

      const prefDelMatch = path.match(/^\/api\/preferences\/(\d+)$/);
      if (prefDelMatch && method === "DELETE") {
        const prefId = Number(prefDelMatch[1]);
        const existing = await env.DB.prepare(
          "SELECT pref_id FROM poi_preferences WHERE pref_id = ? AND user_id = ?"
        )
          .bind(prefId, user.user_id)
          .first();
        if (!existing) return jsonRes({ detail: "记录不存在或无权删除" }, 404);
        await env.DB.prepare("DELETE FROM poi_preferences WHERE pref_id = ? AND user_id = ?")
          .bind(prefId, user.user_id)
          .run();
        return jsonRes({ message: "已移除规则" });
      }

      if (path === "/api/history" && method === "GET") {
        const res = await env.DB.prepare(
          `SELECT log_id, target_dataset_user_idx, model_name, decay_type, decay_alpha, weight_geo, top_k,
                  ROUND(anchor_lat, 5) AS anchor_lat, ROUND(anchor_lon, 5) AS anchor_lon,
                  pure_avg_dist, fused_avg_dist, created_at
           FROM recommendation_logs WHERE user_id = ? ORDER BY created_at DESC, log_id DESC LIMIT 100`
        )
          .bind(user.user_id)
          .all();
        return jsonRes({ history: res.results || [] });
      }

      if (path === "/api/history" && method === "DELETE") {
        const res = await env.DB.prepare("DELETE FROM recommendation_logs WHERE user_id = ?")
          .bind(user.user_id)
          .run();
        return jsonRes({ message: `已清空 ${res.meta?.changes ?? 0} 条历史记录` });
      }

      const histMatch = path.match(/^\/api\/history\/(\d+)$/);
      if (histMatch && method === "GET") {
        const logId = Number(histMatch[1]);
        const row = await env.DB.prepare(
          "SELECT log_id, result_json FROM recommendation_logs WHERE log_id = ? AND user_id = ?"
        )
          .bind(logId, user.user_id)
          .first();
        if (!row) return jsonRes({ detail: "历史记录不存在或无权访问" }, 404);
        return jsonRes({ log_id: row.log_id, detail: JSON.parse(row.result_json) });
      }

      if (histMatch && method === "DELETE") {
        const logId = Number(histMatch[1]);
        const row = await env.DB.prepare(
          "SELECT log_id FROM recommendation_logs WHERE log_id = ? AND user_id = ?"
        )
          .bind(logId, user.user_id)
          .first();
        if (!row) return jsonRes({ detail: "历史记录不存在或无权删除" }, 404);
        await env.DB.prepare("DELETE FROM recommendation_logs WHERE log_id = ? AND user_id = ?")
          .bind(logId, user.user_id)
          .run();
        return jsonRes({ message: "记录已删除" });
      }

      return jsonRes({ detail: "Not Found" }, 404);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.error(JSON.stringify({ message: "worker_error", path, method, error: msg }));
      return jsonRes({ detail: "服务器内部错误", error: msg }, 500);
    }
  },
};
