/* GeoGNN-POI 2.0 Application Controller
 * Drives 4 differentiated workspaces, responsive bottom sheet, hover map arc,
 * POI discovery gallery, and linear experiment audit timeline.
 */

(() => {
  const state = {
    user: null,
    authMode: "login",
    overview: null,
    metrics: null,
    sampleUsers: [],
    currentUserIdx: 0,
    customLat: null,
    customLon: null,
    trajectory: null,
    lastRecommendation: null,
    inspectorMode: "fused", // 'fused' | 'pure' | 'compare'
    sheetState: "peek", // 'peek' | 'half' | 'full'
    prefFilter: "all",
    catFilter: "",
    allPreferences: [],
    playTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.style.display = "block";
    clearTimeout(el._timer);
    el._timer = setTimeout(() => {
      el.style.display = "none";
    }, 2600);
  }

  function categoryColor(cat = "") {
    const s = cat.toLowerCase();
    if (s.includes("coffee") || s.includes("cafe")) return "#d97706";
    if (s.includes("subway") || s.includes("train") || s.includes("station")) return "#2563eb";
    if (s.includes("park") || s.includes("garden")) return "#059669";
    if (s.includes("bar") || s.includes("pub") || s.includes("lounge")) return "#7c3aed";
    if (s.includes("food") || s.includes("restaurant") || s.includes("pizza") || s.includes("deli")) return "#e11d48";
    return "#0ea5e9";
  }

  // ---------------- Auth Management ----------------
  function renderAuthArea() {
    const area = $("auth-area");
    if (state.user) {
      area.innerHTML = `
        <div class="user-pill">
          <span>@${state.user.username}</span>
          <button class="btn btn-xs" id="btn-logout">登出</button>
        </div>
      `;
      $("btn-logout").addEventListener("click", async () => {
        await window.GeoAPI.logout();
        state.user = null;
        renderAuthArea();
        showToast("已退出登录");
        refreshPreferences();
        refreshHistory();
      });
    } else {
      area.innerHTML = `<button class="btn btn-primary btn-sm" id="btn-open-auth">登录 / 注册</button>`;
      $("btn-open-auth").addEventListener("click", () => openAuthModal("login"));
    }
  }

  function openAuthModal(mode = "login") {
    state.authMode = mode;
    $("tab-login-mode").classList.toggle("active", mode === "login");
    $("tab-reg-mode").classList.toggle("active", mode === "register");
    $("btn-submit-auth").textContent = mode === "login" ? "立即登录" : "提交注册";
    $("auth-error").style.display = "none";
    $("auth-modal").classList.add("open");
  }

  function closeAuthModal() {
    $("auth-modal").classList.remove("open");
  }

  async function submitAuth() {
    const uname = $("auth-username").value.trim();
    const pwd = $("auth-password").value;
    const errEl = $("auth-error");
    errEl.style.display = "none";
    try {
      if (state.authMode === "login") {
        const res = await window.GeoAPI.login(uname, pwd);
        state.user = res.user;
        closeAuthModal();
        renderAuthArea();
        showToast(`欢迎回来，${state.user.username}`);
        refreshPreferences();
        refreshHistory();
      } else {
        await window.GeoAPI.register(uname, pwd);
        showToast("注册成功，请登录");
        openAuthModal("login");
      }
    } catch (err) {
      errEl.textContent = err.message;
      errEl.style.display = "block";
    }
  }

  // ---------------- Page 1: Workbench & Inspector ----------------
  function getRecParams(saveHistory = false) {
    return {
      user_idx: Number($("select-user").value || 0),
      model_name: $("select-model").value || "gcn_spatial",
      decay_type: $("select-decay").value || "powerlaw",
      decay_alpha: Number($("slider-alpha").value),
      weight_geo: Number($("slider-weight").value),
      top_k: Number($("slider-topk").value),
      custom_lat: state.customLat,
      custom_lon: state.customLon,
      save_history: saveHistory,
    };
  }

  async function loadUserList(region = "all") {
    const data = await window.GeoAPI.sampleUsers(region, 80);
    state.sampleUsers = data.users || [];
    const sel = $("select-user");
    sel.innerHTML = state.sampleUsers
      .map(
        (u) =>
          `<option value="${u.user_idx}">User #${u.user_idx} (${u.region_type === "dense" ? "稠密" : "稀疏"} · 训${u.train_count}/测${u.test_count})</option>`
      )
      .join("");
    if (state.sampleUsers.length) {
      state.currentUserIdx = state.sampleUsers[0].user_idx;
      sel.value = String(state.currentUserIdx);
    }
  }

  async function loadTrajectoryAndRecommend(saveHistory = false) {
    const uid = Number($("select-user").value || 0);
    state.currentUserIdx = uid;
    const traj = await window.GeoAPI.trajectory(uid);
    state.trajectory = traj;
    $("user-region-badge").textContent = traj.region_type === "dense" ? "稠密区用户" : "稀疏区用户";
    $("user-region-badge").className = `badge ${traj.region_type === "dense" ? "badge-blue" : "badge-rose"}`;

    const seqLen = traj.train_trajectory.length;
    const slider = $("slider-traj");
    slider.max = String(seqLen);
    slider.value = String(seqLen);
    updateTrajMeta(seqLen);

    await runRecommendation(saveHistory);
    window.GeoMapView.focusOnUser();
  }

  function updateTrajMeta(step) {
    const seq = state.trajectory?.train_trajectory || [];
    if (!seq.length) {
      $("traj-meta").textContent = "0 / 0";
      return;
    }
    const idx = Math.max(0, Math.min(seq.length - 1, step - 1));
    const item = seq[idx];
    $("traj-meta").textContent = `${step}/${seq.length} · ${item.local_time.slice(5, 16)}`;
  }

  async function runRecommendation(saveHistory = false) {
    try {
      const payload = getRecParams(saveHistory);
      const rec = await window.GeoAPI.recommend(payload);
      state.lastRecommendation = rec;
      window.GeoMapView.setData(state.trajectory, rec);
      renderInspector(rec);
      if (saveHistory) {
        if (state.user) {
          showToast(`推荐完成并已写入历史记录 (#${rec.saved_log_id})`);
          refreshHistory();
        } else {
          showToast("推荐完成（登录后可永久保存历史与黑白名单）");
        }
      }
    } catch (err) {
      showToast(`推荐计算失败: ${err.message}`);
    }
  }

  function renderInspector(rec) {
    if (!rec) return;
    const s = rec.summary;

    // Top-Center Metric Pill
    $("top-metric-pill").innerHTML = `
      <span class="badge badge-slate">User #${rec.user_idx}</span>
      <span class="tabular" style="font-size:12px; color:var(--text-secondary);">纯兴趣 ${s.pure_avg_dist_km}km → <strong style="color:var(--accent-emerald);">${s.fused_avg_dist_km}km</strong></span>
      <span class="badge badge-emerald tabular">↓${s.dist_reduction_pct}%</span>
      <span class="badge badge-amber tabular">命中 ${s.fused_hits}/${s.test_ground_truth_count}</span>
    `;

    $("inspector-hit-badge").textContent = `命中 ${s.fused_hits}/${s.test_ground_truth_count}`;
    $("inspector-dist-diff").textContent = `${s.pure_avg_dist_km} → ${s.fused_avg_dist_km} km`;
    $("mobile-sheet-summary").textContent = `User #${rec.user_idx} · 均距 ${s.fused_avg_dist_km}km (↓${s.dist_reduction_pct}%)`;
    $("mobile-sheet-badge").textContent = `命中 ${s.fused_hits}/${s.test_ground_truth_count}`;

    const body = $("inspector-body");
    const mode = state.inspectorMode;

    if (mode === "compare") {
      const len = Math.min(rec.pure_top_k.length, rec.fused_top_k.length);
      let html = "";
      for (let i = 0; i < len; i++) {
        const pu = rec.pure_top_k[i];
        const fu = rec.fused_top_k[i];
        const deltaBadge =
          fu.rank_delta > 0
            ? `<span class="badge badge-emerald tabular">↑${fu.rank_delta}</span>`
            : fu.rank_delta < 0
            ? `<span class="badge badge-rose tabular">↓${Math.abs(fu.rank_delta)}</span>`
            : `<span class="badge badge-slate tabular">-</span>`;
        html += `
          <div class="compare-pair-row">
            <div class="compare-mini-card rec-hover-card" data-list="pure" data-idx="${i}" title="${pu.name}">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:4px;">
                <span class="rank-num pure">${pu.rank}</span>
                <span class="tabular" style="font-size:11px;color:var(--text-muted);">${pu.distance_km.toFixed(2)}km</span>
              </div>
              <div class="ellipsis" style="font-weight:600;font-size:12px;">${pu.name}</div>
              <div style="font-size:10.5px;color:var(--text-muted);">兴趣分 ${pu.interest_score.toFixed(3)} ${pu.hit_test ? "★" : ""}</div>
            </div>
            <div class="compare-mini-card rec-hover-card" data-list="fused" data-idx="${i}" title="${fu.name}">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:4px;">
                <span class="rank-num geo">${fu.rank}</span>
                ${deltaBadge}
              </div>
              <div class="ellipsis" style="font-weight:600;font-size:12px;">${fu.name}</div>
              <div style="font-size:10.5px;color:var(--accent-emerald);font-weight:600;">${fu.distance_km.toFixed(2)}km · ${fu.final_score.toFixed(3)} ${fu.hit_test ? "★" : ""}</div>
            </div>
          </div>
        `;
      }
      body.innerHTML = html;
    } else {
      const items = mode === "fused" ? rec.fused_top_k : rec.pure_top_k;
      const maxDist = Math.max(...items.map((x) => x.distance_km), 1.0);
      body.innerHTML = items
        .map((it, idx) => {
          const distPct = Math.min(100, Math.max(8, (it.distance_km / maxDist) * 100)).toFixed(0);
          const deltaBadge =
            mode === "fused"
              ? it.rank_delta > 0
                ? `<span class="badge badge-emerald tabular">↑${it.rank_delta}</span>`
                : it.rank_delta < 0
                ? `<span class="badge badge-rose tabular">↓${Math.abs(it.rank_delta)}</span>`
                : ""
              : "";
          const scoreVal = mode === "fused" ? it.final_score : it.interest_score;
          return `
            <div class="poi-rank-card rec-hover-card" data-list="${mode}" data-idx="${idx}">
              <div class="poi-card-top">
                <div class="poi-card-title-wrap">
                  <span class="rank-num ${mode === "fused" ? "geo" : "pure"}">${it.rank}</span>
                  <span class="dot-legend" style="background:${categoryColor(it.category)}"></span>
                  <span class="poi-card-name" title="${it.name}">${it.name}</span>
                </div>
                <div style="display:flex;align-items:center;gap:4px;flex-shrink:0;">
                  ${deltaBadge}
                  ${it.hit_test ? '<span class="badge badge-amber">★ 命中</span>' : ""}
                </div>
              </div>

              <div class="poi-card-metrics">
                <div class="dist-bar-track"><div class="dist-bar-fill" style="width:${distPct}%"></div></div>
                <span class="tabular" style="font-size:11.5px;font-weight:600;color:var(--text-primary);white-space:nowrap;">${it.distance_km.toFixed(2)} km</span>
                <span class="tabular" style="font-size:11.5px;color:var(--text-muted);white-space:nowrap;">分 ${scoreVal.toFixed(3)}</span>
              </div>

              <div class="poi-card-bottom">
                <span class="ellipsis">${it.region_type === "dense" ? "稠密区" : "稀疏区"} · 签到 ${it.total_checkins}${it.is_favorite ? " · 已收藏" : ""}</span>
                <div style="display:flex;gap:4px;flex-shrink:0;">
                  <button class="btn btn-xs" onclick="window._quickPref(${it.poi_idx}, 'favorite')" title="收藏此地点">★ 收藏</button>
                  <button class="btn btn-xs btn-danger" onclick="window._quickPref(${it.poi_idx}, 'blocked')" title="屏蔽此地点">✕ 屏蔽</button>
                </div>
              </div>
            </div>
          `;
        })
        .join("");
    }

    body.querySelectorAll(".rec-hover-card").forEach((card) => {
      const listKey = card.dataset.list === "pure" ? "pure_top_k" : "fused_top_k";
      const idx = Number(card.dataset.idx);
      const item = rec[listKey]?.[idx];
      if (!item) return;
      card.addEventListener("mouseenter", () => window.GeoMapView.setHighlightPoi(item));
      card.addEventListener("mouseleave", () => window.GeoMapView.setHighlightPoi(null));
    });
  }

  window._quickPref = async (poiIdx, prefType) => {
    if (!state.user) {
      openAuthModal("login");
      showToast("请先登录后再管理收藏/屏蔽名单");
      return;
    }
    try {
      await window.GeoAPI.addPreference(poiIdx, prefType, "工作台快速添加");
      showToast(prefType === "blocked" ? "已加入屏蔽名单并重新过滤推荐" : "已加入收藏名单");
      await runRecommendation(false);
      refreshPreferences();
    } catch (err) {
      showToast(err.message);
    }
  };

  // ---------------- Page 3: POI Discovery Gallery & Sticky Rules ----------------
  async function searchPois() {
    const manualQ = $("poi-search-input").value.trim();
    const q = manualQ || state.catFilter;
    const reg = $("poi-search-region").value;
    const data = await window.GeoAPI.searchPois(q, reg, 60);
    const pois = data.pois || [];
    $("gallery-count-badge").textContent = `共 ${pois.length} 个匹配地点`;
    const maxChk = Math.max(...pois.map((p) => p.total_checkins), 1);

    if (!pois.length) {
      $("poi-gallery-grid").innerHTML = `
        <div class="empty-state" style="grid-column:1/-1;">
          <strong>未检索到匹配的纽约 POI</strong>
          <span>请尝试清空关键词或切换区域/类别标签</span>
        </div>
      `;
      return;
    }

    $("poi-gallery-grid").innerHTML = pois
      .map((p) => {
        const accent = categoryColor(p.category);
        const popPct = Math.min(100, Math.max(8, (p.total_checkins / maxChk) * 100)).toFixed(0);
        return `
          <article class="poi-gallery-card">
            <div class="card-accent-strip" style="background:${accent};"></div>
            <div class="poi-gallery-body">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
                <span class="badge badge-slate ellipsis" style="max-width:140px;">${p.category}</span>
                <span class="badge ${p.region_type === "dense" ? "badge-blue" : "badge-rose"}">${p.region_type === "dense" ? "稠密区" : "稀疏区"}</span>
              </div>
              <div class="ellipsis" style="font-size:13.5px;font-weight:700;" title="${p.name}">${p.name}</div>
              <div style="display:flex;align-items:center;gap:8px;font-size:11px;color:var(--text-muted);">
                <span>热度</span>
                <div class="dist-bar-track"><div class="dist-bar-fill" style="width:${popPct}%;background:${accent};"></div></div>
                <span class="tabular">${p.total_checkins}</span>
              </div>
              <div class="tabular" style="font-size:11px;color:var(--text-muted);">
                ${p.lat.toFixed(4)}, ${p.lon.toFixed(4)}
              </div>
              <div class="poi-gallery-actions">
                <button class="btn btn-sm" onclick="window._addPrefFromSearch(${p.poi_idx}, 'favorite')">★ 收藏</button>
                <button class="btn btn-sm btn-danger" onclick="window._addPrefFromSearch(${p.poi_idx}, 'blocked')">✕ 屏蔽</button>
              </div>
            </div>
          </article>
        `;
      })
      .join("");
  }

  window._addPrefFromSearch = async (poiIdx, prefType) => {
    if (!state.user) {
      openAuthModal("login");
      return;
    }
    try {
      await window.GeoAPI.addPreference(poiIdx, prefType, "画廊探索添加");
      showToast(prefType === "favorite" ? "已加入收藏白名单" : "已加入屏蔽黑名单");
      refreshPreferences();
      runRecommendation(false);
    } catch (err) {
      showToast(err.message);
    }
  };

  function renderRulesList() {
    const box = $("rule-list-box");
    if (!state.user) {
      $("pref-fav-count").textContent = "0";
      $("pref-blk-count").textContent = "0";
      box.innerHTML = `
        <div class="empty-state" style="padding:26px 14px;">
          <span>登录后即可管理个人白名单与黑名单</span>
          <button class="btn btn-sm btn-primary" onclick="document.getElementById('btn-open-auth')?.click()">立即登录</button>
        </div>
      `;
      return;
    }
    const all = state.allPreferences || [];
    const favCount = all.filter((x) => x.pref_type === "favorite").length;
    const blkCount = all.filter((x) => x.pref_type === "blocked").length;
    $("pref-fav-count").textContent = String(favCount);
    $("pref-blk-count").textContent = String(blkCount);

    const rows =
      state.prefFilter === "all" ? all : all.filter((x) => x.pref_type === state.prefFilter);

    if (!rows.length) {
      box.innerHTML = `
        <div class="empty-state" style="padding:26px 14px;">
          <span>暂无${state.prefFilter === "favorite" ? "收藏" : state.prefFilter === "blocked" ? "屏蔽" : "收藏或屏蔽"}规则</span>
          <span style="font-size:11.5px;">点击左侧任意地点卡片即可快速添加</span>
        </div>
      `;
      return;
    }

    box.innerHTML = rows
      .map(
        (r) => `
      <div class="rule-row">
        <div style="min-width:0; flex:1;">
          <div style="display:flex;align-items:center;gap:6px;margin-bottom:2px;">
            ${r.pref_type === "favorite" ? '<span class="badge badge-emerald">收藏</span>' : '<span class="badge badge-rose">屏蔽</span>'}
            <strong class="ellipsis" style="font-size:12.5px;" title="${r.poi_name}">${r.poi_name}</strong>
          </div>
          <div class="tabular" style="font-size:11px;color:var(--text-muted);">${r.created_at}</div>
        </div>
        <button class="btn btn-xs btn-danger" onclick="window._delPref(${r.pref_id})">移除</button>
      </div>
    `
      )
      .join("");
  }

  async function refreshPreferences() {
    if (!state.user) {
      state.allPreferences = [];
      renderRulesList();
      return;
    }
    try {
      const data = await window.GeoAPI.listPreferences();
      state.allPreferences = data.preferences || [];
      renderRulesList();
    } catch (err) {
      showToast(err.message);
    }
  }

  window._delPref = async (prefId) => {
    try {
      await window.GeoAPI.deletePreference(prefId);
      showToast("规则已移除");
      refreshPreferences();
      runRecommendation(false);
    } catch (err) {
      showToast(err.message);
    }
  };

  // ---------------- Page 4: History Timeline ----------------
  async function refreshHistory() {
    const root = $("history-timeline-root");
    if (!state.user) {
      $("hist-stat-count").textContent = "0";
      $("hist-stat-drop").textContent = "-";
      $("hist-stat-model").textContent = "-";
      root.innerHTML = `
        <div class="empty-state">
          <div style="font-size:28px;">🕒</div>
          <strong style="font-size:15px; color:var(--text-primary);">登录后开启实验历史与参数复盘</strong>
          <span>支持记录每次模型推荐的地理权重、衰减函数与距离收敛效果</span>
          <button class="btn btn-primary" onclick="document.getElementById('btn-open-auth')?.click()">立即登录演示账号</button>
        </div>
      `;
      return;
    }
    try {
      const data = await window.GeoAPI.listHistory();
      const rows = data.history || [];
      $("hist-stat-count").textContent = String(rows.length);

      if (!rows.length) {
        $("hist-stat-drop").textContent = "0.0%";
        $("hist-stat-model").textContent = "-";
        root.innerHTML = `
          <div class="empty-state">
            <div style="font-size:28px;">🧭</div>
            <strong style="font-size:15px; color:var(--text-primary);">暂无推荐历史记录</strong>
            <span>在「空间推荐工作台」点击“生成推荐并保存记录”即可生成实验快照</span>
            <button class="btn btn-primary" onclick="window._switchTab('workbench')">前往空间推荐工作台</button>
          </div>
        `;
        return;
      }

      const avgDrop =
        rows.reduce((acc, r) => {
          const drop = r.pure_avg_dist > 0 ? ((r.pure_avg_dist - r.fused_avg_dist) / r.pure_avg_dist) * 100 : 0;
          return acc + drop;
        }, 0) / rows.length;
      const modelCounts = {};
      rows.forEach((r) => {
        modelCounts[r.model_name] = (modelCounts[r.model_name] || 0) + 1;
      });
      const topModel = Object.entries(modelCounts).sort((a, b) => b[1] - a[1])[0]?.[0] || "-";

      $("hist-stat-drop").textContent = `↓${avgDrop.toFixed(1)}%`;
      $("hist-stat-model").textContent = topModel;

      root.innerHTML = `<div class="timeline-stream">${rows
        .map((r) => {
          const dropPct =
            r.pure_avg_dist > 0
              ? (((r.pure_avg_dist - r.fused_avg_dist) / r.pure_avg_dist) * 100).toFixed(1)
              : "0.0";
          const ratioPct =
            r.pure_avg_dist > 0
              ? Math.min(100, Math.max(8, (r.fused_avg_dist / r.pure_avg_dist) * 100)).toFixed(0)
              : "50";
          return `
            <article class="timeline-item">
              <span class="timeline-node"></span>
              <div class="timeline-head">
                <div class="timeline-tags">
                  <span class="tabular" style="font-size:12px;color:var(--text-muted);">${r.created_at}</span>
                  <span class="badge badge-slate tabular">User #${r.target_dataset_user_idx}</span>
                  <span class="badge badge-blue">${r.model_name}</span>
                  <span class="badge badge-slate tabular">${r.decay_type} (α=${r.decay_alpha}, λ=${r.weight_geo})</span>
                </div>
                <div style="display:flex;gap:6px;">
                  <button class="btn btn-sm" onclick="window._togglePreview(${r.log_id})">详情</button>
                  <button class="btn btn-sm btn-primary" onclick="window._replayHistory(${r.log_id})">地图复盘</button>
                  <button class="btn btn-sm btn-danger" onclick="window._delHistory(${r.log_id})">删除</button>
                </div>
              </div>

              <div class="dist-compare-bar">
                <div style="font-size:12px;">
                  <div style="color:var(--text-muted);">纯兴趣均距</div>
                  <div class="tabular" style="font-weight:700;">${r.pure_avg_dist.toFixed(2)} km</div>
                </div>
                <div class="dist-progress-wrap">
                  <div style="display:flex;justify-content:space-between;font-size:11px;">
                    <span style="color:var(--text-muted);">起点坐标 <span class="tabular">${r.anchor_lat.toFixed(4)}, ${r.anchor_lon.toFixed(4)}</span></span>
                    <span class="badge badge-emerald tabular">距离缩短 ${dropPct}%</span>
                  </div>
                  <div class="dist-progress-track">
                    <div class="dist-progress-after" style="width:${ratioPct}%;"></div>
                  </div>
                </div>
                <div style="text-align:right;font-size:12px;">
                  <div style="color:var(--text-muted);">地理融合均距</div>
                  <div class="tabular" style="font-weight:700;color:var(--accent-emerald);">${r.fused_avg_dist.toFixed(2)} km</div>
                </div>
              </div>

              <div class="timeline-preview" id="preview-${r.log_id}"></div>
            </article>
          `;
        })
        .join("")}</div>`;
    } catch (err) {
      showToast(err.message);
    }
  }

  window._togglePreview = async (logId) => {
    const el = $(`preview-${logId}`);
    if (!el) return;
    if (el.classList.contains("open")) {
      el.classList.remove("open");
      return;
    }
    try {
      const res = await window.GeoAPI.getHistoryDetail(logId);
      const top5 = (res.detail?.fused_top_k || []).slice(0, 5);
      el.innerHTML = `
        <div style="font-size:11.5px;font-weight:600;color:var(--text-secondary);">地理融合 Top-5 快照：</div>
        <div style="display:flex;flex-wrap:wrap;gap:6px;">
          ${top5
            .map(
              (it) =>
                `<span class="badge badge-slate tabular">#${it.rank} ${it.name} · ${it.distance_km.toFixed(2)}km</span>`
            )
            .join("")}
        </div>
      `;
      el.classList.add("open");
    } catch (err) {
      showToast(err.message);
    }
  };

  window._replayHistory = async (logId) => {
    try {
      const res = await window.GeoAPI.getHistoryDetail(logId);
      const d = res.detail;
      window._switchTab("workbench");
      $("select-model").value = d.model_name;
      $("select-decay").value = d.decay_type;
      $("slider-alpha").value = d.decay_alpha;
      $("val-alpha").textContent = Number(d.decay_alpha).toFixed(2);
      $("slider-weight").value = d.weight_geo;
      $("val-weight").textContent = Number(d.weight_geo).toFixed(2);
      $("slider-topk").value = d.top_k;
      $("val-topk").textContent = String(d.top_k);
      state.customLat = d.anchor.is_custom ? d.anchor.lat : null;
      state.customLon = d.anchor.is_custom ? d.anchor.lon : null;

      const sel = $("select-user");
      if (![...sel.options].some((o) => Number(o.value) === d.user_idx)) {
        const opt = document.createElement("option");
        opt.value = d.user_idx;
        opt.textContent = `User #${d.user_idx}`;
        sel.appendChild(opt);
      }
      sel.value = String(d.user_idx);
      const traj = await window.GeoAPI.trajectory(d.user_idx);
      state.trajectory = traj;
      state.lastRecommendation = d;
      window.GeoMapView.setData(traj, d);
      renderInspector(d);
      window.GeoMapView.focusOnUser();
      showToast(`已加载历史快照 #${logId}`);
    } catch (err) {
      showToast(err.message);
    }
  };

  window._delHistory = async (logId) => {
    try {
      await window.GeoAPI.deleteHistoryItem(logId);
      showToast("记录已删除");
      refreshHistory();
    } catch (err) {
      showToast(err.message);
    }
  };

  // ---------------- Tab Switching & Event Wiring ----------------
  window._switchTab = (tab) => {
    document.querySelectorAll(".nav-tab, .mobile-nav-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tab);
    });
    document.querySelectorAll(".workspace").forEach((w) => w.classList.remove("active"));
    $(`ws-${tab}`).classList.add("active");

    if (tab === "workbench") window.GeoMapView.resize();
    if (tab === "benchmark" && state.metrics && state.overview) {
      window.GeoCharts.renderAllBenchmark(
        state.metrics,
        state.overview.dataset_stats,
        $("bench-metric-select").value
      );
    }
    if (tab === "preferences") {
      searchPois();
      refreshPreferences();
    }
    if (tab === "history") refreshHistory();
  };

  function bindEvents() {
    document.querySelectorAll(".nav-tab, .mobile-nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => window._switchTab(btn.dataset.tab));
    });

    // Auth modal
    $("tab-login-mode").addEventListener("click", () => openAuthModal("login"));
    $("tab-reg-mode").addEventListener("click", () => openAuthModal("register"));
    $("btn-close-auth").addEventListener("click", closeAuthModal);
    $("btn-submit-auth").addEventListener("click", submitAuth);
    $("btn-fill-demo").addEventListener("click", () => {
      $("auth-username").value = "demo";
      $("auth-password").value = "Demo123!";
    });

    // Desktop Left Controls & Right Inspector Collapse
    $("btn-toggle-controls").addEventListener("click", () => {
      const p = $("control-panel");
      if (window.innerWidth < 768) {
        p.classList.remove("mobile-open");
        return;
      }
      p.classList.toggle("collapsed");
      const isOpen = !p.classList.contains("collapsed");
      $("map-stage").classList.toggle("controls-open", isOpen);
      $("btn-toggle-controls").textContent = isOpen ? "收起" : "参数 ▾";
    });

    $("btn-mobile-controls").addEventListener("click", () => {
      $("control-panel").classList.toggle("mobile-open");
    });

    $("btn-toggle-inspector").addEventListener("click", () => {
      const d = $("inspector-drawer");
      d.classList.toggle("collapsed");
      const isOpen = !d.classList.contains("collapsed");
      $("map-stage").classList.toggle("drawer-open", isOpen);
      $("btn-toggle-inspector").textContent = isOpen ? "收起" : "结果 ▾";
    });

    // Mobile 3-state Bottom Sheet Cycle
    $("sheet-handle-area").addEventListener("click", () => {
      const d = $("inspector-drawer");
      const nextMap = { peek: "half", half: "full", full: "peek" };
      state.sheetState = nextMap[state.sheetState] || "half";
      d.classList.remove("sheet-peek", "sheet-half", "sheet-full");
      d.classList.add(`sheet-${state.sheetState}`);
    });

    // Inspector Mode Switcher
    document.querySelectorAll("#inspector-mode-tabs .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#inspector-mode-tabs .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.inspectorMode = btn.dataset.mode;
        renderInspector(state.lastRecommendation);
      });
    });

    // Layer Popover Toggle
    $("btn-toggle-layers").addEventListener("click", (e) => {
      e.stopPropagation();
      $("layer-popover").classList.toggle("open");
    });
    document.addEventListener("click", (e) => {
      const pop = $("layer-popover");
      if (pop.classList.contains("open") && !e.target.closest("#map-tools-stack")) {
        pop.classList.remove("open");
      }
    });

    // Region Filter
    document.querySelectorAll("#region-filter .seg-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        document.querySelectorAll("#region-filter .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.customLat = null;
        state.customLon = null;
        await loadUserList(btn.dataset.region);
        await loadTrajectoryAndRecommend(false);
      });
    });

    $("btn-random-user").addEventListener("click", async () => {
      if (!state.sampleUsers.length) return;
      const pick = state.sampleUsers[Math.floor(Math.random() * state.sampleUsers.length)];
      $("select-user").value = String(pick.user_idx);
      state.customLat = null;
      state.customLon = null;
      await loadTrajectoryAndRecommend(false);
    });

    $("select-user").addEventListener("change", () => {
      state.customLat = null;
      state.customLon = null;
      loadTrajectoryAndRecommend(false);
    });
    $("select-model").addEventListener("change", () => runRecommendation(false));
    $("select-decay").addEventListener("change", () => runRecommendation(false));

    let debounceTimer = null;
    const onSliderChange = () => {
      $("val-weight").textContent = Number($("slider-weight").value).toFixed(2);
      $("val-alpha").textContent = Number($("slider-alpha").value).toFixed(2);
      $("val-topk").textContent = String($("slider-topk").value);
      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(() => runRecommendation(false), 120);
    };
    $("slider-weight").addEventListener("input", onSliderChange);
    $("slider-alpha").addEventListener("input", onSliderChange);
    $("slider-topk").addEventListener("input", onSliderChange);

    $("btn-run-recommend").addEventListener("click", () => {
      if (window.innerWidth < 768) $("control-panel").classList.remove("mobile-open");
      runRecommendation(true);
    });
    $("btn-pick-anchor").addEventListener("click", () => {
      if (window.innerWidth < 768) $("control-panel").classList.remove("mobile-open");
      window.GeoMapView.setPickAnchorMode(true);
      showToast("请在地图上点击任意位置作为临时推荐起点");
    });
    $("btn-reset-anchor").addEventListener("click", () => {
      state.customLat = null;
      state.customLon = null;
      window.GeoMapView.setPickAnchorMode(false);
      runRecommendation(false);
      showToast("已恢复为用户真实最后签到锚点");
    });

    ["boroughs", "bgpois", "traj", "rings", "pure", "fused", "gt", "tiles"].forEach((k) => {
      $(`lyr-${k}`).addEventListener("change", (e) => window.GeoMapView.setLayer(k, e.target.checked));
    });

    $("btn-zoom-in").addEventListener("click", () => window.GeoMapView.zoomBy(0.6));
    $("btn-zoom-out").addEventListener("click", () => window.GeoMapView.zoomBy(-0.6));
    $("btn-zoom-focus").addEventListener("click", () => window.GeoMapView.focusOnUser());
    $("btn-zoom-nyc").addEventListener("click", () => window.GeoMapView.resetNYC());

    $("slider-traj").addEventListener("input", (e) => {
      const val = Number(e.target.value);
      updateTrajMeta(val);
      window.GeoMapView.setTrajStep(val);
    });

    $("btn-play-traj").addEventListener("click", () => {
      if (state.playTimer) {
        clearInterval(state.playTimer);
        state.playTimer = null;
        $("btn-play-traj").textContent = "播放轨迹";
        return;
      }
      const maxSteps = Number($("slider-traj").max || 0);
      if (maxSteps <= 1) return;
      let cur = 1;
      $("btn-play-traj").textContent = "暂停";
      state.playTimer = setInterval(() => {
        $("slider-traj").value = String(cur);
        updateTrajMeta(cur);
        window.GeoMapView.setTrajStep(cur);
        cur += 1;
        if (cur > maxSteps) {
          clearInterval(state.playTimer);
          state.playTimer = null;
          $("btn-play-traj").textContent = "播放轨迹";
        }
      }, 150);
    });

    // Benchmark metric switch
    $("bench-metric-select").addEventListener("change", (e) => {
      if (state.metrics && state.overview) {
        window.GeoCharts.renderAllBenchmark(
          state.metrics,
          state.overview.dataset_stats,
          e.target.value
        );
      }
    });

    // Preferences Gallery & Rules Filter
    $("btn-search-pois").addEventListener("click", searchPois);
    $("poi-search-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") searchPois();
    });
    $("poi-search-region").addEventListener("change", searchPois);
    document.querySelectorAll("#poi-category-chips .filter-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        document.querySelectorAll("#poi-category-chips .filter-chip").forEach((c) => c.classList.remove("active"));
        chip.classList.add("active");
        state.catFilter = chip.dataset.cat || "";
        $("poi-search-input").value = "";
        searchPois();
      });
    });
    document.querySelectorAll("#pref-filter-tabs .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#pref-filter-tabs .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.prefFilter = btn.dataset.ptype;
        renderRulesList();
      });
    });
    $("btn-refresh-prefs").addEventListener("click", refreshPreferences);

    // History
    $("btn-refresh-history").addEventListener("click", refreshHistory);
    $("btn-clear-history").addEventListener("click", async () => {
      if (!state.user) {
        openAuthModal("login");
        return;
      }
      await window.GeoAPI.clearHistory();
      showToast("已清空全部历史记录");
      refreshHistory();
    });
  }

  async function bootstrap() {
    bindEvents();
    await window.GeoMapView.init("map-canvas", "map-tooltip", (lat, lon) => {
      state.customLat = lat;
      state.customLon = lon;
      showToast(`已设置自定义起点 (${lat.toFixed(4)}, ${lon.toFixed(4)})`);
      runRecommendation(false);
    });

    const [meRes, ovRes, metRes, poisRes] = await Promise.all([
      window.GeoAPI.me(),
      window.GeoAPI.overview(),
      window.GeoAPI.metrics(),
      window.GeoAPI.mapPois(2400),
    ]);

    state.user = meRes.authenticated ? meRes.user : null;
    renderAuthArea();

    state.overview = ovRes;
    state.metrics = metRes;
    const ds = ovRes.dataset_stats;
    $("dataset-pill").textContent = `Foursquare NYC · ${ds.num_users} 用户 · ${ds.num_pois} POI`;

    const bestKey = metRes.best_model_key || "gcn_spatial";
    $("select-model").innerHTML = ovRes.models
      .map(
        (m) =>
          `<option value="${m.key}" ${m.key === bestKey ? "selected" : ""}>${m.label}${m.key === bestKey ? " ★" : ""}</option>`
      )
      .join("");

    const def = ovRes.default_fusion || {};
    if (def.decay_mode) $("select-decay").value = def.decay_mode;
    if (def.weight_geo !== undefined) {
      $("slider-weight").value = def.weight_geo;
      $("val-weight").textContent = Number(def.weight_geo).toFixed(2);
    }
    if (def.decay_alpha !== undefined) {
      $("slider-alpha").value = def.decay_alpha;
      $("val-alpha").textContent = Number(def.decay_alpha).toFixed(2);
    }

    window.GeoMapView.setBgPois(poisRes.pois || []);
    await loadUserList("all");
    await loadTrajectoryAndRecommend(false);
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();
