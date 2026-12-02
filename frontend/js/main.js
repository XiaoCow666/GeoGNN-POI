/* Main application controller for GeoGNN-POI workbench, benchmark, preferences & history */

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

  // ---------------- Auth Management ----------------
  function renderAuthArea() {
    const area = $("auth-area");
    if (state.user) {
      area.innerHTML = `
        <div class="user-pill">
          <span>@${state.user.username}</span>
          <button class="btn btn-sm" id="btn-logout" style="padding:2px 8px;">登出</button>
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

  // ---------------- Workbench & Recommendation ----------------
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
          `<option value="${u.user_idx}">User #${u.user_idx} (${u.region_type === "dense" ? "稠密" : "稀疏"} · 训练${u.train_count}/测试${u.test_count})</option>`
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
      renderComparisonDock(rec);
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

  function renderComparisonDock(rec) {
    const s = rec.summary;
    const badges = $("dock-summary-badges");
    badges.innerHTML = `
      <span class="badge badge-slate">User #${rec.user_idx} (${rec.user_region === "dense" ? "稠密" : "稀疏"})</span>
      <span class="badge badge-blue">纯兴趣均距: ${s.pure_avg_dist_km} km</span>
      <span class="badge badge-emerald">融合均距: ${s.fused_avg_dist_km} km (↓${s.dist_reduction_pct}%)</span>
      <span class="badge badge-amber">测试集命中: ${s.pure_hits} → ${s.fused_hits} / ${s.test_ground_truth_count}</span>
    `;
    $("pure-col-meta").textContent = `均距 ${s.pure_avg_dist_km} km · 命中 ${s.pure_hits}`;
    $("fused-col-meta").textContent = `均距 ${s.fused_avg_dist_km} km · 命中 ${s.fused_hits}`;

    const makeActionBtns = (poiIdx) => `
      <button class="btn btn-sm" style="padding:2px 5px;" onclick="window._quickPref(${poiIdx}, 'favorite')" title="收藏">★</button>
      <button class="btn btn-sm btn-danger" style="padding:2px 5px;" onclick="window._quickPref(${poiIdx}, 'blocked')" title="屏蔽">✕</button>
    `;

    $("tbody-pure").innerHTML = rec.pure_top_k
      .map(
        (it) => `
      <tr class="rec-row" data-poi="${it.poi_idx}">
        <td class="tabular"><strong>${it.rank}</strong></td>
        <td>
          <div>${it.name}</div>
          ${it.is_favorite ? '<span class="badge badge-amber" style="font-size:10px;">已收藏</span>' : ""}
        </td>
        <td class="tabular">${it.distance_km.toFixed(2)}</td>
        <td class="tabular">${it.interest_score.toFixed(3)}</td>
        <td>${it.hit_test ? '<span class="badge badge-amber">命中真值</span>' : '<span class="badge badge-slate">候选</span>'}</td>
        <td>${makeActionBtns(it.poi_idx)}</td>
      </tr>`
      )
      .join("");

    $("tbody-fused").innerHTML = rec.fused_top_k
      .map((it) => {
        const deltaStr =
          it.rank_delta > 0
            ? `<span class="badge badge-emerald tabular">↑${it.rank_delta}</span>`
            : it.rank_delta < 0
            ? `<span class="badge badge-rose tabular">↓${Math.abs(it.rank_delta)}</span>`
            : `<span class="badge badge-slate tabular">-</span>`;
        return `
      <tr class="rec-row" data-poi="${it.poi_idx}">
        <td class="tabular"><strong>${it.rank}</strong></td>
        <td>
          <div>${it.name}</div>
          ${it.hit_test ? '<span class="badge badge-amber" style="font-size:10px;">★ 命中真值</span>' : ""}
          ${it.is_favorite ? '<span class="badge badge-blue" style="font-size:10px;">已收藏</span>' : ""}
        </td>
        <td class="tabular"><strong>${it.distance_km.toFixed(2)}</strong></td>
        <td class="tabular">${it.final_score.toFixed(3)}</td>
        <td>${deltaStr}</td>
        <td>${makeActionBtns(it.poi_idx)}</td>
      </tr>`;
      })
      .join("");

    document.querySelectorAll(".rec-row").forEach((tr) => {
      const pIdx = Number(tr.dataset.poi);
      tr.addEventListener("mouseenter", () => window.GeoMapView.setHighlightPoi(pIdx));
      tr.addEventListener("mouseleave", () => window.GeoMapView.setHighlightPoi(null));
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

  // ---------------- Preferences Workspace ----------------
  async function searchPois() {
    const q = $("poi-search-input").value.trim();
    const reg = $("poi-search-region").value;
    const data = await window.GeoAPI.searchPois(q, reg, 60);
    $("tbody-poi-search").innerHTML = (data.pois || [])
      .map(
        (p) => `
      <tr>
        <td><strong>${p.name}</strong></td>
        <td><span class="badge ${p.region_type === "dense" ? "badge-blue" : "badge-rose"}">${p.region_type === "dense" ? "稠密" : "稀疏"}</span></td>
        <td class="tabular">${p.total_checkins}</td>
        <td style="display:flex;gap:4px;">
          <button class="btn btn-sm" onclick="window._addPrefFromSearch(${p.poi_idx}, 'favorite')">收藏</button>
          <button class="btn btn-sm btn-danger" onclick="window._addPrefFromSearch(${p.poi_idx}, 'blocked')">屏蔽</button>
        </td>
      </tr>`
      )
      .join("");
  }

  window._addPrefFromSearch = async (poiIdx, prefType) => {
    if (!state.user) {
      openAuthModal("login");
      return;
    }
    try {
      await window.GeoAPI.addPreference(poiIdx, prefType, "列表管理添加");
      showToast("规则已添加");
      refreshPreferences();
      runRecommendation(false);
    } catch (err) {
      showToast(err.message);
    }
  };

  async function refreshPreferences() {
    const tbody = $("tbody-my-prefs");
    if (!state.user) {
      tbody.innerHTML = `<tr><td colspan="5" style="text-align:center;color:var(--text-muted);padding:24px;">请先登录后查看和管理个人 POI 收藏/屏蔽名单</td></tr>`;
      return;
    }
    try {
      const data = await window.GeoAPI.listPreferences();
      const rows = data.preferences || [];
      if (!rows.length) {
        tbody.innerHTML = `<tr><td colspan="5" style="text-align:center;color:var(--text-muted);padding:24px;">暂无收藏或屏蔽规则</td></tr>`;
        return;
      }
      tbody.innerHTML = rows
        .map(
          (r) => `
        <tr>
          <td>${r.pref_type === "favorite" ? '<span class="badge badge-emerald">收藏</span>' : '<span class="badge badge-rose">屏蔽</span>'}</td>
          <td><strong>${r.poi_name}</strong></td>
          <td>${r.note || "-"}</td>
          <td class="tabular">${r.created_at}</td>
          <td><button class="btn btn-sm btn-danger" onclick="window._delPref(${r.pref_id})">移除</button></td>
        </tr>`
        )
        .join("");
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

  // ---------------- History Workspace ----------------
  async function refreshHistory() {
    const tbody = $("tbody-history");
    if (!state.user) {
      tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;color:var(--text-muted);padding:24px;">请先登录后查看历史推荐记录</td></tr>`;
      return;
    }
    try {
      const data = await window.GeoAPI.listHistory();
      const rows = data.history || [];
      if (!rows.length) {
        tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;color:var(--text-muted);padding:24px;">暂无推荐历史记录</td></tr>`;
        return;
      }
      tbody.innerHTML = rows
        .map(
          (r) => `
        <tr>
          <td class="tabular">${r.created_at}</td>
          <td class="tabular">User #${r.target_dataset_user_idx}</td>
          <td><span class="badge badge-blue">${r.model_name}</span></td>
          <td class="tabular">${r.decay_type} (α=${r.decay_alpha}, λ=${r.weight_geo})</td>
          <td class="tabular">${r.anchor_lat.toFixed(4)}, ${r.anchor_lon.toFixed(4)}</td>
          <td class="tabular">${r.pure_avg_dist.toFixed(2)} km</td>
          <td class="tabular" style="color:var(--accent-emerald);font-weight:700;">${r.fused_avg_dist.toFixed(2)} km</td>
          <td style="display:flex;gap:6px;">
            <button class="btn btn-sm btn-primary" onclick="window._replayHistory(${r.log_id})">复盘</button>
            <button class="btn btn-sm btn-danger" onclick="window._delHistory(${r.log_id})">删除</button>
          </td>
        </tr>`
        )
        .join("");
    } catch (err) {
      showToast(err.message);
    }
  }

  window._replayHistory = async (logId) => {
    try {
      const res = await window.GeoAPI.getHistoryDetail(logId);
      const d = res.detail;
      // Switch to workbench tab
      document.querySelector('.nav-tab[data-tab="workbench"]').click();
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

      // Ensure user exists in dropdown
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
      renderComparisonDock(d);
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

  // ---------------- Event Wiring ----------------
  function bindEvents() {
    // Workspace Tabs
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".nav-tab").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".workspace").forEach((w) => w.classList.remove("active"));
        btn.classList.add("active");
        const tab = btn.dataset.tab;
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
      });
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

    // Control panel & dock toggles
    $("btn-toggle-controls").addEventListener("click", () => {
      const p = $("control-panel");
      p.classList.toggle("collapsed");
      $("btn-toggle-controls").textContent = p.classList.contains("collapsed") ? "展开" : "收起";
    });
    $("btn-toggle-layers").addEventListener("click", () => {
      const p = $("layer-panel");
      p.classList.toggle("collapsed");
      $("btn-toggle-layers").textContent = p.classList.contains("collapsed") ? "+" : "-";
    });
    $("btn-toggle-dock").addEventListener("click", () => {
      const d = $("dock-drawer");
      d.classList.toggle("collapsed");
      $("scrubber-bar").classList.toggle("dock-open", !d.classList.contains("collapsed"));
      $("btn-toggle-dock").textContent = d.classList.contains("collapsed") ? "展开对照面板" : "折叠对照面板";
    });

    // Region filter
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

    $("btn-run-recommend").addEventListener("click", () => runRecommendation(true));
    $("btn-pick-anchor").addEventListener("click", () => {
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

    // Layer checkboxes
    ["boroughs", "bgpois", "traj", "rings", "pure", "fused", "gt", "tiles"].forEach((k) => {
      $(`lyr-${k}`).addEventListener("change", (e) => window.GeoMapView.setLayer(k, e.target.checked));
    });

    // Zoom controls
    $("btn-zoom-in").addEventListener("click", () => window.GeoMapView.zoomBy(0.6));
    $("btn-zoom-out").addEventListener("click", () => window.GeoMapView.zoomBy(-0.6));
    $("btn-zoom-focus").addEventListener("click", () => window.GeoMapView.focusOnUser());
    $("btn-zoom-nyc").addEventListener("click", () => window.GeoMapView.resetNYC());

    // Trajectory Scrubber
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

    // Preferences & History buttons
    $("btn-search-pois").addEventListener("click", searchPois);
    $("btn-refresh-prefs").addEventListener("click", refreshPreferences);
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

    // Populate model selector
    const bestKey = metRes.best_model_key || "gcn_spatial";
    $("select-model").innerHTML = ovRes.models
      .map(
        (m) =>
          `<option value="${m.key}" ${m.key === bestKey ? "selected" : ""}>${m.label}${m.key === bestKey ? " ★" : ""}</option>`
      )
      .join("");

    // Sync default fusion values from evaluation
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
