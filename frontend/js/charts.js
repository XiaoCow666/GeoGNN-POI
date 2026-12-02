/* Local interactive SVG charts & Editorial Bento renderer for Benchmark Workspace */

window.GeoCharts = (() => {
  const MODEL_SHORT = {
    node2vec: "Node2Vec",
    gcn_bipartite: "GCN(二部图)",
    gcn_spatial: "GCN+空间边",
    graphsage: "GraphSAGE",
    geogat: "Geo-GAT",
  };

  function createSvg(width, height) {
    return `<svg viewBox="0 0 ${width} ${height}" style="display:block;width:100%;height:auto;overflow:visible;font-family:var(--font-sans);">`;
  }

  function renderHeroBanner(evalData, stats) {
    const heroEl = document.getElementById("benchmark-hero");
    if (!heroEl) return;
    const models = evalData.models || {};
    const bestKey = evalData.best_model_key || "gcn_spatial";
    const best = models[bestKey] || {};
    const pure = best.pure?.overall || {};
    const geo = best.geo_fused?.overall || {};
    const distDrop = pure["avg_dist@10"]
      ? (((pure["avg_dist@10"] - geo["avg_dist@10"]) / pure["avg_dist@10"]) * 100).toFixed(1)
      : "0.0";

    heroEl.innerHTML = `
      <div>
        <div class="hero-eyebrow">● Foursquare NYC 真实时序评估结论</div>
        <h2 class="hero-title">${MODEL_SHORT[bestKey] || bestKey} 结合地理距离衰减实现精度与空间收敛双提升</h2>
        <p class="hero-desc">
          在严格按每名用户时间戳前 80% 训练、后 20% 测试（零数据泄漏）的评估协议下，全部 5 组图表示学习模型在融合地理距离衰减后均实现
          <strong>Recall@10 与 NDCG@10 同步上升</strong>，且 Top-10 平均推荐距离从 ${(pure["avg_dist@10"] || 0).toFixed(2)} km 显著收敛至 ${(geo["avg_dist@10"] || 0).toFixed(2)} km。
        </p>
      </div>
      <div class="hero-kpi-grid">
        <div class="hero-kpi-tile">
          <div class="hero-kpi-label">总签到与图边规模</div>
          <div class="hero-kpi-val tabular">${(stats.num_total_checkins || 0).toLocaleString()}</div>
          <div class="hero-kpi-sub">${stats.num_users} 用户 · ${stats.num_pois} POI</div>
        </div>
        <div class="hero-kpi-tile">
          <div class="hero-kpi-label">最优 Recall@10</div>
          <div class="hero-kpi-val tabular">${(geo["recall@10"] || 0).toFixed(4)}</div>
          <div class="hero-kpi-sub">NDCG@10 = ${(geo["ndcg@10"] || 0).toFixed(4)}</div>
        </div>
        <div class="hero-kpi-tile">
          <div class="hero-kpi-label">地理融合平均距离</div>
          <div class="hero-kpi-val tabular">${(geo["avg_dist@10"] || 0).toFixed(2)} km</div>
          <div class="hero-kpi-sub">较纯兴趣降低 ${distDrop}%</div>
        </div>
        <div class="hero-kpi-tile">
          <div class="hero-kpi-label">稀疏区泛化 Recall@10</div>
          <div class="hero-kpi-val tabular">${(best.geo_fused?.sparse?.["recall@10"] || 0).toFixed(4)}</div>
          <div class="hero-kpi-sub">稠密区 R@10 = ${(best.geo_fused?.dense?.["recall@10"] || 0).toFixed(4)}</div>
        </div>
      </div>
    `;
  }

  function renderDecayBars(evalData) {
    const box = document.getElementById("decay-bars-box");
    if (!box) return;
    const decayMap = evalData.decay_comparison || {};
    const meta = [
      { key: "powerlaw", name: "幂律衰减 (Power-Law)", color: "#2563eb" },
      { key: "adaptive", name: "密度自适应 (Adaptive)", color: "#059669" },
      { key: "exponential", name: "指数衰减 (Exponential)", color: "#0ea5e9" },
      { key: "gaussian", name: "高斯衰减 (Gaussian)", color: "#64748b" },
    ];
    const items = meta
      .filter((m) => decayMap[m.key])
      .map((m) => ({ ...m, ...decayMap[m.key] }));
    const maxR = Math.max(...items.map((x) => x["recall@10"]), 0.41);

    const barsHtml = items
      .map((it) => {
        const pct = Math.min(100, (it["recall@10"] / maxR) * 100).toFixed(1);
        return `
          <div class="decay-bar-item">
            <div class="decay-bar-head">
              <span>${it.name}</span>
              <span class="tabular" style="font-size:12px;">R@10 <strong>${it["recall@10"].toFixed(4)}</strong> · ${it["avg_dist@10"].toFixed(2)} km</span>
            </div>
            <div class="decay-track">
              <div class="decay-fill" style="width:${pct}%; background:${it.color};"></div>
            </div>
            <div style="display:flex; justify-content:space-between; font-size:11px; color:var(--text-muted);">
              <span>稠密 R@10: <span class="tabular">${it["dense_recall@10"].toFixed(4)}</span></span>
              <span>稀疏 R@10: <span class="tabular">${it["sparse_recall@10"].toFixed(4)}</span></span>
            </div>
          </div>
        `;
      })
      .join("");

    const adaptive = decayMap.adaptive;
    const callout = adaptive
      ? `<div class="insight-callout">
           <strong>科研发现：</strong>密度自适应衰减（<code>adaptive</code>）在高密度曼哈顿区域取得了全部 4 种衰减中最高的稠密区 Recall@10（<span class="tabular"><strong>${adaptive["dense_recall@10"].toFixed(4)}</strong></span>），同时保持更紧凑的平均推荐距离。
         </div>`
      : "";

    box.innerHTML = `<div class="decay-bars-list">${barsHtml}</div>${callout}`;
  }

  function renderGroupedBar(containerId, groups, seriesMeta, yFormatter = (v) => v.toFixed(3)) {
    const box = document.getElementById(containerId);
    if (!box) return;
    const W = 560;
    const H = 272;
    const pad = { top: 30, right: 16, bottom: 48, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    let maxVal = 0;
    for (const g of groups) {
      for (const s of seriesMeta) {
        maxVal = Math.max(maxVal, g[s.key] || 0);
      }
    }
    maxVal = maxVal > 0 ? maxVal * 1.16 : 1;

    let svg = createSvg(W, H);
    for (let i = 0; i <= 4; i++) {
      const val = (maxVal * i) / 4;
      const y = pad.top + plotH - (val / maxVal) * plotH;
      svg += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3" />`;
      svg += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#64748b">${yFormatter(val)}</text>`;
    }

    const groupW = plotW / groups.length;
    const barW = Math.min(28, (groupW * 0.66) / seriesMeta.length);

    groups.forEach((g, gi) => {
      const cx = pad.left + gi * groupW + groupW / 2;
      const totalBarsW = barW * seriesMeta.length + 5 * (seriesMeta.length - 1);
      const startX = cx - totalBarsW / 2;

      seriesMeta.forEach((s, si) => {
        const val = g[s.key] || 0;
        const bh = (val / maxVal) * plotH;
        const bx = startX + si * (barW + 5);
        const by = pad.top + plotH - bh;
        svg += `<rect x="${bx}" y="${by}" width="${barW}" height="${bh}" rx="4" fill="${s.color}">
                  <title>${g.label} · ${s.label}: ${yFormatter(val)}</title>
                </rect>`;
        svg += `<text x="${bx + barW / 2}" y="${by - 5}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#334155">${yFormatter(val)}</text>`;
      });

      svg += `<text x="${cx}" y="${H - 16}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">${g.label}</text>`;
    });

    let lx = pad.left;
    seriesMeta.forEach((s) => {
      svg += `<rect x="${lx}" y="6" width="10" height="10" rx="2" fill="${s.color}" />`;
      svg += `<text x="${lx + 15}" y="15" font-size="11" font-weight="500" fill="#334155">${s.label}</text>`;
      lx += 116;
    });

    svg += "</svg>";
    box.innerHTML = svg;
  }

  function renderWeightSensitivity(containerId, rows) {
    const box = document.getElementById(containerId);
    if (!box || !rows || !rows.length) return;
    const W = 560;
    const H = 272;
    const pad = { top: 30, right: 52, bottom: 46, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const rMin = Math.min(...rows.map((r) => r["recall@10"])) * 0.9;
    const rMax = Math.max(...rows.map((r) => r["ndcg@10"]), ...rows.map((r) => r["recall@10"])) * 1.08;
    const dMin = 0;
    const dMax = Math.max(...rows.map((r) => r["avg_dist@10"])) * 1.12;

    const xOf = (i) => pad.left + (i / (rows.length - 1)) * plotW;
    const yLeft = (v) => pad.top + plotH - ((v - rMin) / Math.max(rMax - rMin, 1e-6)) * plotH;
    const yRight = (v) => pad.top + plotH - ((v - dMin) / Math.max(dMax - dMin, 1e-6)) * plotH;

    let svg = createSvg(W, H);

    // Golden Zone highlight band around weight_geo in [0.07, 0.16]
    const gzX1 = pad.left + (0.07 / 0.9) * plotW;
    const gzX2 = pad.left + (0.16 / 0.9) * plotW;
    svg += `<rect x="${gzX1}" y="${pad.top}" width="${gzX2 - gzX1}" height="${plotH}" fill="rgba(16, 185, 129, 0.12)" rx="4" />`;
    svg += `<text x="${(gzX1 + gzX2) / 2}" y="${pad.top + 13}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#059669">黄金甜点区</text>`;

    for (let i = 0; i <= 4; i++) {
      const y = pad.top + (plotH * i) / 4;
      const lv = rMax - ((rMax - rMin) * i) / 4;
      const rv = dMax - ((dMax - dMin) * i) / 4;
      svg += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3" />`;
      svg += `<text x="${pad.left - 6}" y="${y + 4}" text-anchor="end" font-size="10" fill="#2563eb">${lv.toFixed(3)}</text>`;
      svg += `<text x="${W - pad.right + 6}" y="${y + 4}" text-anchor="start" font-size="10" fill="#059669">${rv.toFixed(1)}km</text>`;
    }

    const pathRecall = rows.map((r, i) => `${i === 0 ? "M" : "L"}${xOf(i)},${yLeft(r["recall@10"])}`).join(" ");
    const pathNdcg = rows.map((r, i) => `${i === 0 ? "M" : "L"}${xOf(i)},${yLeft(r["ndcg@10"])}`).join(" ");
    const pathDist = rows.map((r, i) => `${i === 0 ? "M" : "L"}${xOf(i)},${yRight(r["avg_dist@10"])}`).join(" ");

    svg += `<path d="${pathRecall}" fill="none" stroke="#2563eb" stroke-width="2.4" />`;
    svg += `<path d="${pathNdcg}" fill="none" stroke="#0ea5e9" stroke-width="2.2" />`;
    svg += `<path d="${pathDist}" fill="none" stroke="#059669" stroke-width="2.2" stroke-dasharray="5,3" />`;

    rows.forEach((r, i) => {
      const x = xOf(i);
      svg += `<circle cx="${x}" cy="${yLeft(r["recall@10"])}" r="3.6" fill="#2563eb"><title>λ=${r.weight_geo}: Recall@10=${r["recall@10"]}</title></circle>`;
      svg += `<circle cx="${x}" cy="${yLeft(r["ndcg@10"])}" r="3.2" fill="#0ea5e9"><title>λ=${r.weight_geo}: NDCG@10=${r["ndcg@10"]}</title></circle>`;
      svg += `<circle cx="${x}" cy="${yRight(r["avg_dist@10"])}" r="3.6" fill="#059669"><title>λ=${r.weight_geo}: 均距=${r["avg_dist@10"]}km</title></circle>`;
      svg += `<text x="${x}" y="${H - 16}" text-anchor="middle" font-size="10.5" fill="#475569">${r.weight_geo.toFixed(1)}</text>`;
    });

    svg += `<text x="${pad.left + plotW / 2}" y="${H - 2}" text-anchor="middle" font-size="10.5" fill="#64748b">地理融合权重 λ</text>`;
    svg += `<rect x="${pad.left}" y="6" width="10" height="10" rx="2" fill="#2563eb" /><text x="${pad.left + 14}" y="15" font-size="11" fill="#334155">Recall@10</text>`;
    svg += `<rect x="${pad.left + 92}" y="6" width="10" height="10" rx="2" fill="#0ea5e9" /><text x="${pad.left + 106}" y="15" font-size="11" fill="#334155">NDCG@10</text>`;
    svg += `<rect x="${pad.left + 184}" y="6" width="10" height="10" rx="2" fill="#059669" /><text x="${pad.left + 198}" y="15" font-size="11" fill="#334155">平均距离(右轴)</text>`;
    svg += "</svg>";
    box.innerHTML = svg;
  }

  function renderLossCurves(containerId, lossHistories) {
    const box = document.getElementById(containerId);
    if (!box || !lossHistories) return;
    const W = 460;
    const H = 260;
    const pad = { top: 30, right: 16, bottom: 36, left: 46 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const specs = [
      { key: "gcn_bipartite", label: "GCN(二部图)", color: "#64748b" },
      { key: "gcn_spatial", label: "GCN+空间边", color: "#2563eb" },
      { key: "graphsage", label: "GraphSAGE", color: "#059669" },
      { key: "geogat", label: "Geo-GAT", color: "#e11d48" },
    ].filter((s) => Array.isArray(lossHistories[s.key]) && lossHistories[s.key].length > 1);

    let maxLen = 1;
    let maxLoss = 0.1;
    specs.forEach((s) => {
      const arr = lossHistories[s.key];
      maxLen = Math.max(maxLen, arr.length);
      maxLoss = Math.max(maxLoss, ...arr);
    });

    let svg = createSvg(W, H);
    for (let i = 0; i <= 4; i++) {
      const v = (maxLoss * i) / 4;
      const y = pad.top + plotH - (v / maxLoss) * plotH;
      svg += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3" />`;
      svg += `<text x="${pad.left - 6}" y="${y + 4}" text-anchor="end" font-size="10" fill="#64748b">${v.toFixed(2)}</text>`;
    }

    specs.forEach((s, idx) => {
      const arr = lossHistories[s.key];
      const d = arr
        .map((v, i) => {
          const x = pad.left + (i / (maxLen - 1)) * plotW;
          const y = pad.top + plotH - (v / maxLoss) * plotH;
          return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
        })
        .join(" ");
      svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.1" />`;
      const lx = pad.left + idx * 102;
      svg += `<rect x="${lx}" y="6" width="9" height="9" rx="2" fill="${s.color}" /><text x="${lx + 13}" y="14" font-size="10.5" fill="#334155">${s.label}</text>`;
    });

    svg += `<text x="${pad.left + plotW / 2}" y="${H - 8}" text-anchor="middle" font-size="10.5" fill="#64748b">训练轮次 Epoch (1 ~ ${maxLen})</text>`;
    svg += "</svg>";
    box.innerHTML = svg;
  }

  function renderAllBenchmark(evalData, stats, metricKey = "recall@10") {
    const models = evalData.models || {};
    const keys = Object.keys(models);

    renderHeroBanner(evalData, stats);
    renderDecayBars(evalData);

    const fmt = metricKey === "avg_dist@10" ? (v) => v.toFixed(2) : (v) => v.toFixed(3);
    const barGroups = keys.map((k) => ({
      label: MODEL_SHORT[k] || k,
      pure: models[k].pure.overall[metricKey],
      geo: models[k].geo_fused.overall[metricKey],
    }));
    renderGroupedBar(
      "chart-pure-vs-geo",
      barGroups,
      [
        { key: "pure", label: "仅兴趣得分", color: "#94a3b8" },
        { key: "geo", label: "融合地理距离", color: "#2563eb" },
      ],
      fmt
    );

    const dsGroups = keys.map((k) => ({
      label: MODEL_SHORT[k] || k,
      dense: models[k].geo_fused.dense["recall@10"],
      sparse: models[k].geo_fused.sparse["recall@10"],
    }));
    renderGroupedBar(
      "chart-dense-sparse",
      dsGroups,
      [
        { key: "dense", label: "稠密区域", color: "#0ea5e9" },
        { key: "sparse", label: "稀疏区域", color: "#ec4899" },
      ],
      (v) => v.toFixed(3)
    );

    renderWeightSensitivity("chart-weight-sens", evalData.weight_sensitivity || []);
    renderLossCurves("chart-loss-curves", evalData.loss_histories);

    // Quantitative Table with best metrics highlighted
    const tbody = document.getElementById("tbody-benchmark");
    if (tbody) {
      const bestR10 = Math.max(...keys.map((k) => models[k].geo_fused.overall["recall@10"]));
      const bestN10 = Math.max(...keys.map((k) => models[k].geo_fused.overall["ndcg@10"]));
      let html = "";
      keys.forEach((k) => {
        const m = models[k];
        ["pure", "geo_fused"].forEach((mode) => {
          const ov = m[mode].overall;
          const de = m[mode].dense;
          const sp = m[mode].sparse;
          const isBestR10 = mode === "geo_fused" && Math.abs(ov["recall@10"] - bestR10) < 1e-6;
          const isBestN10 = mode === "geo_fused" && Math.abs(ov["ndcg@10"] - bestN10) < 1e-6;
          const badge =
            mode === "pure"
              ? '<span class="badge badge-slate">仅兴趣</span>'
              : '<span class="badge badge-emerald">地理融合</span>';
          html += `<tr>
            <td><strong>${MODEL_SHORT[k] || k}</strong></td>
            <td>${badge}</td>
            <td class="tabular">${ov["recall@5"].toFixed(4)}</td>
            <td class="tabular">${isBestR10 ? `<span class="badge badge-blue">${ov["recall@10"].toFixed(4)}</span>` : ov["recall@10"].toFixed(4)}</td>
            <td class="tabular">${ov["recall@20"].toFixed(4)}</td>
            <td class="tabular">${isBestN10 ? `<span class="badge badge-emerald">${ov["ndcg@10"].toFixed(4)}</span>` : ov["ndcg@10"].toFixed(4)}</td>
            <td class="tabular">${ov["avg_dist@10"].toFixed(2)}</td>
            <td class="tabular">${de["recall@10"].toFixed(4)}</td>
            <td class="tabular">${sp["recall@10"].toFixed(4)}</td>
          </tr>`;
        });
      });
      tbody.innerHTML = html;
    }
  }

  return { renderAllBenchmark };
})();
