/* Local interactive SVG charts for the Multi-Algorithm Benchmark Workspace */

window.GeoCharts = (() => {
  const MODEL_SHORT = {
    node2vec: "Node2Vec",
    gcn_bipartite: "GCN(二部图)",
    gcn_spatial: "GCN+空间边",
    graphsage: "GraphSAGE",
    geogat: "Geo-GAT",
  };

  function createSvg(width, height) {
    return `<svg viewBox="0 0 ${width} ${height}" width="100%" height="100%" style="overflow:visible;font-family:var(--font-sans);">`;
  }

  function renderGroupedBar(containerId, groups, seriesMeta, yFormatter = (v) => v.toFixed(3)) {
    const box = document.getElementById(containerId);
    if (!box) return;
    const W = 540;
    const H = 265;
    const pad = { top: 28, right: 20, bottom: 44, left: 50 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    let maxVal = 0;
    for (const g of groups) {
      for (const s of seriesMeta) {
        maxVal = Math.max(maxVal, g[s.key] || 0);
      }
    }
    maxVal = maxVal > 0 ? maxVal * 1.15 : 1;

    let svg = createSvg(W, H);

    // Gridlines
    for (let i = 0; i <= 4; i++) {
      const val = (maxVal * i) / 4;
      const y = pad.top + plotH - (val / maxVal) * plotH;
      svg += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3" />`;
      svg += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#64748b">${yFormatter(val)}</text>`;
    }

    const groupW = plotW / groups.length;
    const barW = Math.min(26, (groupW * 0.68) / seriesMeta.length);

    groups.forEach((g, gi) => {
      const cx = pad.left + gi * groupW + groupW / 2;
      const totalBarsW = barW * seriesMeta.length + 4 * (seriesMeta.length - 1);
      const startX = cx - totalBarsW / 2;

      seriesMeta.forEach((s, si) => {
        const val = g[s.key] || 0;
        const bh = (val / maxVal) * plotH;
        const bx = startX + si * (barW + 4);
        const by = pad.top + plotH - bh;
        svg += `<rect x="${bx}" y="${by}" width="${barW}" height="${bh}" rx="3" fill="${s.color}">
                  <title>${g.label} · ${s.label}: ${yFormatter(val)}</title>
                </rect>`;
        svg += `<text x="${bx + barW / 2}" y="${by - 4}" text-anchor="middle" font-size="9.5" fill="#334155">${yFormatter(val)}</text>`;
      });

      svg += `<text x="${cx}" y="${H - 18}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">${g.label}</text>`;
    });

    // Legend
    let lx = pad.left;
    seriesMeta.forEach((s) => {
      svg += `<rect x="${lx}" y="6" width="10" height="10" rx="2" fill="${s.color}" />`;
      svg += `<text x="${lx + 14}" y="15" font-size="11" fill="#334155">${s.label}</text>`;
      lx += 110;
    });

    svg += "</svg>";
    box.innerHTML = svg;
  }

  function renderWeightSensitivity(containerId, rows) {
    const box = document.getElementById(containerId);
    if (!box || !rows || !rows.length) return;
    const W = 540;
    const H = 265;
    const pad = { top: 28, right: 52, bottom: 40, left: 50 };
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
      svg += `<circle cx="${x}" cy="${yLeft(r["recall@10"])}" r="3.5" fill="#2563eb"><title>λ=${r.weight_geo}: Recall@10=${r["recall@10"]}</title></circle>`;
      svg += `<circle cx="${x}" cy="${yLeft(r["ndcg@10"])}" r="3.2" fill="#0ea5e9"><title>λ=${r.weight_geo}: NDCG@10=${r["ndcg@10"]}</title></circle>`;
      svg += `<circle cx="${x}" cy="${yRight(r["avg_dist@10"])}" r="3.5" fill="#059669"><title>λ=${r.weight_geo}: 均距=${r["avg_dist@10"]}km</title></circle>`;
      svg += `<text x="${x}" y="${H - 16}" text-anchor="middle" font-size="10.5" fill="#475569">${r.weight_geo.toFixed(1)}</text>`;
    });

    svg += `<text x="${pad.left + plotW / 2}" y="${H - 2}" text-anchor="middle" font-size="10.5" fill="#64748b">地理融合权重 λ</text>`;
    svg += `<rect x="${pad.left}" y="6" width="10" height="10" rx="2" fill="#2563eb" /><text x="${pad.left + 14}" y="15" font-size="11" fill="#334155">Recall@10</text>`;
    svg += `<rect x="${pad.left + 90}" y="6" width="10" height="10" rx="2" fill="#0ea5e9" /><text x="${pad.left + 104}" y="15" font-size="11" fill="#334155">NDCG@10</text>`;
    svg += `<rect x="${pad.left + 180}" y="6" width="10" height="10" rx="2" fill="#059669" /><text x="${pad.left + 194}" y="15" font-size="11" fill="#334155">平均距离(右轴)</text>`;
    svg += "</svg>";
    box.innerHTML = svg;
  }

  function renderLossCurves(containerId, lossHistories) {
    const box = document.getElementById(containerId);
    if (!box || !lossHistories) return;
    const W = 1080;
    const H = 250;
    const pad = { top: 28, right: 24, bottom: 36, left: 52 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const specs = [
      { key: "gcn_bipartite", label: "GCN (纯二部图)", color: "#64748b" },
      { key: "gcn_spatial", label: "GCN+Spatial", color: "#2563eb" },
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
      svg += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#64748b">${v.toFixed(2)}</text>`;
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
      svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.2" />`;
      const lx = pad.left + idx * 145;
      svg += `<rect x="${lx}" y="6" width="12" height="10" rx="2" fill="${s.color}" /><text x="${lx + 16}" y="15" font-size="11" fill="#334155">${s.label}</text>`;
    });

    svg += `<text x="${pad.left + plotW / 2}" y="${H - 6}" text-anchor="middle" font-size="11" fill="#64748b">训练轮次 Epoch (1 ~ ${maxLen})</text>`;
    svg += "</svg>";
    box.innerHTML = svg;
  }

  function renderAllBenchmark(evalData, stats, metricKey = "recall@10") {
    const models = evalData.models || {};
    const keys = Object.keys(models);
    const bestKey = evalData.best_model_key || "gcn_spatial";
    const best = models[bestKey] || {};
    const bestPure = best.pure?.overall || {};
    const bestGeo = best.geo_fused?.overall || {};
    const distDrop = bestPure["avg_dist@10"]
      ? (((bestPure["avg_dist@10"] - bestGeo["avg_dist@10"]) / bestPure["avg_dist@10"]) * 100).toFixed(1)
      : "0.0";

    const kpiEl = document.getElementById("benchmark-kpis");
    if (kpiEl) {
      kpiEl.innerHTML = `
        <div class="kpi-card">
          <div class="kpi-label">数据集规模 (Foursquare NYC)</div>
          <div class="kpi-val tabular">${(stats.num_total_checkins || 0).toLocaleString()}</div>
          <div class="kpi-sub">${stats.num_users} 用户 · ${stats.num_pois} POI · ${stats.num_spatial_undirected_edges} 空间边</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">最优模型 (${MODEL_SHORT[bestKey] || bestKey}) Recall@10</div>
          <div class="kpi-val tabular">${(bestGeo["recall@10"] || 0).toFixed(4)}</div>
          <div class="kpi-sub">NDCG@10 = ${(bestGeo["ndcg@10"] || 0).toFixed(4)}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">地理融合平均推荐距离</div>
          <div class="kpi-val tabular">${(bestGeo["avg_dist@10"] || 0).toFixed(2)} km</div>
          <div class="kpi-sub">相比纯兴趣 (${(bestPure["avg_dist@10"] || 0).toFixed(2)} km) 降低 ${distDrop}%</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">稀疏区域泛化 Recall@10</div>
          <div class="kpi-val tabular">${(best.geo_fused?.sparse?.["recall@10"] || 0).toFixed(4)}</div>
          <div class="kpi-sub">稠密区域 R@10 = ${(best.geo_fused?.dense?.["recall@10"] || 0).toFixed(4)}</div>
        </div>
      `;
    }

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

    const decayMap = evalData.decay_comparison || {};
    const decayNames = {
      powerlaw: "幂律衰减",
      adaptive: "密度自适应",
      exponential: "指数衰减",
      gaussian: "高斯衰减",
    };
    const decayGroups = Object.keys(decayMap).map((dk) => ({
      label: decayNames[dk] || dk,
      r10: decayMap[dk]["recall@10"],
      n10: decayMap[dk]["ndcg@10"],
    }));
    renderGroupedBar(
      "chart-decay-comp",
      decayGroups,
      [
        { key: "r10", label: "Recall@10", color: "#2563eb" },
        { key: "n10", label: "NDCG@10", color: "#059669" },
      ],
      (v) => v.toFixed(3)
    );

    renderLossCurves("chart-loss-curves", evalData.loss_histories);

    // Table
    const tbody = document.getElementById("tbody-benchmark");
    if (tbody) {
      let html = "";
      keys.forEach((k) => {
        const m = models[k];
        ["pure", "geo_fused"].forEach((mode) => {
          const ov = m[mode].overall;
          const de = m[mode].dense;
          const sp = m[mode].sparse;
          const badge =
            mode === "pure"
              ? '<span class="badge badge-slate">仅兴趣</span>'
              : '<span class="badge badge-emerald">地理融合</span>';
          html += `<tr>
            <td><strong>${m.label || k}</strong></td>
            <td>${badge}</td>
            <td class="tabular">${ov["recall@5"].toFixed(4)}</td>
            <td class="tabular"><strong>${ov["recall@10"].toFixed(4)}</strong></td>
            <td class="tabular">${ov["recall@20"].toFixed(4)}</td>
            <td class="tabular">${ov["ndcg@10"].toFixed(4)}</td>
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
