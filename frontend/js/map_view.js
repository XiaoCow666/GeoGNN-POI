/* High-DPI Canvas Geospatial Engine 2.0:
 * - Offline NYC Borough GeoJSON + Optional Carto Tiles
 * - Touch Pan + Smart Viewport Centering (accounting for Inspector Drawer)
 * - Hover Distance Arc from Anchor to Highlighted POI
 * - Spatiotemporal Trajectory Playback & Distance Rings
 */

window.GeoMapView = (() => {
  const DEFAULT_CENTER = { lat: 40.732, lon: -73.975 };
  const DEFAULT_ZOOM = 11.8;

  let canvas = null;
  let ctx = null;
  let tooltipEl = null;

  let boroughsGeo = null;
  let bgPois = [];
  let trajectoryData = null;
  let recData = null;
  let trajStep = 0;
  let highlightPoi = null; // { poi_idx, lat, lon, distance_km, name }
  let pickAnchorMode = false;
  let onCustomAnchorCallback = null;

  const layers = {
    boroughs: true,
    bgpois: true,
    traj: true,
    rings: true,
    pure: true,
    fused: true,
    gt: true,
    tiles: false,
  };

  let view = {
    lat: DEFAULT_CENTER.lat,
    lon: DEFAULT_CENTER.lon,
    zoom: DEFAULT_ZOOM,
  };

  let isDragging = false;
  let dragMoved = false;
  let dragStart = { x: 0, y: 0, lat: 0, lon: 0 };
  let interactiveHitTargets = [];
  const tileCache = new Map();

  function lonToWorldX(lon, zoom) {
    return ((lon + 180.0) / 360.0) * 256.0 * Math.pow(2, zoom);
  }

  function latToWorldY(lat, zoom) {
    const sinLat = Math.sin((lat * Math.PI) / 180.0);
    const yNorm = 0.5 - Math.log((1 + sinLat) / (1 - sinLat)) / (4 * Math.PI);
    return yNorm * 256.0 * Math.pow(2, zoom);
  }

  function worldXToLon(wx, zoom) {
    return (wx / (256.0 * Math.pow(2, zoom))) * 360.0 - 180.0;
  }

  function worldYToLat(wy, zoom) {
    const n = Math.PI - (2 * Math.PI * wy) / (256.0 * Math.pow(2, zoom));
    return (180.0 / Math.PI) * Math.atan(0.5 * (Math.exp(n) - Math.exp(-n)));
  }

  function project(lat, lon) {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    const cx = lonToWorldX(view.lon, view.zoom);
    const cy = latToWorldY(view.lat, view.zoom);
    return {
      x: lonToWorldX(lon, view.zoom) - cx + w / 2,
      y: latToWorldY(lat, view.zoom) - cy + h / 2,
    };
  }

  function unproject(px, py) {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    const cx = lonToWorldX(view.lon, view.zoom);
    const cy = latToWorldY(view.lat, view.zoom);
    const wx = px - w / 2 + cx;
    const wy = py - h / 2 + cy;
    return {
      lat: worldYToLat(wy, view.zoom),
      lon: worldXToLon(wx, view.zoom),
    };
  }

  function kmToPixels(km, atLat) {
    const worldSize = 256.0 * Math.pow(2, view.zoom);
    const metersPerPixel =
      (40075016.686 * Math.cos((atLat * Math.PI) / 180.0)) / worldSize;
    return (km * 1000.0) / metersPerPixel;
  }

  function resize() {
    if (!canvas || !canvas.parentElement) return;
    const rect = canvas.parentElement.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(rect.width * dpr);
    canvas.height = Math.floor(rect.height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    render();
  }

  function drawRingCoords(ring) {
    if (!ring || ring.length < 2) return;
    ring.forEach((pt, idx) => {
      const p = project(pt[1], pt[0]);
      if (idx === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    });
    ctx.closePath();
  }

  function drawCartoTiles() {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    const zInt = Math.max(9, Math.min(17, Math.round(view.zoom)));
    const scale = Math.pow(2, view.zoom - zInt);
    const tileDrawSize = 256 * scale;

    const cx = lonToWorldX(view.lon, zInt);
    const cy = latToWorldY(view.lat, zInt);
    const halfW = w / (2 * scale);
    const halfH = h / (2 * scale);

    const minTx = Math.floor((cx - halfW) / 256);
    const maxTx = Math.floor((cx + halfW) / 256);
    const minTy = Math.floor((cy - halfH) / 256);
    const maxTy = Math.floor((cy + halfH) / 256);
    const maxIdx = Math.pow(2, zInt);

    for (let tx = minTx; tx <= maxTx; tx++) {
      for (let ty = minTy; ty <= maxTy; ty++) {
        if (ty < 0 || ty >= maxIdx) continue;
        const wrappedTx = ((tx % maxIdx) + maxIdx) % maxIdx;
        const key = `${zInt}/${wrappedTx}/${ty}`;
        let img = tileCache.get(key);
        if (!img) {
          img = new Image();
          img.crossOrigin = "anonymous";
          img.onload = () => render();
          img.src = `https://a.basemaps.cartocdn.com/light_all/${zInt}/${wrappedTx}/${ty}.png`;
          tileCache.set(key, img);
        }
        if (img.complete && img.naturalWidth > 0) {
          const sx = (tx * 256 - cx) * scale + w / 2;
          const sy = (ty * 256 - cy) * scale + h / 2;
          ctx.drawImage(img, sx, sy, tileDrawSize + 0.6, tileDrawSize + 0.6);
        }
      }
    }
  }

  function drawBoroughs() {
    if (!boroughsGeo || !boroughsGeo.features) return;
    ctx.save();
    ctx.fillStyle = layers.tiles ? "rgba(255,255,255,0.10)" : "#ffffff";
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1.2;

    for (const feat of boroughsGeo.features) {
      const geom = feat.geometry || {};
      ctx.beginPath();
      if (geom.type === "Polygon") {
        geom.coordinates.forEach(drawRingCoords);
      } else if (geom.type === "MultiPolygon") {
        geom.coordinates.forEach((poly) => poly.forEach(drawRingCoords));
      }
      ctx.fill();
      ctx.stroke();
    }

    const labels = [
      { name: "Manhattan 曼哈顿", lat: 40.776, lon: -73.968 },
      { name: "Brooklyn 布鲁克林", lat: 40.652, lon: -73.95 },
      { name: "Queens 皇后区", lat: 40.728, lon: -73.81 },
      { name: "Bronx 布朗克斯", lat: 40.846, lon: -73.875 },
      { name: "Staten Island 史泰登岛", lat: 40.583, lon: -74.15 },
    ];
    ctx.font = "600 11px Inter, Microsoft YaHei, sans-serif";
    ctx.fillStyle = "rgba(100, 116, 139, 0.72)";
    ctx.textAlign = "center";
    labels.forEach((lb) => {
      const p = project(lb.lat, lb.lon);
      ctx.fillText(lb.name, p.x, p.y);
    });
    ctx.restore();
  }

  function drawStar(x, y, r, fill, stroke) {
    ctx.save();
    ctx.beginPath();
    for (let i = 0; i < 10; i++) {
      const rad = i % 2 === 0 ? r : r * 0.45;
      const angle = (Math.PI / 5) * i - Math.PI / 2;
      const px = x + Math.cos(angle) * rad;
      const py = y + Math.sin(angle) * rad;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1.25;
      ctx.stroke();
    }
    ctx.restore();
  }

  function render() {
    if (!canvas || !ctx) return;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    interactiveHitTargets = [];

    // 1. Water backdrop
    ctx.fillStyle = "#dce8f2";
    ctx.fillRect(0, 0, w, h);

    if (layers.tiles) drawCartoTiles();
    if (layers.boroughs) drawBoroughs();

    // 2. Background POI density scatter
    if (layers.bgpois && bgPois.length) {
      ctx.save();
      for (const poi of bgPois) {
        const p = project(poi.lat, poi.lon);
        if (p.x < -5 || p.x > w + 5 || p.y < -5 || p.y > h + 5) continue;
        ctx.fillStyle =
          poi.region_type === "dense"
            ? "rgba(239, 68, 68, 0.16)"
            : "rgba(59, 130, 246, 0.15)";
        ctx.beginPath();
        ctx.arc(p.x, p.y, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // 3. Distance Rings around Anchor
    const anchor = recData?.anchor || trajectoryData?.anchor;
    if (layers.rings && anchor) {
      const ap = project(anchor.lat, anchor.lon);
      [1, 3, 5].forEach((km, idx) => {
        const radPx = kmToPixels(km, anchor.lat);
        ctx.save();
        ctx.beginPath();
        ctx.arc(ap.x, ap.y, radPx, 0, Math.PI * 2);
        ctx.fillStyle = idx === 0 ? "rgba(16, 185, 129, 0.06)" : "transparent";
        if (idx === 0) ctx.fill();
        ctx.strokeStyle = "rgba(239, 68, 68, 0.38)";
        ctx.setLineDash([5, 4]);
        ctx.lineWidth = 1.1;
        ctx.stroke();
        ctx.fillStyle = "#dc2626";
        ctx.font = "600 10.5px JetBrains Mono, monospace";
        ctx.fillText(`${km} km`, ap.x + 6, ap.y - radPx + 13);
        ctx.restore();
      });
    }

    // 4. Historical Check-in Trajectory
    if (layers.traj && trajectoryData?.train_trajectory?.length) {
      const seq = trajectoryData.train_trajectory;
      const activeLimit = Math.max(1, Math.min(seq.length, trajStep || seq.length));
      ctx.save();
      ctx.beginPath();
      for (let i = 0; i < activeLimit; i++) {
        const pt = project(seq[i].lat, seq[i].lon);
        if (i === 0) ctx.moveTo(pt.x, pt.y);
        else ctx.lineTo(pt.x, pt.y);
      }
      ctx.strokeStyle = "rgba(71, 85, 105, 0.65)";
      ctx.lineWidth = 1.8;
      ctx.stroke();

      for (let i = 0; i < activeLimit; i++) {
        const pt = project(seq[i].lat, seq[i].lon);
        const isCurrent = i === activeLimit - 1;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, isCurrent ? 5.2 : 3.0, 0, Math.PI * 2);
        ctx.fillStyle = isCurrent ? "#0f172a" : "#64748b";
        ctx.fill();
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 1;
        ctx.stroke();

        interactiveHitTargets.push({
          x: pt.x,
          y: pt.y,
          r: 7,
          info: `<strong>历史签到 #${i + 1}</strong><br/>${seq[i].name}<br/>时间: ${seq[i].local_time}`,
        });
      }
      ctx.restore();
    }

    // 5. Test Ground Truth POIs
    if (layers.gt && trajectoryData?.test_ground_truth?.length) {
      trajectoryData.test_ground_truth.forEach((gt) => {
        const p = project(gt.lat, gt.lon);
        drawStar(p.x, p.y, 7.2, "#f59e0b", "#78350f");
        interactiveHitTargets.push({
          x: p.x,
          y: p.y,
          r: 9,
          info: `<strong>测试集真实访问</strong><br/>${gt.name}<br/>时间: ${gt.local_time}`,
        });
      });
    }

    const hlIdx = highlightPoi ? highlightPoi.poi_idx : null;

    // 6. Pure Interest Top-K
    if (layers.pure && recData?.pure_top_k?.length) {
      recData.pure_top_k.forEach((it) => {
        const p = project(it.lat, it.lon);
        const isHl = hlIdx === it.poi_idx;
        ctx.save();
        ctx.beginPath();
        ctx.arc(p.x, p.y, isHl ? 10.5 : 6.5, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(37, 99, 235, 0.18)";
        ctx.fill();
        ctx.strokeStyle = "#2563eb";
        ctx.lineWidth = isHl ? 3 : 2;
        ctx.stroke();
        ctx.fillStyle = "#1d4ed8";
        ctx.font = "700 10px JetBrains Mono, monospace";
        ctx.fillText(`P${it.rank}`, p.x + 8, p.y - 5);
        ctx.restore();
        interactiveHitTargets.push({
          x: p.x,
          y: p.y,
          r: 9,
          info: `<strong>[仅兴趣 #${it.rank}] ${it.name}</strong><br/>距离: ${it.distance_km} km | 兴趣分: ${it.interest_score}${it.hit_test ? "<br/><span style='color:#fbbf24'>★ 命中测试集真实访问</span>" : ""}`,
        });
      });
    }

    // 7. Geo-Fused Top-K
    if (layers.fused && recData?.fused_top_k?.length) {
      recData.fused_top_k.forEach((it) => {
        const p = project(it.lat, it.lon);
        const isHl = hlIdx === it.poi_idx;
        ctx.save();
        ctx.beginPath();
        ctx.arc(p.x, p.y, isHl ? 11 : 7, 0, Math.PI * 2);
        ctx.fillStyle = it.hit_test ? "#059669" : "#10b981";
        ctx.fill();
        ctx.strokeStyle = it.hit_test ? "#fbbf24" : "#064e3b";
        ctx.lineWidth = it.hit_test || isHl ? 2.5 : 1.4;
        ctx.stroke();
        ctx.fillStyle = "#065f46";
        ctx.font = "700 10px JetBrains Mono, monospace";
        ctx.fillText(`G${it.rank}`, p.x + 8, p.y + 10);
        ctx.restore();
        interactiveHitTargets.push({
          x: p.x,
          y: p.y,
          r: 9,
          info: `<strong>[地理融合 #${it.rank}] ${it.name}</strong><br/>距离: ${it.distance_km} km | 综合分: ${it.final_score}<br/>排名变化: ${it.rank_delta >= 0 ? "+" + it.rank_delta : it.rank_delta}${it.hit_test ? "<br/><span style='color:#fbbf24'>★ 命中测试集真实访问</span>" : ""}`,
        });
      });
    }

    // 8. Hover Distance Arc connecting Anchor -> Highlighted POI
    if (anchor && highlightPoi) {
      const ap = project(anchor.lat, anchor.lon);
      const tp = project(highlightPoi.lat, highlightPoi.lon);
      const midX = (ap.x + tp.x) / 2;
      const midY = (ap.y + tp.y) / 2 - Math.min(48, Math.hypot(tp.x - ap.x, tp.y - ap.y) * 0.22);

      ctx.save();
      ctx.beginPath();
      ctx.moveTo(ap.x, ap.y);
      ctx.quadraticCurveTo(midX, midY, tp.x, tp.y);
      ctx.strokeStyle = "#2563eb";
      ctx.lineWidth = 2.4;
      ctx.setLineDash([6, 4]);
      ctx.stroke();

      // Distance badge at curve apex
      const lbl = `${Number(highlightPoi.distance_km).toFixed(2)} km`;
      ctx.setLineDash([]);
      ctx.font = "700 11px JetBrains Mono, monospace";
      const tw = ctx.measureText(lbl).width + 14;
      const bx = midX - tw / 2;
      const by = (ap.y + tp.y) / 2 - Math.min(26, Math.hypot(tp.x - ap.x, tp.y - ap.y) * 0.11) - 12;
      ctx.fillStyle = "#0f172a";
      ctx.beginPath();
      ctx.roundRect(bx, by, tw, 22, 11);
      ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.textAlign = "center";
      ctx.fillText(lbl, midX, by + 14.5);
      ctx.restore();
    }

    // 9. Anchor Marker on top
    if (anchor) {
      const ap = project(anchor.lat, anchor.lon);
      drawStar(ap.x, ap.y, 11, "#ef4444", "#ffffff");
      interactiveHitTargets.push({
        x: ap.x,
        y: ap.y,
        r: 12,
        info: `<strong>推荐起点 (${anchor.is_custom ? "地图自定义" : "最后签到锚点"})</strong><br/>坐标: ${anchor.lat.toFixed(4)}, ${anchor.lon.toFixed(4)}`,
      });
    }
  }

  function focusOnUser() {
    const anchor = recData?.anchor || trajectoryData?.anchor;
    if (!anchor) return;
    view.zoom = window.innerWidth < 768 ? 12.6 : 13.0;
    view.lat = anchor.lat;
    view.lon = anchor.lon;

    // Offset center slightly if desktop panels are open so anchor rests in open map corridor
    if (window.innerWidth >= 1024 && canvas) {
      const stage = document.getElementById("map-stage");
      const leftPad = stage?.classList.contains("controls-open") ? 304 : 40;
      const rightPad = stage?.classList.contains("drawer-open") ? 404 : 40;
      const shiftPx = (rightPad - leftPad) / 2;
      const centerWx = lonToWorldX(anchor.lon, view.zoom) + shiftPx;
      view.lon = worldXToLon(centerWx, view.zoom);
    }
    render();
  }

  function resetNYC() {
    view.lat = DEFAULT_CENTER.lat;
    view.lon = DEFAULT_CENTER.lon;
    view.zoom = window.innerWidth < 768 ? 11.1 : DEFAULT_ZOOM;
    render();
  }

  function zoomBy(delta) {
    view.zoom = Math.max(10.0, Math.min(16.5, view.zoom + delta));
    render();
  }

  function beginDrag(clientX, clientY) {
    isDragging = true;
    dragMoved = false;
    dragStart = { x: clientX, y: clientY, lat: view.lat, lon: view.lon };
    canvas.classList.add("grabbing");
  }

  function moveDrag(clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    const mx = clientX - rect.left;
    const my = clientY - rect.top;

    if (isDragging) {
      const dx = clientX - dragStart.x;
      const dy = clientY - dragStart.y;
      if (Math.hypot(dx, dy) > 4) dragMoved = true;
      const startWx = lonToWorldX(dragStart.lon, view.zoom);
      const startWy = latToWorldY(dragStart.lat, view.zoom);
      view.lon = worldXToLon(startWx - dx, view.zoom);
      view.lat = worldYToLat(startWy - dy, view.zoom);
      render();
      return;
    }

    if (mx >= 0 && my >= 0 && mx <= rect.width && my <= rect.height) {
      let hit = null;
      for (let i = interactiveHitTargets.length - 1; i >= 0; i--) {
        const t = interactiveHitTargets[i];
        if (Math.hypot(mx - t.x, my - t.y) <= t.r) {
          hit = t;
          break;
        }
      }
      if (hit && tooltipEl) {
        tooltipEl.innerHTML = hit.info;
        tooltipEl.style.display = "block";
        tooltipEl.style.left = `${Math.min(rect.width - 255, mx + 14)}px`;
        tooltipEl.style.top = `${Math.max(10, my - 10)}px`;
      } else if (tooltipEl) {
        tooltipEl.style.display = "none";
      }
    }
  }

  function endDrag(clientX, clientY) {
    if (!isDragging) return;
    isDragging = false;
    canvas.classList.remove("grabbing");
    if (!dragMoved && pickAnchorMode) {
      const rect = canvas.getBoundingClientRect();
      const mx = clientX - rect.left;
      const my = clientY - rect.top;
      if (mx >= 0 && my >= 0 && mx <= rect.width && my <= rect.height) {
        const geoPt = unproject(mx, my);
        setPickAnchorMode(false);
        if (onCustomAnchorCallback) onCustomAnchorCallback(geoPt.lat, geoPt.lon);
      }
    }
  }

  async function init(canvasId, tooltipId, onCustomAnchor) {
    canvas = document.getElementById(canvasId);
    ctx = canvas.getContext("2d");
    tooltipEl = document.getElementById(tooltipId);
    onCustomAnchorCallback = onCustomAnchor;

    try {
      const resp = await fetch("/static/data/nyc_boroughs.geojson");
      if (resp.ok) boroughsGeo = await resp.json();
    } catch (_) {
      boroughsGeo = null;
    }

    window.addEventListener("resize", resize);

    canvas.addEventListener("mousedown", (e) => beginDrag(e.clientX, e.clientY));
    window.addEventListener("mousemove", (e) => moveDrag(e.clientX, e.clientY));
    window.addEventListener("mouseup", (e) => endDrag(e.clientX, e.clientY));

    // Touch pan support for mobile/tablet
    canvas.addEventListener(
      "touchstart",
      (e) => {
        if (e.touches.length === 1) {
          beginDrag(e.touches[0].clientX, e.touches[0].clientY);
        }
      },
      { passive: true }
    );
    canvas.addEventListener(
      "touchmove",
      (e) => {
        if (e.touches.length === 1 && isDragging) {
          moveDrag(e.touches[0].clientX, e.touches[0].clientY);
        }
      },
      { passive: true }
    );
    canvas.addEventListener("touchend", (e) => {
      const t = e.changedTouches[0];
      if (t) endDrag(t.clientX, t.clientY);
    });

    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        zoomBy(e.deltaY < 0 ? 0.35 : -0.35);
      },
      { passive: false }
    );

    resize();
  }

  function setPickAnchorMode(enabled) {
    pickAnchorMode = !!enabled;
    if (canvas) canvas.classList.toggle("crosshair", pickAnchorMode);
  }

  function setLayer(name, enabled) {
    layers[name] = !!enabled;
    render();
  }

  function setBgPois(pois) {
    bgPois = pois || [];
    render();
  }

  function setData(traj, rec) {
    if (traj !== undefined) {
      trajectoryData = traj;
      trajStep = traj?.train_trajectory?.length || 0;
    }
    if (rec !== undefined) recData = rec;
    render();
  }

  function setTrajStep(step) {
    trajStep = step;
    render();
  }

  function setHighlightPoi(poiObjOrNull) {
    highlightPoi = poiObjOrNull;
    render();
  }

  return {
    init,
    resize,
    render,
    setLayer,
    setBgPois,
    setData,
    setTrajStep,
    setHighlightPoi,
    setPickAnchorMode,
    focusOnUser,
    resetNYC,
    zoomBy,
  };
})();
