/* San Francisco 3D Radio-Map & MGAP Beamforming Explorer (Static Vanilla JS) */
(() => {
  const state = {
    scene: null,
    exps: [],
    mapImg: null,
    expIdx: 0,
    speed: null,
    age: null,
    los: "All",
    route: null,
    percent: true,
    speedUnit: "kph", // "ms" | "kph" | "mph"
    showTrain: true,
    showBeam: true,
    chartScope: "single", // "single" | "avg"
    matches: [],
    idx: 0,
    // Map view in world coordinates (scene x, y in metres)
    view: { cx: 322, cy: -257, scale: 2.0 }, // pixels per metre
    dragging: false,
    dragStart: null,
    playing: false,
    playMultIdx: 1,
    playTimer: null,
  };

  const PLAY_SPEEDS = [
    { label: "0.5×", ms: 800 },
    { label: "1×", ms: 400 },
    { label: "2×", ms: 200 },
  ];

  // DOM refs
  const $ = (id) => document.getElementById(id);
  const elTabs = $("exp-tabs");
  const elTooltip = $("tab-tooltip");
  const mapStage = $("map-stage");
  const mapCanvas = $("map-canvas");
  const mapCtx = mapCanvas.getContext("2d");
  const chartCanvas = $("chart-canvas");
  const chartCtx = chartCanvas.getContext("2d");
  const elCoords = $("map-coords");
  const elLegend = $("map-legend");
  const elBadge = $("mgap-badge");

  function cssVar(name) {
    return getComputedStyle(document.body).getPropertyValue(name).trim();
  }

  const CHOSEN_MODELS = new Set([
    "Fourier (clean)",
    "Hybrid (road-snap)",
    "MGAP Turn Trigger",
    "MGAP Bus Trigger",
  ]);

  function barColor(name) {
    const u = name.toUpperCase();
    if (u.includes("MGAP") || u.includes("TRIGGER") || CHOSEN_MODELS.has(name)) return cssVar("--c-mgap");
    if (u.includes("GBM") && !u.includes("HYBRID")) return cssVar("--c-gbm");
    if (u.includes("STALE") || u.includes("BASELINE")) return cssVar("--c-stale");
    if (u.includes("PILOT") || u.includes("RP") || u.includes("INT") || u.includes("SVM")) return cssVar("--c-pilot");
    return cssVar("--c-map");
  }

  function methodColor(act, trg) {
    if (trg || (act && act.toUpperCase().includes("TRIGGERED"))) return cssVar("--c-mgap");
    if (act && act.toUpperCase().includes("GBM")) return cssVar("--c-gbm");
    return cssVar("--c-map");
  }

  function fmtSpeed(msVal) {
    if (state.speedUnit === "mph") {
      const v = msVal * 2.23693629;
      return `${Math.abs(v - Math.round(v)) < 0.15 ? Math.round(v) : v.toFixed(1)} mph`;
    }
    if (state.speedUnit === "kph") {
      const v = msVal * 3.6;
      return `${Math.abs(v - Math.round(v)) < 0.15 ? Math.round(v) : v.toFixed(1)} km/h`;
    }
    return `${Math.abs(msVal - Math.round(msVal)) < 0.05 ? Math.round(msVal) : msVal.toFixed(1)} m/s`;
  }

  function currentExp() {
    return state.exps[state.expIdx];
  }

  function currentFrame() {
    if (!state.matches.length) return null;
    return state.matches[Math.min(state.idx, state.matches.length - 1)];
  }

  // ---- Data Loading ----
  async function init() {
    const bust = `?v=${Date.now()}`;
    const [sceneRes, expRes] = await Promise.all([
      fetch("data/scene.json" + bust, { cache: "no-store" }),
      fetch("data/experiments.json" + bust, { cache: "no-store" }),
    ]);
    state.scene = await sceneRes.json();
    state.exps = await expRes.json();

    state.mapImg = new Image();
    state.mapImg.src = "data/sf_map.png";
    await new Promise((res) => { state.mapImg.onload = res; });

    buildTabs();
    wireEvents();
    selectExperiment(0);
    resizeAll();
  }

  // ---- Experiment Tabs with Hover Tooltip ----
  function buildTabs() {
    elTabs.innerHTML = "";
    state.exps.forEach((exp, i) => {
      const btn = document.createElement("button");
      btn.className = "exp-tab";
      btn.textContent = exp.tab;
      btn.addEventListener("click", () => selectExperiment(i));
      btn.addEventListener("mouseenter", (e) => {
        elTooltip.textContent = exp.summary;
        elTooltip.classList.remove("hidden");
        positionTooltip(e.currentTarget);
      });
      btn.addEventListener("mouseleave", () => {
        elTooltip.classList.add("hidden");
      });
      elTabs.appendChild(btn);
    });
  }

  function positionTooltip(targetEl) {
    const rect = targetEl.getBoundingClientRect();
    const tw = Math.min(380, window.innerWidth - 24);
    const left = Math.min(Math.max(12, rect.left), window.innerWidth - tw - 12);
    elTooltip.style.left = `${left}px`;
    elTooltip.style.top = `${rect.bottom + 8}px`;
  }

  function selectExperiment(idx) {
    stopPlay();
    state.expIdx = idx;
    state.route = null;
    state.los = "All";
    [...elTabs.children].forEach((b, i) => b.classList.toggle("active", i === idx));

    const exp = currentExp();
    const speeds = [...new Set(exp.frames.map((f) => f.sp))].sort((a, b) => a - b);
    const ages = [...new Set(exp.frames.map((f) => f.ag))].sort((a, b) => a - b);
    state.speed = speeds[0];
    const validAges = ages.filter((ag) => exp.frames.some((f) => Math.abs(f.sp - state.speed) < 1e-3 && Math.abs(f.ag - ag) < 1e-3));
    state.age = validAges.length ? validAges[validAges.length - 1] : ages[ages.length - 1];

    buildPills("pills-los", ["All", "LoS", "NLoS"], state.los, (v) => v, (v) => { state.los = v; applyFilters(true); });
    refreshScenarioPills();

    $("slider-label").textContent = exp.unit;
    applyFilters(true);
  }

  function refreshScenarioPills() {
    const exp = currentExp();
    const speeds = [...new Set(exp.frames.map((f) => f.sp))].sort((a, b) => a - b);
    const ages = [...new Set(exp.frames.map((f) => f.ag))].sort((a, b) => a - b);
    // Ensure current (speed, age) pair actually has frames; if not, snap age to closest valid for speed
    const validAgesForSpeed = ages.filter((ag) =>
      exp.frames.some((f) => Math.abs(f.sp - state.speed) < 1e-3 && Math.abs(f.ag - ag) < 1e-3)
    );
    if (validAgesForSpeed.length && !validAgesForSpeed.includes(state.age)) {
      state.age = validAgesForSpeed.reduce((best, cur) =>
        Math.abs(cur - state.age) < Math.abs(best - state.age) ? cur : best
      );
    }
    buildPills(
      "pills-speed", speeds, state.speed, (v) => fmtSpeed(v),
      (v) => { state.speed = v; refreshScenarioPills(); applyFilters(true); },
      (v) => speeds.length === 1 || !exp.frames.some((f) => Math.abs(f.sp - v) < 1e-3)
    );
    buildPills(
      "pills-age", ages, state.age, (v) => `${v} ms`,
      (v) => { state.age = v; refreshScenarioPills(); applyFilters(true); },
      (v) => ages.length === 1 || !validAgesForSpeed.includes(v)
    );
  }

  function buildPills(containerId, values, activeVal, fmt, onPick, isDisabledFn) {
    const el = $(containerId);
    el.innerHTML = "";
    values.forEach((val) => {
      const btn = document.createElement("button");
      const disabled = isDisabledFn ? isDisabledFn(val) : values.length === 1;
      btn.className = "pill" + (val === activeVal ? " active" : "");
      btn.textContent = fmt(val);
      btn.disabled = disabled;
      if (disabled && values.length > 1) btn.title = "No saved data for this speed/age combination";
      btn.addEventListener("click", () => {
        if (btn.disabled) return;
        [...el.children].forEach((c) => c.classList.remove("active"));
        btn.classList.add("active");
        onPick(val);
      });
      el.appendChild(btn);
    });
  }

  function applyFilters(resetView) {
    stopPlay();
    const exp = currentExp();
    const prevFrame = currentFrame();
    state.matches = exp.frames.filter((f) => {
      if (Math.abs(f.sp - state.speed) > 1e-3) return false;
      if (Math.abs(f.ag - state.age) > 1e-3) return false;
      if (state.route !== null && f.r !== state.route) return false;
      if (state.los === "LoS" && !f.los) return false;
      if (state.los === "NLoS" && f.los) return false;
      return true;
    });
    // Preserve current sample if it is still within the new filter limits
    const keepIdx = prevFrame ? state.matches.indexOf(prevFrame) : -1;
    state.idx = keepIdx >= 0 ? keepIdx : 0;
    const slider = $("frame-slider");
    slider.min = 0;
    slider.max = Math.max(0, state.matches.length - 1);
    slider.value = state.idx;
    if (resetView) fitWholeScene();
    renderAll();
  }

  // ---- View Fitting ----
  function fitWholeScene() {
    const rect = mapStage.getBoundingClientRect();
    const [bx, by] = state.scene.bs;
    const span = 440; // +/- 220 m
    state.view.cx = bx;
    state.view.cy = by;
    state.view.scale = Math.min(rect.width, rect.height) / span;
  }

  function fitCurrentFrame() {
    const f = currentFrame();
    if (!f) { fitWholeScene(); return; }
    const rect = mapStage.getBoundingClientRect();
    const [bx, by] = state.scene.bs;
    const pts = [f.s, f.t];
    if (f.bus) pts.push(f.bus);
    // Include BS if beam cone is enabled and frame has beam, otherwise focus nicely on BS + UE or local area
    if (state.showBeam && f.beam) pts.push([bx, by]);
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const [x, y] of pts) {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    const spanX = Math.max(48, (maxX - minX) * 1.45);
    const spanY = Math.max(48, (maxY - minY) * 1.45);
    state.view.cx = cx;
    state.view.cy = cy;
    state.view.scale = Math.min(rect.width / spanX, rect.height / spanY);
  }

  // ---- Coordinate Transforms ----
  function worldToScreen(wx, wy, w, h) {
    const sx = w / 2 + (wx - state.view.cx) * state.view.scale;
    const sy = h / 2 - (wy - state.view.cy) * state.view.scale;
    return [sx, sy];
  }

  function screenToWorld(sx, sy, w, h) {
    const wx = state.view.cx + (sx - w / 2) / state.view.scale;
    const wy = state.view.cy - (sy - h / 2) / state.view.scale;
    return [wx, wy];
  }

  function buildingHeightAt(wx, wy) {
    const [x0, x1, y0, y1] = state.scene.extent;
    if (wx < x0 || wx >= x1 || wy < y0 || wy >= y1) return -1;
    const step = state.scene.h_grid_step;
    const [gh, gw] = state.scene.h_grid_shape;
    const ix = Math.floor((wx - x0) / step);
    const iy = Math.floor((wy - y0) / step);
    if (ix < 0 || ix >= gw || iy < 0 || iy >= gh) return -1;
    return state.scene.h_grid[iy * gw + ix];
  }

  // ---- Rendering: SF Map ----
  function renderMap() {
    const dpr = window.devicePixelRatio || 1;
    const w = mapStage.clientWidth;
    const h = mapStage.clientHeight;
    if (!w || !h) return;
    if (mapCanvas.width !== Math.round(w * dpr) || mapCanvas.height !== Math.round(h * dpr)) {
      mapCanvas.width = Math.round(w * dpr);
      mapCanvas.height = Math.round(h * dpr);
    }
    mapCtx.save();
    mapCtx.scale(dpr, dpr);
    mapCtx.fillStyle = cssVar("--map-bg");
    mapCtx.fillRect(0, 0, w, h);

    // 1. Building raster image
    const [ex0, ex1, ey0, ey1] = state.scene.extent;
    const [imgLeft, imgTop] = worldToScreen(ex0, ey1, w, h);
    const [imgRight, imgBot] = worldToScreen(ex1, ey0, w, h);
    mapCtx.imageSmoothingEnabled = false;
    mapCtx.globalAlpha = document.body.classList.contains("dark") ? 0.52 : 0.92;
    mapCtx.drawImage(state.mapImg, imgLeft, imgTop, imgRight - imgLeft, imgBot - imgTop);
    mapCtx.globalAlpha = 1.0;

    // 2. 200 m radius ring
    const [bsx, bsy] = worldToScreen(state.scene.bs[0], state.scene.bs[1], w, h);
    mapCtx.beginPath();
    mapCtx.arc(bsx, bsy, state.scene.radius_m * state.view.scale, 0, Math.PI * 2);
    mapCtx.strokeStyle = "rgba(100,116,139,0.45)";
    mapCtx.lineWidth = 1;
    mapCtx.setLineDash([5, 5]);
    mapCtx.stroke();
    mapCtx.setLineDash([]);

    // 3. Training points
    const legendItems = [];
    if (state.showTrain) {
      mapCtx.fillStyle = "rgba(59, 130, 246, 0.38)";
      for (const [tx, ty] of state.scene.train_los) {
        const [sx, sy] = worldToScreen(tx, ty, w, h);
        if (sx >= -4 && sx <= w + 4 && sy >= -4 && sy <= h + 4) mapCtx.fillRect(sx - 1.5, sy - 1.5, 3, 3);
      }
      mapCtx.fillStyle = "rgba(249, 115, 22, 0.36)";
      for (const [tx, ty] of state.scene.train_nlos) {
        const [sx, sy] = worldToScreen(tx, ty, w, h);
        if (sx >= -4 && sx <= w + 4 && sy >= -4 && sy <= h + 4) mapCtx.fillRect(sx - 1.5, sy - 1.5, 3, 3);
      }
      legendItems.push(["dot", "rgba(59,130,246,0.75)", "Training LoS"]);
      legendItems.push(["dot", "rgba(249,115,22,0.75)", "Training NLoS"]);
    }

    const f = currentFrame();
    if (!f) {
      elLegend.innerHTML = "";
      mapCtx.restore();
      return;
    }

    // 4. Google-Maps-style route: faded grey past, bright blue active/future path
    if (f.r !== null && state.scene.routes[String(f.r)]) {
      const rpts = state.scene.routes[String(f.r)];
      const nearestIdx = (pt) => {
        let best = 0, bestD = Infinity;
        for (let i = 0; i < rpts.length; i++) {
          const d = (rpts[i][0] - pt[0]) ** 2 + (rpts[i][1] - pt[1]) ** 2;
          if (d < bestD) { bestD = d; best = i; }
        }
        return best;
      };
      const iStart = nearestIdx(f.s);
      const iEnd = nearestIdx(f.t);
      const cut = Math.min(iStart, iEnd);
      const futEnd = Math.min(rpts.length - 1, Math.max(iStart, iEnd) + 18);

      // Past segment (faded grey)
      if (cut > 0) {
        mapCtx.beginPath();
        for (let i = 0; i <= cut; i++) {
          const [sx, sy] = worldToScreen(rpts[i][0], rpts[i][1], w, h);
          if (i === 0) mapCtx.moveTo(sx, sy);
          else mapCtx.lineTo(sx, sy);
        }
        mapCtx.strokeStyle = document.body.classList.contains("dark") ? "rgba(148,163,184,0.28)" : "rgba(148,163,184,0.50)";
        mapCtx.lineWidth = 1.6;
        mapCtx.stroke();
      }
      // Active + short upcoming path (Google Maps blue)
      mapCtx.beginPath();
      for (let i = cut; i <= futEnd; i++) {
        const [sx, sy] = worldToScreen(rpts[i][0], rpts[i][1], w, h);
        if (i === cut) mapCtx.moveTo(sx, sy);
        else mapCtx.lineTo(sx, sy);
      }
      mapCtx.strokeStyle = "#3b82f6";
      mapCtx.lineWidth = 3.0;
      mapCtx.stroke();
      legendItems.push(["line", "#3b82f6", `Route ${f.r}`]);
    }

    // 5. Real 32-antenna beam cone (ONLY when actual trained beam weights are saved in f.beam — never fake a LoS cone!)
    //    + Option 2: real Sionna 3D reflection paths when available (Bus Blocker)
    const [tx, ty] = f.t;
    const [ux, uy] = worldToScreen(tx, ty, w, h);
    const mCol = methodColor(f.act, f.trg);
    if (state.showBeam && f.beam) {
      const dx = tx - state.scene.bs[0];
      const dy = ty - state.scene.bs[1];
      const dist = Math.hypot(dx, dy);
      const coneLen = Math.max(45, dist * 1.25);
      const centerRad = (f.beam[0] * Math.PI) / 180;
      const hwRad = (f.beam[1] * Math.PI) / 180;

      // Exact analytical 2D ray-OBB intersection for the 12x2.4 m bus when blocked (!f.los)
      const rayBusDist = (a) => {
        if (!f.bus || f.los) return Infinity;
        const yaw = state.scene.bus_yaw_rad;
        const cu = Math.cos(yaw), su = Math.sin(yaw);
        const ox = state.scene.bs[0] - f.bus[0], oy = state.scene.bs[1] - f.bus[1];
        const lox = ox * cu + oy * su, loy = -ox * su + oy * cu;
        const dax = Math.cos(a), day = Math.sin(a);
        const ldx = dax * cu + day * su, ldy = -dax * su + day * cu;
        const hl = state.scene.bus_len_m / 2, hw = state.scene.bus_wid_m / 2;
        let tmin = -Infinity, tmax = Infinity;
        for (const [lo, ld, half] of [[lox, ldx, hl], [loy, ldy, hw]]) {
          if (Math.abs(ld) < 1e-9) {
            if (Math.abs(lo) > half) return Infinity;
          } else {
            let t1 = (-half - lo) / ld, t2 = (half - lo) / ld;
            if (t1 > t2) [t1, t2] = [t2, t1];
            tmin = Math.max(tmin, t1);
            tmax = Math.min(tmax, t2);
          }
        }
        return tmax >= Math.max(0, tmin) ? Math.max(0, tmin) : Infinity;
      };

      // Signal-strength scaling: bright for strong links (~10+ bps/Hz), fainter for weak NLoS (~0.5 bps/Hz)
      const strength = Math.min(1.0, Math.max(0.22, f.ref / 10.0));
      const a0 = Math.round(0x28 + strength * 0x42).toString(16).padStart(2, "0");
      const a1 = Math.round(0x14 + strength * 0x24).toString(16).padStart(2, "0");

      const nRays = 19;
      const tipWorld = [];
      for (let i = 0; i < nRays; i++) {
        const a = centerRad - hwRad + (2 * hwRad * i) / (nRays - 1);
        const hitD = Math.min(coneLen, rayBusDist(a));
        tipWorld.push([state.scene.bs[0] + hitD * Math.cos(a), state.scene.bs[1] + hitD * Math.sin(a)]);
      }

      const [ecx, ecy] = worldToScreen(state.scene.bs[0] + coneLen * Math.cos(centerRad), state.scene.bs[1] + coneLen * Math.sin(centerRad), w, h);
      const grad = mapCtx.createLinearGradient(bsx, bsy, ecx, ecy);
      grad.addColorStop(0, mCol + a0);
      grad.addColorStop(0.7, mCol + a1);
      grad.addColorStop(1, mCol + "05");

      mapCtx.beginPath();
      mapCtx.moveTo(bsx, bsy);
      for (const [ex, ey] of tipWorld) {
        const [sx, sy] = worldToScreen(ex, ey, w, h);
        mapCtx.lineTo(sx, sy);
      }
      mapCtx.closePath();
      mapCtx.fillStyle = grad;
      mapCtx.fill();

      // Dashed margin-of-error edges
      const [e1x, e1y] = worldToScreen(tipWorld[0][0], tipWorld[0][1], w, h);
      const [e2x, e2y] = worldToScreen(tipWorld[nRays - 1][0], tipWorld[nRays - 1][1], w, h);
      mapCtx.beginPath();
      mapCtx.moveTo(bsx, bsy); mapCtx.lineTo(e1x, e1y);
      mapCtx.moveTo(bsx, bsy); mapCtx.lineTo(e2x, e2y);
      mapCtx.strokeStyle = mCol;
      mapCtx.globalAlpha = 0.25 + 0.55 * strength;
      mapCtx.lineWidth = 1.2;
      mapCtx.setLineDash([4, 4]);
      mapCtx.stroke();
      mapCtx.setLineDash([]);
      mapCtx.globalAlpha = 1.0;

      // Option 2: Real Sionna 3D ray paths (top-3 strongest paths, opacity by real dB power)
      if (f.paths && f.paths.length) {
        let drewRefl = false;
        for (const p of f.paths) {
          if (!p.pts || p.pts.length < 2) continue;
          const alpha = Math.max(0.18, Math.min(0.92, 1.0 + p.db / 22.0));
          mapCtx.beginPath();
          p.pts.forEach(([px, py], pi) => {
            const [sx, sy] = worldToScreen(px, py, w, h);
            if (pi === 0) mapCtx.moveTo(sx, sy);
            else mapCtx.lineTo(sx, sy);
          });
          mapCtx.strokeStyle = p.los ? "#16a34a" : "#e11d48";
          mapCtx.globalAlpha = alpha;
          mapCtx.lineWidth = p.los ? 2.0 : 2.2;
          mapCtx.stroke();
          mapCtx.globalAlpha = 1.0;
          if (!p.los) drewRefl = true;
        }
        if (drewRefl) legendItems.push(["line", "#e11d48", "Sionna 3D reflections"]);
      }

      legendItems.push(["cone", mCol, "Beam cone (±3 dB margin)"]);
    }

    // 6. BS -> UE LoS/NLoS dotted line
    mapCtx.beginPath();
    mapCtx.moveTo(bsx, bsy);
    mapCtx.lineTo(ux, uy);
    mapCtx.strokeStyle = f.los ? "rgba(22,163,74,0.45)" : "rgba(220,38,38,0.45)";
    mapCtx.lineWidth = 1.2;
    mapCtx.setLineDash([3, 3]);
    mapCtx.stroke();
    mapCtx.setLineDash([]);

    // 7. Moving 3D Metal Bus rectangle (if present)
    if (f.bus) {
      const [bx0, by0] = f.bus;
      const yaw = state.scene.bus_yaw_rad;
      const hl = state.scene.bus_len_m / 2;
      const hw = state.scene.bus_wid_m / 2;
      const cu = Math.cos(yaw), su = Math.sin(yaw);
      const corners = [
        [-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw],
      ].map(([lx, ly]) => worldToScreen(bx0 + lx * cu - ly * su, by0 + lx * su + ly * cu, w, h));
      mapCtx.beginPath();
      corners.forEach(([cx, cy], idx) => (idx === 0 ? mapCtx.moveTo(cx, cy) : mapCtx.lineTo(cx, cy)));
      mapCtx.closePath();
      mapCtx.fillStyle = "#f97316";
      mapCtx.fill();
      mapCtx.strokeStyle = "#0f172a";
      mapCtx.lineWidth = 1.5;
      mapCtx.stroke();
      legendItems.push(["bus", "#f97316", "3D Metal Bus (12 m)"]);
    }

    // 8. OSM branch candidates (if present)
    if (f.br && f.br.length) {
      mapCtx.fillStyle = "#f97316";
      mapCtx.strokeStyle = "#0f172a";
      mapCtx.lineWidth = 1;
      for (const [px, py] of f.br) {
        const [sx, sy] = worldToScreen(px, py, w, h);
        mapCtx.beginPath();
        mapCtx.moveTo(sx, sy - 5);
        mapCtx.lineTo(sx + 5, sy);
        mapCtx.lineTo(sx, sy + 5);
        mapCtx.lineTo(sx - 5, sy);
        mapCtx.closePath();
        mapCtx.fill();
        mapCtx.stroke();
      }
      legendItems.push(["diamond", "#f97316", "OSM turn branches"]);
    }

    // 9. Stale / report position (hollow red square)
    const [rx, ry] = worldToScreen(f.s[0], f.s[1], w, h);
    if (Math.hypot(f.t[0] - f.s[0], f.t[1] - f.s[1]) > 0.05) {
      mapCtx.strokeStyle = "#dc2626";
      mapCtx.lineWidth = 2;
      mapCtx.strokeRect(rx - 5, ry - 5, 10, 10);
      legendItems.push(["box-hollow", "#dc2626", "Stale / report pos"]);
    }

    // 10. Predicted / extra positions (hollow circles)
    if (f.pos) {
      const pCols = ["#16a34a", "#7c3aed", "#0891b2"];
      Object.entries(f.pos).forEach(([name, [px, py]], idx) => {
        const [sx, sy] = worldToScreen(px, py, w, h);
        const col = pCols[idx % pCols.length];
        mapCtx.beginPath();
        mapCtx.arc(sx, sy, 6.5, 0, Math.PI * 2);
        mapCtx.strokeStyle = col;
        mapCtx.lineWidth = 2;
        mapCtx.stroke();
        legendItems.push(["ring", col, name]);
      });
    }

    // 11. True UE position (gold dot with dark border)
    mapCtx.beginPath();
    mapCtx.arc(ux, uy, 6, 0, Math.PI * 2);
    mapCtx.fillStyle = "#facc15";
    mapCtx.fill();
    mapCtx.strokeStyle = "#0f172a";
    mapCtx.lineWidth = 1.6;
    mapCtx.stroke();
    legendItems.push(["dot", "#facc15", "True UE position"]);

    // 12. Base Station triangle (inverted cleanly in dark mode, triangle icon in legend)
    const bsCol = document.body.classList.contains("dark") ? "#f8fafc" : "#0f172a";
    mapCtx.beginPath();
    mapCtx.moveTo(bsx, bsy - 8);
    mapCtx.lineTo(bsx + 7, bsy + 6);
    mapCtx.lineTo(bsx - 7, bsy + 6);
    mapCtx.closePath();
    mapCtx.fillStyle = bsCol;
    mapCtx.fill();

    const iconHtml = (shape, c) => {
      if (shape === "tri") return `<i class="leg-tri" style="color:${c}"></i>`;
      if (shape === "dot") return `<i class="leg-dot" style="background:${c}"></i>`;
      if (shape === "ring") return `<i class="leg-ring" style="color:${c}"></i>`;
      if (shape === "box-hollow") return `<i class="leg-box-hollow" style="color:${c}"></i>`;
      if (shape === "bus") return `<i class="leg-bus" style="background:${c}"></i>`;
      if (shape === "diamond") return `<i class="leg-diamond" style="background:${c}"></i>`;
      if (shape === "cone") return `<i class="leg-swatch" style="background:${c}"></i>`;
      return `<i class="leg-line" style="background:${c}"></i>`;
    };
    legendItems.unshift(["tri", bsCol, "Base Station"]);
    elLegend.innerHTML = legendItems
      .map(([shape, c, lbl]) => `<div class="leg-item"><span class="leg-icon">${iconHtml(shape, c)}</span><span>${lbl}</span></div>`)
      .join("");

    mapCtx.restore();
  }

  // ---- Rendering: Bar Chart (No Oracle column, no 100% dashed line in % mode) ----
  function renderChart() {
    const dpr = window.devicePixelRatio || 1;
    const parent = chartCanvas.parentElement;
    const w = parent.clientWidth - 24;
    const h = parent.clientHeight - 18;
    if (w <= 0 || h <= 0) return;
    if (chartCanvas.width !== Math.round(w * dpr) || chartCanvas.height !== Math.round(h * dpr)) {
      chartCanvas.width = Math.round(w * dpr);
      chartCanvas.height = Math.round(h * dpr);
    }
    chartCtx.save();
    chartCtx.scale(dpr, dpr);
    chartCtx.clearRect(0, 0, w, h);

    const f = currentFrame();
    if (!f) {
      chartCtx.fillStyle = cssVar("--muted");
      chartCtx.font = "13px -apple-system, sans-serif";
      chartCtx.textAlign = "center";
      chartCtx.fillText("No matching samples for current filters.", w / 2, h / 2);
      chartCtx.restore();
      return;
    }

    let entries, ref;
    if (state.chartScope === "avg" && state.matches.length > 0) {
      const keys = Object.keys(state.matches[0].rates);
      const n = state.matches.length;
      const sumRef = state.matches.reduce((s, m) => s + m.ref, 0);
      ref = sumRef / n;
      entries = keys.map((k) => [k, state.matches.reduce((s, m) => s + (m.rates[k] || 0), 0) / n]);
    } else {
      entries = Object.entries(f.rates);
      ref = f.ref;
    }
    const usePct = state.percent && ref > 0;
    const vals = entries.map(([, v]) => (usePct ? Math.min(100, (100 * v) / ref) : v));
    const maxVal = usePct ? 100 : Math.max(ref * 1.15, ...vals, 1) * 1.08;

    const padL = 48, padR = 14, padT = 22, padB = 60;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const textCol = cssVar("--text");
    const mutedCol = cssVar("--muted");
    const gridCol = cssVar("--border");

    // Y gridlines
    const nTicks = 5;
    chartCtx.font = "11px -apple-system, sans-serif";
    chartCtx.textAlign = "right";
    chartCtx.textBaseline = "middle";
    for (let i = 0; i <= nTicks; i++) {
      const v = (maxVal * i) / nTicks;
      const y = padT + plotH - (v / maxVal) * plotH;
      chartCtx.strokeStyle = gridCol;
      chartCtx.lineWidth = 1;
      chartCtx.beginPath();
      chartCtx.moveTo(padL, y);
      chartCtx.lineTo(w - padR, y);
      chartCtx.stroke();
      chartCtx.fillStyle = mutedCol;
      chartCtx.fillText(usePct ? `${Math.round(v)}%` : v.toFixed(1), padL - 7, y);
    }

    // Oracle reference line ONLY when showing raw bps/Hz (removed in 100% mode!)
    if (!usePct && ref > 0) {
      const yRef = padT + plotH - (ref / maxVal) * plotH;
      chartCtx.save();
      chartCtx.strokeStyle = "#16a34a";
      chartCtx.lineWidth = 1.5;
      chartCtx.setLineDash([5, 4]);
      chartCtx.beginPath();
      chartCtx.moveTo(padL, yRef);
      chartCtx.lineTo(w - padR, yRef);
      chartCtx.stroke();
      chartCtx.fillStyle = "#16a34a";
      chartCtx.textAlign = "right";
      chartCtx.textBaseline = "bottom";
      chartCtx.fillText(`Oracle: ${ref.toFixed(2)} bps/Hz`, w - padR - 2, yRef - 3);
      chartCtx.restore();
    }

    // Bars
    const slotW = plotW / Math.max(1, entries.length);
    const barW = Math.min(64, slotW * 0.58);

    entries.forEach(([name], i) => {
      const v = vals[i];
      const isChosen = CHOSEN_MODELS.has(name);
      const cx = padL + slotW * (i + 0.5);
      const bh = Math.max(0, (v / maxVal) * plotH);
      const bx = cx - barW / 2;
      const by = padT + plotH - bh;

      // Rounded top bar
      chartCtx.fillStyle = barColor(name);
      const r = Math.min(5, bh, barW / 2);
      chartCtx.beginPath();
      chartCtx.moveTo(bx, by + bh);
      chartCtx.lineTo(bx, by + r);
      chartCtx.quadraticCurveTo(bx, by, bx + r, by);
      chartCtx.lineTo(bx + barW - r, by);
      chartCtx.quadraticCurveTo(bx + barW, by, bx + barW, by + r);
      chartCtx.lineTo(bx + barW, by + bh);
      chartCtx.closePath();
      chartCtx.fill();
      if (isChosen) {
        chartCtx.strokeStyle = textCol;
        chartCtx.lineWidth = 1.8;
        chartCtx.stroke();
      }

      // Value label above bar
      chartCtx.fillStyle = textCol;
      chartCtx.font = `${isChosen ? "700 12px" : "600 11.5px"} -apple-system, sans-serif`;
      chartCtx.textAlign = "center";
      chartCtx.textBaseline = "bottom";
      chartCtx.fillText(usePct ? `${v.toFixed(1)}%` : v.toFixed(2), cx, by - 4);

      // Clean wrapped x-axis label perfectly centred under bar (bold + ★ for chosen model)
      chartCtx.fillStyle = isChosen ? textCol : mutedCol;
      const smallLbl = entries.length >= 5;
      chartCtx.font = `${isChosen ? "700 " : ""}${smallLbl ? 10 : 11}px -apple-system, sans-serif`;
      chartCtx.textBaseline = "top";
      const displayName = isChosen ? `${name} ★` : name;
      const lines = wrapLabel(displayName, Math.max(9, Math.floor(slotW / (smallLbl ? 5.8 : 6.4))));
      lines.slice(0, 3).forEach((line, li) => {
        chartCtx.fillText(line, cx, padT + plotH + 7 + li * (smallLbl ? 12 : 14));
      });
    });

    chartCtx.restore();
  }

  function wrapLabel(text, maxChars) {
    const words = text.split(/\s+/);
    const lines = [];
    let cur = "";
    for (const w of words) {
      if ((cur + " " + w).trim().length <= maxChars || !cur) {
        cur = (cur + " " + w).trim();
      } else {
        lines.push(cur);
        cur = w;
      }
    }
    if (cur) lines.push(cur);
    return lines;
  }

  // ---- Header & Badge Updates ----
  function renderMeta() {
    const exp = currentExp();
    const f = currentFrame();
    $("chart-title").textContent = exp.title;
    if (!f) {
      $("map-title").textContent = "No matching samples";
      $("map-sub").textContent = "Try switching Visibility to All";
      $("chart-sub").textContent = "";
      elBadge.classList.add("hidden");
      $("input-idx").value = 0;
      $("input-idx").max = 0;
      $("slider-total").textContent = "/ 0";
      return;
    }

    const disp = Math.hypot(f.t[0] - f.s[0], f.t[1] - f.s[1]);
    $("map-title").textContent = `${f.r === null ? "Static User" : `Route ${f.r}`} · ${exp.unit} ${f.a} · ${f.los ? "LoS" : "NLoS"}`;
    $("map-sub").textContent = `${fmtSpeed(f.sp)} · Report age ${f.ag} ms · Displacement ${disp.toFixed(2)} m`;
    if (state.chartScope === "avg") {
      const meanRef = state.matches.reduce((s, m) => s + m.ref, 0) / Math.max(1, state.matches.length);
      $("chart-sub").textContent = `Averaged over ${state.matches.length} matching ${exp.unit.toLowerCase()}s · Mean Oracle: ${meanRef.toFixed(3)} bps/Hz`;
    } else {
      $("chart-sub").textContent = `Oracle reference: ${f.ref.toFixed(3)} bps/Hz${f.ref < 0.5 ? " (weak channel)" : ""}`;
    }
    $("btn-scope-avg").textContent = `Dataset Avg (n=${state.matches.length})`;
    const inp = $("input-idx");
    inp.max = state.matches.length;
    if (document.activeElement !== inp) inp.value = state.idx + 1;
    $("slider-total").textContent = `/ ${state.matches.length}`;

    if (f.act) {
      const col = methodColor(f.act, f.trg);
      elBadge.textContent = `MGAP: ${f.act}` + (f.ov !== undefined ? ` · Overlap ${f.ov.toFixed(2)}` : "");
      elBadge.style.color = col;
      elBadge.style.borderColor = col;
      elBadge.classList.remove("hidden");
    } else {
      elBadge.classList.add("hidden");
    }
  }

  function renderAll() {
    renderMeta();
    renderMap();
    renderChart();
  }

  // ---- Playback ----
  function stopPlay() {
    if (state.playing) {
      state.playing = false;
      clearInterval(state.playTimer);
      state.playTimer = null;
      $("btn-play").textContent = "▶ Play";
    }
  }

  function stepIndex(delta) {
    if (!state.matches.length) return;
    state.idx = (state.idx + delta + state.matches.length) % state.matches.length;
    $("frame-slider").value = state.idx;
    renderAll();
  }

  function togglePlay() {
    if (state.matches.length <= 1) return;
    if (state.playing) {
      stopPlay();
      return;
    }
    state.playing = true;
    $("btn-play").textContent = "⏸ Pause";
    const ms = PLAY_SPEEDS[state.playMultIdx].ms;
    state.playTimer = setInterval(() => {
      stepIndex(1);
    }, ms);
  }

  // ---- Events ----
  function wireEvents() {
    window.addEventListener("resize", resizeAll);

    $("theme-btn").addEventListener("click", () => {
      const dark = document.body.classList.toggle("dark");
      $("theme-btn").textContent = dark ? "Light mode" : "Dark mode";
      renderAll();
    });

    $("frame-slider").addEventListener("input", (e) => {
      state.idx = parseInt(e.target.value, 10) || 0;
      renderAll();
    });

    const jumpToInput = () => {
      if (!state.matches.length) return;
      const raw = parseInt($("input-idx").value, 10);
      if (Number.isNaN(raw)) return;
      state.idx = Math.min(state.matches.length - 1, Math.max(0, raw - 1));
      $("frame-slider").value = state.idx;
      renderAll();
    };
    $("input-idx").addEventListener("change", jumpToInput);
    $("input-idx").addEventListener("keydown", (e) => { if (e.key === "Enter") { jumpToInput(); e.target.blur(); } });

    $("btn-prev").addEventListener("click", () => { stopPlay(); stepIndex(-1); });
    $("btn-next").addEventListener("click", () => { stopPlay(); stepIndex(1); });
    $("btn-play").addEventListener("click", togglePlay);
    $("btn-speed-mult").addEventListener("click", () => {
      state.playMultIdx = (state.playMultIdx + 1) % PLAY_SPEEDS.length;
      $("btn-speed-mult").textContent = PLAY_SPEEDS[state.playMultIdx].label;
      if (state.playing) {
        stopPlay();
        togglePlay();
      }
    });

    window.addEventListener("keydown", (e) => {
      if (document.activeElement && document.activeElement.tagName === "INPUT") return;
      if (e.key === "ArrowLeft") { stopPlay(); stepIndex(-1); }
      else if (e.key === "ArrowRight") { stopPlay(); stepIndex(1); }
      else if (e.key === " ") { e.preventDefault(); togglePlay(); }
    });

    $("btn-reset-view").addEventListener("click", () => {
      fitWholeScene();
      renderMap();
    });
    $("btn-scope-single").addEventListener("click", () => {
      state.chartScope = "single";
      $("btn-scope-single").classList.add("active");
      $("btn-scope-avg").classList.remove("active");
      renderMeta();
      renderChart();
    });
    $("btn-scope-avg").addEventListener("click", () => {
      state.chartScope = "avg";
      $("btn-scope-avg").classList.add("active");
      $("btn-scope-single").classList.remove("active");
      renderMeta();
      renderChart();
    });
    $("btn-random").addEventListener("click", () => {
      if (!state.matches.length) return;
      state.idx = Math.floor(Math.random() * state.matches.length);
      $("frame-slider").value = state.idx;
      renderAll();
    });

    const setSpeedUnit = (u) => {
      state.speedUnit = u;
      $("btn-sp-ms").classList.toggle("active", u === "ms");
      $("btn-sp-kph").classList.toggle("active", u === "kph");
      $("btn-sp-mph").classList.toggle("active", u === "mph");
      refreshScenarioPills();
      renderMeta();
    };
    $("btn-sp-ms").addEventListener("click", () => setSpeedUnit("ms"));
    $("btn-sp-kph").addEventListener("click", () => setSpeedUnit("kph"));
    $("btn-sp-mph").addEventListener("click", () => setSpeedUnit("mph"));
    $("btn-sp-ms").classList.remove("active");
    $("btn-sp-kph").classList.add("active");

    $("btn-unit-pct").addEventListener("click", () => {
      state.percent = true;
      $("btn-unit-pct").classList.add("active");
      $("btn-unit-bps").classList.remove("active");
      renderChart();
    });
    $("btn-unit-bps").addEventListener("click", () => {
      state.percent = false;
      $("btn-unit-bps").classList.add("active");
      $("btn-unit-pct").classList.remove("active");
      renderChart();
    });
    $("chk-train").addEventListener("change", (e) => { state.showTrain = e.target.checked; renderMap(); });
    $("chk-beam").addEventListener("change", (e) => { state.showBeam = e.target.checked; renderMap(); });

    // Resizable split divider between Map and Right Panel
    const splitHandle = $("split-handle");
    const workspace = document.querySelector(".workspace");
    let resizingSplit = false;
    splitHandle.addEventListener("mousedown", (e) => {
      e.preventDefault();
      resizingSplit = true;
      splitHandle.classList.add("active");
      document.body.style.cursor = "col-resize";
    });
    window.addEventListener("mousemove", (e) => {
      if (!resizingSplit) return;
      const rect = workspace.getBoundingClientRect();
      const frac = Math.min(0.72, Math.max(0.30, (e.clientX - rect.left) / rect.width));
      workspace.style.gridTemplateColumns = `${frac.toFixed(4)}fr 6px ${(1 - frac).toFixed(4)}fr`;
      renderMap();
      renderChart();
    });
    window.addEventListener("mouseup", () => {
      if (!resizingSplit) return;
      resizingSplit = false;
      splitHandle.classList.remove("active");
      document.body.style.cursor = "";
      renderMap();
      renderChart();
    });

    // Map click-and-drag pan + scroll-wheel zoom + clean hover coordinates
    mapStage.addEventListener("mousedown", (e) => {
      if (e.button !== 0 || e.target !== mapCanvas) return;
      state.dragging = true;
      state.dragStart = { x: e.clientX, y: e.clientY, cx: state.view.cx, cy: state.view.cy };
      mapStage.classList.add("dragging");
    });

    window.addEventListener("mousemove", (e) => {
      if (state.dragging && state.dragStart) {
        const dx = (e.clientX - state.dragStart.x) / state.view.scale;
        const dy = (e.clientY - state.dragStart.y) / state.view.scale;
        state.view.cx = state.dragStart.cx - dx;
        state.view.cy = state.dragStart.cy + dy;
        renderMap();
        return;
      }
      if (e.target === mapCanvas && state.scene) {
        const rect = mapCanvas.getBoundingClientRect();
        const [wx, wy] = screenToWorld(e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height);
        const bh = buildingHeightAt(wx, wy);
        const kind = bh < 0 ? "Outside map" : bh > 0 ? `Building (${bh} m)` : "Open road";
        elCoords.textContent = `x = ${wx.toFixed(1)} m, y = ${wy.toFixed(1)} m · ${kind}`;
      }
    });

    window.addEventListener("mouseup", () => {
      state.dragging = false;
      mapStage.classList.remove("dragging");
    });

    mapStage.addEventListener("wheel", (e) => {
      e.preventDefault();
      const rect = mapCanvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const [wxBefore, wyBefore] = screenToWorld(mx, my, rect.width, rect.height);
      const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
      state.view.scale = Math.min(Math.max(state.view.scale * factor, 0.45), 25.0);
      const [wxAfter, wyAfter] = screenToWorld(mx, my, rect.width, rect.height);
      state.view.cx += wxBefore - wxAfter;
      state.view.cy += wyBefore - wyAfter;
      renderMap();
    }, { passive: false });
  }

  function resizeAll() {
    if (!state.scene) return;
    fitWholeScene();
    renderAll();
  }

  init().catch((err) => {
    console.error(err);
    $("map-title").textContent = "Failed to load web/data/*.json (serve via python -m http.server)";
  });
})();
