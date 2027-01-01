/* San Francisco 3D Radio-Map & MGAP Beamforming Explorer (Static Vanilla JS) */
(() => {
  const state = {
    scenes: null,
    scene: null,
    exps: [],
    mapImgs: {},
    mapImg: null,
    expIdx: 0,
    city: "sf", // "sf" | "munich"
    band: "3.5", // "3.5" | "28"
    oodMode: false, // false = Mapped Roads | true = Unseen Streets (Tab 1 SF 3.5 GHz)
    upaArray: "1x32", // "1x32" | "4x8" | "8x8" | "8x16" (Tab 1 SF 28 GHz)
    upaGps: "clean", // "clean" | "gps2m" (Tab 1 SF 28 GHz UPAs)
    drive: null, // 0 | 1 | 2 on Tab 7
    speed: null,
    age: null,
    los: "All",
    route: null,
    percent: true,
    speedUnit: "kph", // "ms" | "kph" | "mph"
    showTrain: true,
    showBeam: true,
    showRays: true,
    rayCount: 3,
    chartScope: "single", // "single" | "avg"
    matches: [],
    idx: 0,
    // Map view in world coordinates (scene x, y in metres)
    view: { cx: 322, cy: -257, scale: 2.0 }, // pixels per metre
    dragging: false,
    dragMoved: false,
    dragStart: null,
    playing: false,
    playMultIdx: 1,
    playTimer: null,
    // Tab 8: Self-Healing Online RM state
    shData: null,
    shLoading: false,
    shScenario: "scaffolding", // "scaffolding" | "unseen"
    shVariant: "full_self_healing",
    shSelectedKey: null, // "ix,iy"
    shShowHits: true,
    shShowExam: true,
    shShowStencil: true,
    shShowBeam: true,
    shChartMode: "curve", // "curve" | "bars"
    shHoverSeries: null,  // legend hover key for curve highlight
    shLegendBoxes: [],    // [{key, x0, x1, y0, y1}]
    shDriveT: 1.0,        // 0..1 sub-pass car replay along Powell -> Vallejo St
    shDrivePlaying: false,
    shDriveRaf: null,
    shDriveLastMs: 0,
    shDriveSpeedIdx: 1,   // 0 = 0.5x, 1 = 1x, 2 = 2x
  };

  const SH_DRIVE_SPEEDS = [
    { label: "0.5×", sec: 18.0 },
    { label: "1×", sec: 9.0 },
    { label: "2×", sec: 4.5 },
  ];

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

  function activeChosenModel() {
    const exp = currentExp();
    if (state.city === "munich" && exp.chosen_munich) return exp.chosen_munich;
    if (state.city === "sf" && state.band === "28" && exp.frames_28ghz_upa && state.upaArray !== "1x32") {
      return exp.chosen_28ghz_upa || "Hybrid MGAP (0% pilot)";
    }
    if (state.band === "28" && exp.chosen_28ghz) return exp.chosen_28ghz;
    if (state.city === "sf" && state.band === "3.5" && state.oodMode && exp.chosen_ood) return exp.chosen_ood;
    return exp.chosen || null;
  }

  function barColor(name) {
    const u = name.toUpperCase();
    if (name === activeChosenModel() || u.includes("MGAP") || u.includes("TRIGGER")) return cssVar("--c-mgap");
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

  function isSelfHealingTab() {
    const exp = currentExp();
    return Boolean(exp && exp.isSelfHealing);
  }

  const SH_COLORS_STD = {
    0: "#f97316", // Failsafe RP 100% Pilot
    1: "#06b6d4", // Same-Day 3x3 EWMA Buffer (0%p)
    2: "#4f46e5", // Consolidated Fourier RM (0%p)
    3: "#16a34a", // 3D GBM Direct LoS (0%p)
    4: "#eab308", // Staleness Probe RP 100%
  };
  const SH_COLORS_CB = {
    0: "#d55e00", // Vermilion (Failsafe RP 100%)
    1: "#56b4e9", // Sky blue (3x3 EWMA Buffer)
    2: "#cc79a7", // Reddish purple (Fourier RM)
    3: "#0072b2", // Deep blue (3D GBM Direct LoS)
    4: "#f0e442", // Yellow (Staleness Probe)
  };
  const SH_COLORS = { ...SH_COLORS_STD };

  const SH_LEGEND_TIPS = {
    old_sf: "Zero-forgetting check: standalone 0%-pilot Fourier RM on 200 already-mapped SF roads.",
    live_se: "Average net throughput of the car driving all 218 unseen-street spots on this pass.",
    exam_rm: "Standalone 0%-pilot Fourier RM scored on 54 held-out exam spots after each 3 AM retrain.",
    pilots: "Percentage of spots firing RP 100% pilots on this pass (right orange axis, tracks the highlighted method).",
    full_self_healing: "Full system: 3×3 EWMA forgets old rays, adapts S_cell to stop pilot spam, and fast-resets on Staleness Probes.",
    no_staleness_probe: "No Staleness Probe: heals scaffolding cleanly, but stays trapped once the obstacle clears because SNR never drops.",
    no_ewma: "No EWMA (equal average forever): old pre-scaffolding rays fight new reflections, lowering SE and spamming FS2 pilots.",
    no_s_cell: "Frozen Baseline SNR: heals the beam, but keeps spamming FS2 pilots because scaffolding SNR stays below old LoS.",
    static_no_healing: "Pre-healing MGAP baseline: fires Failsafe 2 RP 100% when blocked, but discards pilot readings instead of learning.",
  };

  function shEffectiveVariant() {
    return state.shVariant || "full_self_healing";
  }

  function shCurrentPasses() {
    if (!state.shData) return [];
    if (state.shScenario === "unseen") return state.shData.unseen_street.passes;
    return state.shData.scaffolding.passes_by_variant[shEffectiveVariant()] || [];
  }

  function shCurrentSnap() {
    const arr = shCurrentPasses();
    if (!arr.length) return null;
    return arr[Math.min(state.idx, arr.length - 1)];
  }

  async function ensureSelfHealingLoaded() {
    if (state.shData || state.shLoading) return;
    state.shLoading = true;
    $("map-title").textContent = "Loading Self-Healing Online RM data…";
    try {
      const res = await fetch(`data/self_healing.json?v=${Date.now()}`, { cache: "no-store" });
      state.shData = await res.json();
    } catch (err) {
      console.error("Failed to load self_healing.json:", err);
      $("map-title").textContent = "Failed to load data/self_healing.json";
    } finally {
      state.shLoading = false;
    }
    if (isSelfHealingTab() && state.shData) {
      initSelfHealingControls(true);
    }
  }

  function activeExpFrames() {
    const exp = currentExp();
    if (state.city === "munich" && exp.frames_munich) return exp.frames_munich;
    if (state.city === "sf" && state.band === "28" && exp.frames_28ghz_upa && state.upaArray !== "1x32") {
      const key = `${state.upaArray}_${state.upaGps}`;
      if (exp.frames_28ghz_upa[key]) return exp.frames_28ghz_upa[key];
    }
    if (state.band === "28" && exp.frames_28ghz) return exp.frames_28ghz;
    if (state.city === "sf" && state.band === "3.5" && state.oodMode && exp.frames_ood) return exp.frames_ood;
    return exp.frames;
  }

  function currentFrame() {
    if (!state.matches.length) return null;
    return state.matches[Math.min(state.idx, state.matches.length - 1)];
  }

  // ---- Data Loading ----
  async function init() {
    // Match current browser light/dark preference on load
    if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
      document.body.classList.add("dark");
      $("theme-btn").textContent = "Light mode";
    }
    const bust = `?v=${Date.now()}`;
    const [sceneRes, expRes] = await Promise.all([
      fetch("data/scene.json" + bust, { cache: "no-store" }),
      fetch("data/experiments.json" + bust, { cache: "no-store" }),
    ]);
    state.scenes = await sceneRes.json();
    state.exps = await expRes.json();
    state.exps.push({
      id: "self_healing",
      tab: "8. Self-Healing RM",
      title: "Two-Timescale Self-Healing Online RM",
      unit: "Pass",
      isSelfHealing: true,
      summary: "Recycles Failsafe 2 & 3 RP 100% pilots into a sparse 2 m 3×3 Gaussian EWMA covariance grid and nightly Fourier RM consolidation. Click any 2 m cell to inspect its live weights, SNR baseline, and denoising maths.",
    });

    await Promise.all(
      Object.entries(state.scenes).map(([key, sc]) => new Promise((res) => {
        const img = new Image();
        img.src = sc.map_img + bust;
        img.onload = () => { state.mapImgs[key] = img; res(); };
      }))
    );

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

  function updateCityAndBandToggles() {
    const exp = currentExp();
    const hasMun = Boolean(exp.frames_munich);
    if (!hasMun) state.city = "sf";
    const has28 = state.city === "sf" && Boolean(exp.frames_28ghz);
    if (!has28) state.band = "3.5";

    state.scene = state.scenes[state.city];
    state.mapImg = state.mapImgs[state.city];

    $("btn-city-sf").classList.toggle("active", state.city === "sf");
    $("btn-city-sf").title = "San Francisco · ⌘/Ctrl-click for Google Maps";
    $("btn-city-munich").classList.toggle("active", state.city === "munich");
    $("btn-city-munich").disabled = !hasMun;
    $("btn-city-munich").title = hasMun ? "Munich Old Town · ⌘/Ctrl-click for Google Maps" : "Munich data available on Tabs 1 & 5";

    $("btn-band-3p5").classList.toggle("active", state.band === "3.5");
    $("btn-band-28").classList.toggle("active", state.band === "28");
    $("btn-band-28").disabled = !has28;
    $("btn-band-28").title = has28 ? "Switch to 28 GHz mmWave" : "28 GHz data available on San Francisco Tabs 1 & 6";
  }

  function selectExperiment(idx) {
    stopPlay();
    state.expIdx = idx;
    state.route = null;
    state.los = "All";
    [...elTabs.children].forEach((b, i) => {
      b.classList.toggle("active", i === idx);
      if (i === idx && b.scrollIntoView) {
        b.scrollIntoView({ behavior: "smooth", inline: "center", block: "nearest" });
      }
    });

    const exp = currentExp();
    updateCityAndBandToggles();
    initExperimentControls(true);
  }

  function initExperimentControls(resetView) {
    const exp = currentExp();
    const isSh = isSelfHealingTab();

    // Toggle Tab 8 vs standard Tabs 1-7 controls cleanly
    ["row-sh-scenario", "row-sh-ablation", "row-sh-day", "row-sh-drive", "row-sh-display"].forEach((id) => {
      const el = $(id);
      if (el) el.classList.toggle("hidden", !isSh);
    });
    ["row-ood", "row-upa-array", "row-upa-gps", "row-drive", "row-speed", "row-age", "row-los", "row-display"].forEach((id) => {
      const el = $(id);
      if (el && isSh) el.classList.add("hidden");
    });

    const insp = $("sh-inspector");
    if (insp && !isSh) insp.classList.add("hidden");

    const colorKey = document.querySelector(".color-key");
    if (colorKey) colorKey.classList.toggle("hidden", isSh);

    if (isSh) {
      $("btn-scope-single").textContent = "Healing Curve";
      $("btn-scope-avg").textContent = "Method Bars";
      $("btn-scope-single").classList.toggle("active", state.shChartMode === "curve");
      $("btn-scope-avg").classList.toggle("active", state.shChartMode === "bars");
      $("btn-unit-pct").parentElement.classList.toggle("hidden", state.shChartMode !== "bars");
      $("slider-label").textContent = "Pass";
      if (!state.shData) {
        ensureSelfHealingLoaded();
        return;
      }
      initSelfHealingControls(resetView);
      return;
    }

    // Restore standard Tabs 1-7 chart toggles
    $("btn-scope-single").textContent = "This Sample";
    $("btn-scope-single").classList.toggle("active", state.chartScope === "single");
    $("btn-scope-avg").classList.toggle("active", state.chartScope === "avg");
    $("btn-unit-pct").parentElement.classList.remove("hidden");
    $("row-age").classList.remove("hidden");
    $("row-los").classList.remove("hidden");
    $("row-display").classList.remove("hidden");

    const rowOod = $("row-ood");
    const hasOod = state.city === "sf" && state.band === "3.5" && Boolean(exp.frames_ood);
    if (hasOod) {
      rowOod.classList.remove("hidden");
      buildPills(
        "pills-ood", [false, true], state.oodMode,
        (v) => (v ? "Unseen Streets (Failsafe 3)" : "Mapped Roads"),
        (v) => { state.oodMode = v; initExperimentControls(false); }
      );
    } else {
      rowOod.classList.add("hidden");
      state.oodMode = false;
    }

    // 28 GHz 2D UPA Hardware Scaling toggles (Tab 1 SF 28 GHz)
    const rowUpaArr = $("row-upa-array");
    const rowUpaGps = $("row-upa-gps");
    const hasUpa = state.city === "sf" && state.band === "28" && Boolean(exp.frames_28ghz_upa);
    if (hasUpa) {
      const arrLabels = {
        "1x32": "1×32 ULA (32)",
        "4x8": "4×8 UPA (32)",
        "8x8": "8×8 UPA (64)",
        "8x16": "8×16 UPA (128)",
      };
      rowUpaArr.classList.remove("hidden");
      buildPills(
        "pills-upa-array", ["1x32", "4x8", "8x8", "8x16"], state.upaArray,
        (v) => arrLabels[v] || v,
        (v) => { state.upaArray = v; initExperimentControls(false); }
      );
      if (state.upaArray !== "1x32") {
        rowUpaGps.classList.remove("hidden");
        buildPills(
          "pills-upa-gps", ["clean", "gps2m"], state.upaGps,
          (v) => (v === "clean" ? "0 m Clean GPS" : "2 m Noisy GPS"),
          (v) => { state.upaGps = v; initExperimentControls(false); }
        );
      } else {
        rowUpaGps.classList.add("hidden");
      }
    } else {
      rowUpaArr.classList.add("hidden");
      rowUpaGps.classList.add("hidden");
      state.upaArray = "1x32";
      state.upaGps = "clean";
    }

    const frames = activeExpFrames();

    // Drive selector (Tab 7: all 3 continuous 30 s drives!)
    const drives = [...new Set(frames.map((f) => f.dr).filter((d) => d !== undefined))].sort((a, b) => a - b);
    const rowDrive = $("row-drive");
    if (drives.length > 1) {
      rowDrive.classList.remove("hidden");
      if (state.drive === null || !drives.includes(state.drive)) state.drive = drives[0];
      const driveLabels = { 0: "Drive 1 · Bus + Turns", 1: "Drive 2 · NLoS Turns", 2: "Drive 3 · Corners" };
      buildPills("pills-drive", drives, state.drive, (d) => driveLabels[d] || `Drive ${d + 1}`, (d) => {
        state.drive = d;
        refreshScenarioPills();
        applyFilters(false);
      });
    } else {
      rowDrive.classList.add("hidden");
      state.drive = null;
    }

    const speeds = [...new Set(frames.map((f) => f.sp))].sort((a, b) => a - b);
    const ages = [...new Set(frames.map((f) => f.ag))].sort((a, b) => a - b);
    state.speed = speeds[0];
    const validAges = ages.filter((ag) => frames.some((f) => Math.abs(f.sp - state.speed) < 1e-3 && Math.abs(f.ag - ag) < 1e-3));
    state.age = validAges.length ? validAges[validAges.length - 1] : ages[ages.length - 1];

    buildPills("pills-los", ["All", "LoS", "NLoS"], state.los, (v) => v, (v) => { state.los = v; applyFilters(false); });
    refreshScenarioPills();

    $("slider-label").textContent = exp.unit;
    applyFilters(resetView);
  }

  function initSelfHealingControls(resetView) {
    stopPlay();
    buildPills(
      "pills-sh-scenario", ["scaffolding", "unseen"], state.shScenario,
      (v) => (v === "scaffolding" ? "Permanent Scaffolding · Failsafe 2" : "Unseen Street · Failsafe 3"),
      (v) => {
        state.shScenario = v;
        state.shSelectedKey = null;
        state.idx = 0;
        initSelfHealingControls(true);
      }
    );

    const rowAbl = $("row-sh-ablation");
    const rowDrv = $("row-sh-drive");
    if (state.shScenario === "scaffolding") {
      rowAbl.classList.remove("hidden");
      if (rowDrv) rowDrv.classList.add("hidden");
      stopShDrive();
      const vmeta = state.shData.scaffolding.variant_meta;
      const vkeys = Object.keys(vmeta);
      buildPills(
        "pills-sh-ablation", vkeys, state.shVariant,
        (k) => vmeta[k],
        (k) => {
          state.shVariant = (state.shVariant === k) ? null : k;
          elTooltip.classList.add("hidden");
          initSelfHealingControls(false);
        }
      );
      [...$("pills-sh-ablation").children].forEach((btn, bi) => {
        const vk = vkeys[bi];
        btn.addEventListener("mouseenter", () => {
          if (SH_LEGEND_TIPS[vk]) {
            elTooltip.textContent = SH_LEGEND_TIPS[vk];
            elTooltip.classList.remove("hidden");
            const r = btn.getBoundingClientRect();
            const tw = Math.min(340, elTooltip.offsetWidth || 300);
            const th = elTooltip.offsetHeight || 42;
            const left = Math.min(Math.max(12, r.left), window.innerWidth - tw - 12);
            const top = Math.max(12, r.top - th - 8);
            elTooltip.style.left = `${left}px`;
            elTooltip.style.top = `${top}px`;
          }
          if (state.shChartMode === "curve") {
            state.shHoverSeries = vk;
            renderChart();
          }
        });
        btn.addEventListener("mouseleave", () => {
          elTooltip.classList.add("hidden");
          if (state.shHoverSeries === vk) {
            state.shHoverSeries = null;
            renderChart();
          }
        });
      });
    } else {
      rowAbl.classList.add("hidden");
      if (rowDrv) rowDrv.classList.remove("hidden");
    }

    const passes = shCurrentPasses();
    state.matches = passes;
    state.idx = Math.min(state.idx, Math.max(0, passes.length - 1));
    const slider = $("frame-slider");
    slider.min = 0;
    slider.max = Math.max(0, passes.length - 1);
    slider.value = state.idx;

    const tlSlider = $("sh-timeline-slider");
    tlSlider.min = 0;
    tlSlider.max = Math.max(0, passes.length - 1);
    tlSlider.value = state.idx;

    // Clean clickable milestone ticks under the timeline slider
    const sc = state.shData ? state.shData.scaffolding : null;
    const sp0 = sc ? sc.scaffolding_passes[0] : 11;
    const sp1 = sc ? sc.scaffolding_passes[1] : 40;
    const ticks = state.shScenario === "unseen"
      ? [
          { lbl: "Day 0", idx: 0 },
          { lbl: "P2 · 3 AM", idx: 2 },
          { lbl: "P4 · EWMA", idx: 4 },
          { lbl: "P5 · 3 AM", idx: 5 },
          { lbl: "P10 · 3 AM", idx: 10 },
          { lbl: "P20 · 3 AM", idx: 20 },
        ]
      : [
          { lbl: "Normal", idx: Math.min(4, sp0 - 2), min: 0, max: sp0 - 2 },
          { lbl: "Scaff. Hit", idx: sp0, min: sp0 - 1, max: sp0 + 4 },
          { lbl: "Healed", idx: Math.min(sp1 - 5, sp0 + 18), min: sp0 + 5, max: sp1 - 1 },
          { lbl: "Cleared", idx: sp1 + 2, min: sp1, max: sp1 + 11 },
          { lbl: "Recovered", idx: Math.max(sp1 + 12, passes.length - 6), min: sp1 + 12, max: passes.length - 1 },
        ];
    const elTicks = $("sh-timeline-ticks");
    elTicks.innerHTML = "";
    ticks.forEach((tk) => {
      const btn = document.createElement("button");
      btn.type = "button";
      const isAct = tk.min !== undefined ? (state.idx >= tk.min && state.idx <= tk.max) : (state.idx === tk.idx);
      btn.className = "sh-timeline-tick" + (isAct ? " active" : "");
      btn.dataset.idx = String(tk.idx);
      if (tk.min !== undefined) {
        btn.dataset.min = String(tk.min);
        btn.dataset.max = String(tk.max);
      }
      btn.textContent = tk.lbl;
      btn.addEventListener("click", () => {
        stopPlay();
        stopShDrive();
        state.shDriveT = 1.0;
        state.idx = Math.min(passes.length - 1, tk.idx);
        $("frame-slider").value = state.idx;
        $("sh-timeline-slider").value = state.idx;
        renderAll();
      });
      elTicks.appendChild(btn);
    });

    // Auto-select an informative NLoS cell so the inspector is immediately alive
    const snap = shCurrentSnap();
    if (snap && snap.cells.length && !state.shSelectedKey) {
      const nlosCell = snap.cells.find((c) => c[11] === 0) || snap.cells[0];
      state.shSelectedKey = `${nlosCell[0]},${nlosCell[1]}`;
    }
    if (resetView) fitSelfHealingView();
    renderAll();
  }

  function fitSelfHealingView() {
    const snap = shCurrentSnap();
    if (!snap || !snap.cells.length) { fitWholeScene(); return; }
    const cs = state.shScenario === "unseen" ? state.shData.unseen_street.cell_size_m : state.shData.scaffolding.cell_size_m;
    const rect = mapStage.getBoundingClientRect();
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const c of snap.cells) {
      const cx = (c[0] + 0.5) * cs, cy = (c[1] + 0.5) * cs;
      if (cx < minX) minX = cx;
      if (cx > maxX) maxX = cx;
      if (cy < minY) minY = cy;
      if (cy > maxY) maxY = cy;
    }
    state.view.cx = (minX + maxX) / 2;
    state.view.cy = (minY + maxY) / 2;
    const spanX = Math.max(85, (maxX - minX) * 1.45);
    const spanY = Math.max(85, (maxY - minY) * 1.45);
    state.view.scale = Math.min(rect.width / spanX, rect.height / spanY);
  }

  function refreshScenarioPills() {
    const frames = activeExpFrames();
    const speeds = [...new Set(frames.map((f) => f.sp))].sort((a, b) => a - b);
    const ages = [...new Set(frames.map((f) => f.ag))].sort((a, b) => a - b);
    const validAgesForSpeed = ages.filter((ag) =>
      frames.some((f) => Math.abs(f.sp - state.speed) < 1e-3 && Math.abs(f.ag - ag) < 1e-3)
    );
    if (validAgesForSpeed.length && !validAgesForSpeed.includes(state.age)) {
      state.age = validAgesForSpeed.reduce((best, cur) =>
        Math.abs(cur - state.age) < Math.abs(best - state.age) ? cur : best
      );
    }
    buildPills(
      "pills-speed", speeds, state.speed, (v) => fmtSpeed(v),
      (v) => { state.speed = v; refreshScenarioPills(); applyFilters(true); },
      (v) => speeds.length === 1 || !frames.some((f) => Math.abs(f.sp - v) < 1e-3)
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
    const frames = activeExpFrames();
    const prevFrame = currentFrame();
    const prevAnchor = prevFrame ? prevFrame.a : null;
    state.matches = frames.filter((f) => {
      if (state.drive !== null && f.dr !== state.drive) return false;
      if (state.drive === null && Math.abs(f.sp - state.speed) > 1e-3) return false;
      if (Math.abs(f.ag - state.age) > 1e-3) return false;
      if (state.route !== null && f.r !== state.route) return false;
      if (state.los === "LoS" && !f.los) return false;
      if (state.los === "NLoS" && f.los) return false;
      return true;
    });
    // Hide Speed row on multi-drive continuous drives where speed varies smoothly per frame
    $("row-speed").classList.toggle("hidden", state.drive !== null);
    // Preserve current sample (by anchor id across band switches & LoS filters!)
    const keepIdx = prevAnchor !== null ? state.matches.findIndex((f) => f.a === prevAnchor) : -1;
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
    const span = state.scene.radius_m * 2.2;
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

  function worldToLatLon(wx, wy, sceneObj = state.scene) {
    const tr = sceneObj && sceneObj.gps_transform;
    if (!tr) return null;
    const [lat0, lon0] = tr.origin_lat_lon;
    const R = tr.R;
    const T = tr.T;
    const dx = wx - T[0];
    const dy = wy - T[1];
    const east = dx * R[0][0] + dy * R[0][1];
    const north = dx * R[1][0] + dy * R[1][1];
    const R_EARTH = 6371000.0;
    const lat = lat0 + (north / R_EARTH) * (180.0 / Math.PI);
    const lon = lon0 + (east / (R_EARTH * Math.cos((lat0 * Math.PI) / 180.0))) * (180.0 / Math.PI);
    return [lat, lon];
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

    // Tab 8: Self-Healing Online RM map mode (2 m grid cells, 3x3 stencil, pilot hits, live beam)
    if (isSelfHealingTab()) {
      renderSelfHealingMap(w, h);
      return;
    }

    // 3. Training points (use held-out training split when viewing Unseen Streets OOD mode)
    const legendItems = [];
    if (state.showTrain) {
      const useOodTrain = state.city === "sf" && state.band === "3.5" && state.oodMode && state.scene.ood_train_los && state.scene.ood_train_los.length;
      const trLos = useOodTrain ? state.scene.ood_train_los : state.scene.train_los;
      const trNlos = useOodTrain ? state.scene.ood_train_nlos : state.scene.train_nlos;
      mapCtx.fillStyle = "rgba(59, 130, 246, 0.38)";
      for (const [tx, ty] of trLos) {
        const [sx, sy] = worldToScreen(tx, ty, w, h);
        if (sx >= -4 && sx <= w + 4 && sy >= -4 && sy <= h + 4) mapCtx.fillRect(sx - 1.5, sy - 1.5, 3, 3);
      }
      mapCtx.fillStyle = "rgba(249, 115, 22, 0.36)";
      for (const [tx, ty] of trNlos) {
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
      legendItems.push(["cone", mCol, "Beam cone (±3 dB margin)"]);
    }

    // Option 2: Real Sionna 3D ray paths (independent toggle + top 1-3 slider, crisp opacity by real dB power)
    const expHasRays = state.matches.some((m) => m.paths && m.paths.length);
    const frameHasRays = Boolean(f.paths && f.paths.length);
    const lblRays = $("lbl-rays");
    if (lblRays) {
      lblRays.style.display = expHasRays ? "" : "none";
      lblRays.style.opacity = frameHasRays ? "1" : "0.45";
    }
    const rayWrap = $("ray-slider-wrap");
    if (rayWrap) rayWrap.classList.toggle("hidden", !(frameHasRays && state.showRays));
    if (state.showRays && frameHasRays) {
      let drewRefl = false;
      // Drop negligible echoes < -22 dB (<0.6% power) so distant stray bounces don't clutter LoS frames,
      // and give crisp power contrast between dominant (0 dB) vs secondary (-12 dB) rays.
      const visibleRays = f.paths.slice(0, state.rayCount).filter((p) => p.pts && p.pts.length >= 2 && p.db >= -22.0);
      for (const p of [...visibleRays].reverse()) {
        const rel = Math.max(0.0, Math.min(1.0, 1.0 + p.db / 22.0));
        const alpha = 0.22 + 0.78 * (rel * rel);
        mapCtx.beginPath();
        p.pts.forEach(([px, py], pi) => {
          const [sx, sy] = worldToScreen(px, py, w, h);
          if (pi === 0) mapCtx.moveTo(sx, sy);
          else mapCtx.lineTo(sx, sy);
        });
        mapCtx.strokeStyle = p.los ? "#16a34a" : "#e11d48";
        mapCtx.globalAlpha = alpha;
        mapCtx.lineWidth = p.los ? 2.8 : (1.5 + 1.4 * rel);
        mapCtx.stroke();
        mapCtx.globalAlpha = 1.0;
        if (!p.los) drewRefl = true;
      }
      if (drewRefl) legendItems.push(["line", "#e11d48", "Sionna 3D reflections"]);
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
      legendItems.push(["diamond", "#f97316", "OSM candidates"]);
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

  function renderSelfHealingMap(w, h) {
    const snap = shCurrentSnap();
    const isUnseen = state.shScenario === "unseen";
    const meta = state.shData ? (isUnseen ? state.shData.unseen_street : state.shData.scaffolding) : null;
    const cs = meta ? meta.cell_size_m : 2.0;
    const [bsx, bsy] = worldToScreen(state.scene.bs[0], state.scene.bs[1], w, h);

    // Subtle background reference of already-mapped SF roads on Unseen Street scenario
    if (isUnseen && state.scene.ood_train_los) {
      mapCtx.fillStyle = "rgba(148, 163, 184, 0.25)";
      for (const [tx, ty] of state.scene.ood_train_los) {
        const [sx, sy] = worldToScreen(tx, ty, w, h);
        if (sx >= -3 && sx <= w + 3 && sy >= -3 && sy <= h + 3) mapCtx.fillRect(sx - 1, sy - 1, 2, 2);
      }
      for (const [tx, ty] of state.scene.ood_train_nlos) {
        const [sx, sy] = worldToScreen(tx, ty, w, h);
        if (sx >= -3 && sx <= w + 3 && sy >= -3 && sy <= h + 3) mapCtx.fillRect(sx - 1, sy - 1, 2, 2);
      }
    }

    if (!snap) {
      mapCtx.restore();
      return;
    }

    // Two-street + crossing projection: Leg 1 = Powell St (N->S, 0..0.48), Leg 2 = Vallejo St (W->E, 0.48..1.0)
    const INT_X = 206.0, INT_Y = -370.0;
    const POW_UX = 0.126, POW_UY = -0.992; // Powell N -> S unit vector
    const VAL_UX = 0.988, VAL_UY = 0.157;  // Vallejo W -> E unit vector
    const POW_START = [171.5, -129.0], POW_END = [214.5, -427.0];
    const VAL_START = [181.0, -374.0], VAL_END = [513.0, -321.5];

    const shStreetPos = (wx, wy) => {
      const dx = wx - INT_X, dy = wy - INT_Y;
      const dPow = Math.abs(dx * POW_UY - dy * POW_UX);
      const dVal = Math.abs(dx * VAL_UY - dy * VAL_UX);
      if (dPow <= dVal) {
        const u = Math.max(0, Math.min(1, (-129.0 - wy) / (-129.0 - (-427.0))));
        return u * 0.48;
      }
      const u = Math.max(0, Math.min(1, (wx - 181.0) / (513.0 - 181.0)));
      return 0.48 + u * 0.52;
    };

    const passes = shCurrentPasses();
    const isDriving = isUnseen && state.idx > 0 && state.shDriveT < 0.999;
    const prevSnap = isDriving ? passes[state.idx - 1] : null;
    const prevCellMap = new Map();
    if (prevSnap) {
      for (const pc of prevSnap.cells) prevCellMap.set(`${pc[0]},${pc[1]}`, pc);
    }

    const displayCells = [];
    let carPos = null;
    let carCell = null;
    if (isDriving) {
      const t = state.shDriveT;
      if (t <= 0.48) {
        const u = t / 0.48;
        carPos = [
          POW_START[0] + u * (POW_END[0] - POW_START[0]),
          POW_START[1] + u * (POW_END[1] - POW_START[1]),
        ];
      } else {
        const u = (t - 0.48) / 0.52;
        carPos = [
          VAL_START[0] + u * (VAL_END[0] - VAL_START[0]),
          VAL_START[1] + u * (VAL_END[1] - VAL_START[1]),
        ];
      }

      let bestDist2 = Infinity;
      for (const c of snap.cells) {
        const cx = (c[0] + 0.5) * cs, cy = (c[1] + 0.5) * cs;
        const s = shStreetPos(cx, cy);
        const key = `${c[0]},${c[1]}`;
        let activeC = null;
        if (s <= t) {
          activeC = c;
          displayCells.push(c);
        } else if (prevCellMap.has(key)) {
          activeC = prevCellMap.get(key);
          displayCells.push(activeC);
        }
        if (activeC) {
          const d2 = (cx - carPos[0]) ** 2 + (cy - carPos[1]) ** 2;
          if (d2 < bestDist2) { bestDist2 = d2; carCell = activeC; }
        }
      }
    } else {
      for (const c of snap.cells) displayCells.push(c);
    }

    const cellMap = new Map();
    for (const c of displayCells) cellMap.set(`${c[0]},${c[1]}`, c);
    if (state.shSelectedKey && !cellMap.has(state.shSelectedKey) && displayCells.length) {
      // Keep nearest cell selected across passes
      const [six, siy] = state.shSelectedKey.split(",").map(Number);
      let best = displayCells[0], bestD = Infinity;
      for (const c of displayCells) {
        const d = (c[0] - six) ** 2 + (c[1] - siy) ** 2;
        if (d < bestD) { bestD = d; best = c; }
      }
      state.shSelectedKey = `${best[0]},${best[1]}`;
    }

    const selCell = state.shSelectedKey ? cellMap.get(state.shSelectedKey) : null;
    const beamCell = isDriving && carCell ? carCell : selCell;

    // 1. Selected cell (or live car's active cell) beam cone from BS
    if (state.shShowBeam && beamCell) {
      const cx = (beamCell[0] + 0.5) * cs;
      const cy = (beamCell[1] + 0.5) * cs;
      const dist = Math.hypot(cx - state.scene.bs[0], cy - state.scene.bs[1]);
      const coneLen = Math.max(45, dist * 1.18);
      const centerRad = (beamCell[10] * Math.PI) / 180;
      const hwRad = (4.2 * Math.PI) / 180;
      const col = SH_COLORS[beamCell[2]] || "#4f46e5";
      mapCtx.save();
      mapCtx.beginPath();
      mapCtx.moveTo(bsx, bsy);
      for (let s = 0; s <= 18; s++) {
        const a = centerRad - hwRad + (2 * hwRad * s) / 18;
        const [px, py] = worldToScreen(state.scene.bs[0] + Math.cos(a) * coneLen, state.scene.bs[1] + Math.sin(a) * coneLen, w, h);
        mapCtx.lineTo(px, py);
      }
      mapCtx.closePath();
      mapCtx.fillStyle = col + "2b";
      mapCtx.fill();
      mapCtx.strokeStyle = col + "aa";
      mapCtx.lineWidth = 1.4;
      mapCtx.stroke();
      mapCtx.restore();
    }

    // 2. Draw all active 2 m x 2 m cells colour-coded by serving system
    const pxCell = Math.max(4.5, cs * state.view.scale);
    for (const c of displayCells) {
      const wx0 = c[0] * cs, wy1 = (c[1] + 1) * cs;
      const [sx, sy] = worldToScreen(wx0, wy1, w, h);
      if (sx + pxCell < -6 || sx > w + 6 || sy + pxCell < -6 || sy > h + 6) continue;
      const col = SH_COLORS[c[2]] || "#4f46e5";
      mapCtx.fillStyle = col + "cc";
      mapCtx.fillRect(sx, sy, pxCell, pxCell);
      mapCtx.strokeStyle = document.body.classList.contains("dark") ? "rgba(15,23,42,0.55)" : "rgba(255,255,255,0.72)";
      mapCtx.lineWidth = 0.7;
      mapCtx.strokeRect(sx, sy, pxCell, pxCell);
    }

    // 3. Draw 3x3 Gaussian stencil around clicked cell
    if (state.shShowStencil && selCell) {
      const [six, siy] = [selCell[0], selCell[1]];
      const sigma = meta.spatial_sigma_m || 2.0;
      const inv2s2 = 1.0 / (2.0 * sigma * sigma);
      for (let dx = -1; dx <= 1; dx++) {
        for (let dy = -1; dy <= 1; dy++) {
          const ix = six + dx, iy = siy + dy;
          const [sx, sy] = worldToScreen(ix * cs, (iy + 1) * cs, w, h);
          const isCtr = dx === 0 && dy === 0;
          const hasData = cellMap.has(`${ix},${iy}`);
          mapCtx.strokeStyle = isCtr ? "#ffffff" : (hasData ? "#0f172a" : "rgba(100,116,139,0.55)");
          mapCtx.lineWidth = isCtr ? 2.4 : 1.3;
          if (!isCtr) mapCtx.setLineDash([3, 2]);
          mapCtx.strokeRect(sx, sy, pxCell, pxCell);
          mapCtx.setLineDash([]);
          if (isCtr) {
            mapCtx.strokeStyle = "#0f172a";
            mapCtx.lineWidth = 1.0;
            mapCtx.strokeRect(sx - 1, sy - 1, pxCell + 2, pxCell + 2);
          }
          // Show Gaussian distance weights when zoomed in enough
          if (pxCell >= 22) {
            const g = Math.exp(-((dx * cs) ** 2 + (dy * cs) ** 2) * inv2s2);
            mapCtx.fillStyle = document.body.classList.contains("dark") ? "#f8fafc" : "#0f172a";
            mapCtx.font = "600 9px -apple-system, sans-serif";
            mapCtx.textAlign = "center";
            mapCtx.textBaseline = "middle";
            mapCtx.fillText(g.toFixed(2), sx + pxCell / 2, sy + pxCell / 2);
          }
        }
      }
    }

    // 4. Held-out 20% Exam spots (hollow purple diamonds — NEVER feed R_cell!)
    if (isUnseen && state.shShowExam && meta.exam_pts) {
      mapCtx.save();
      for (const [ex, ey] of meta.exam_pts) {
        const [sx, sy] = worldToScreen(ex, ey, w, h);
        if (sx < -6 || sx > w + 6 || sy < -6 || sy > h + 6) continue;
        mapCtx.beginPath();
        mapCtx.moveTo(sx, sy - 4);
        mapCtx.lineTo(sx + 4, sy);
        mapCtx.lineTo(sx, sy + 4);
        mapCtx.lineTo(sx - 4, sy);
        mapCtx.closePath();
        mapCtx.fillStyle = "rgba(147, 51, 234, 0.25)";
        mapCtx.fill();
        mapCtx.strokeStyle = "#9333ea";
        mapCtx.lineWidth = 1.3;
        mapCtx.stroke();
      }
      mapCtx.restore();
    }

    // 5. Pilot training hits that landed on this pass (noisy 2 m GPS car positions!)
    if (state.shShowHits && snap.hits && snap.hits.length) {
      for (const [hx, hy, kind] of snap.hits) {
        let recentPing = false;
        if (isDriving) {
          const hs = shStreetPos(hx, hy);
          if (hs > state.shDriveT) continue;
          if (state.shDriveT - hs < 0.045) recentPing = true;
        }
        const [sx, sy] = worldToScreen(hx, hy, w, h);
        if (sx < -6 || sx > w + 6 || sy < -6 || sy > h + 6) continue;
        if (recentPing) {
          mapCtx.beginPath();
          mapCtx.arc(sx, sy, 7.5, 0, Math.PI * 2);
          mapCtx.strokeStyle = kind === 1 ? "rgba(236,72,153,0.75)" : "rgba(249,115,22,0.85)";
          mapCtx.lineWidth = 1.8;
          mapCtx.stroke();
        }
        mapCtx.beginPath();
        mapCtx.arc(sx, sy, 2.7, 0, Math.PI * 2);
        // kind 0 = train pilot (amber), kind 1 = 15% val car (magenta), kind 2 = staleness probe (yellow)
        mapCtx.fillStyle = kind === 1 ? "#ec4899" : (kind === 2 ? "#facc15" : "#fff7ed");
        mapCtx.fill();
        mapCtx.strokeStyle = kind === 1 ? "#831843" : "#9a3412";
        mapCtx.lineWidth = 1.0;
        mapCtx.stroke();
      }
    }

    // 5b. Live car dot while driving through the pass
    if (isDriving && carPos) {
      const [csx, csy] = worldToScreen(carPos[0], carPos[1], w, h);
      mapCtx.save();
      mapCtx.beginPath();
      mapCtx.arc(csx, csy, 11, 0, Math.PI * 2);
      mapCtx.fillStyle = "rgba(250, 204, 21, 0.25)";
      mapCtx.fill();
      mapCtx.beginPath();
      mapCtx.arc(csx, csy, 5.5, 0, Math.PI * 2);
      mapCtx.fillStyle = "#facc15";
      mapCtx.fill();
      mapCtx.strokeStyle = "#0f172a";
      mapCtx.lineWidth = 1.8;
      mapCtx.stroke();
      mapCtx.restore();
    }

    // Update top-right badge with live car serving method while driving (restore pass badge at 100%)
    if (isUnseen) {
      if (isDriving && carCell) {
        const srcShort = {
          0: "Failsafe 3 · RP 100%",
          1: "3×3 EWMA Buffer",
          2: "Consolidated Fourier RM",
          3: "3D GBM Direct LoS",
          4: "Staleness Probe",
        }[carCell[2]] || "Active";
        const cCol = SH_COLORS[carCell[2]] || "#4f46e5";
        elBadge.textContent = `Car: ${srcShort} · ${carCell[11] ? "LoS" : "NLoS"} · ${carCell[8].toFixed(0)}%`;
        elBadge.style.color = cCol;
        elBadge.style.borderColor = cCol;
        elBadge.classList.remove("hidden");
      } else {
        elBadge.textContent = snap.retrain
          ? `3 AM Retrain · Exam ${snap.exam_hyb_pct.toFixed(1)}%`
          : `Day ${snap.day} · Pilots ${snap.pilot_pct.toFixed(1)}%`;
        elBadge.style.color = snap.retrain ? "#4f46e5" : "#f97316";
        elBadge.style.borderColor = snap.retrain ? "#4f46e5" : "#f97316";
      }
    }

    // 6. In-line street labels placed beyond the 200 m circle so they never cover cells
    if (isUnseen) {
      const dark = document.body.classList.contains("dark");
      const drawStreetLabel = (text, wx, wy, angleDeg, align) => {
        const [sx, sy] = worldToScreen(wx, wy, w, h);
        if (sx < -80 || sx > w + 80 || sy < -40 || sy > h + 40) return;
        mapCtx.save();
        mapCtx.translate(sx, sy);
        if (angleDeg) mapCtx.rotate((angleDeg * Math.PI) / 180);
        mapCtx.font = "700 10.5px -apple-system, BlinkMacSystemFont, sans-serif";
        mapCtx.textAlign = align || "center";
        mapCtx.textBaseline = "middle";
        mapCtx.lineWidth = 3.2;
        mapCtx.strokeStyle = dark ? "rgba(15, 23, 42, 0.9)" : "rgba(255, 255, 255, 0.92)";
        mapCtx.strokeText(text, 0, 0);
        mapCtx.fillStyle = dark ? "#cbd5e1" : "#334155";
        mapCtx.fillText(text, 0, 0);
        mapCtx.restore();
      };
      drawStreetLabel("Vallejo St", 524, -320, -9.0, "left");
      drawStreetLabel("Powell St", 169, -116, 82.8, "right");
    }

    // 7. Base Station tower triangle
    mapCtx.save();
    mapCtx.beginPath();
    mapCtx.moveTo(bsx, bsy - 8);
    mapCtx.lineTo(bsx + 7, bsy + 6);
    mapCtx.lineTo(bsx - 7, bsy + 6);
    mapCtx.closePath();
    mapCtx.fillStyle = "#111827";
    mapCtx.fill();
    mapCtx.strokeStyle = "#ffffff";
    mapCtx.lineWidth = 1.6;
    mapCtx.stroke();
    mapCtx.restore();

    // Clean minimalist legend
    const leg = [
      ["swatch", SH_COLORS[0], isUnseen ? "Failsafe 3 → RP 100%" : "Failsafe 2 → RP 100%"],
      ["swatch", SH_COLORS[1], "3×3 EWMA Buffer"],
      ["swatch", SH_COLORS[2], isUnseen ? "Consolidated Fourier RM" : "Mapped Fourier RM"],
      ["swatch", SH_COLORS[3], "3D GBM Direct LoS"],
    ];
    if (!isUnseen) leg.push(["swatch", SH_COLORS[4], "Staleness Probe"]);
    if (state.shShowHits) {
      leg.push(["dot", "#fff7ed", "Pilot car hit"]);
      if (isUnseen) leg.push(["dot", "#ec4899", "Validation car hit"]);
    }
    if (isUnseen && state.shShowExam) leg.push(["diamond", "#9333ea", "Held-Out Exam"]);
    elLegend.innerHTML = leg
      .map(([shape, c, lbl]) => {
        const ic = shape === "swatch"
          ? `<i class="leg-swatch" style="background:${c}"></i>`
          : shape === "diamond"
            ? `<i class="leg-diamond" style="background:${c}"></i>`
            : `<i class="leg-dot" style="background:${c}"></i>`;
        return `<div class="leg-item"><span class="leg-icon">${ic}</span><span>${lbl}</span></div>`;
      })
      .join("");

    mapCtx.restore();
    renderSelfHealingInspector(selCell, meta, snap);
  }

  function renderSelfHealingInspector(c, meta, snap) {
    const el = $("sh-inspector");
    if (!c || !meta) {
      el.classList.add("hidden");
      return;
    }
    const cs = meta.cell_size_m || 2.0;
    const cx = ((c[0] + 0.5) * cs).toFixed(1);
    const cy = ((c[1] + 0.5) * cs).toFixed(1);
    const srcCode = c[2];
    const srcLbl = (state.shData.src_labels && state.shData.src_labels[String(srcCode)]) || "Active";
    const col = SH_COLORS[srcCode] || "#4f46e5";
    const wOwn = c[3], wEff = c[4], sDb = c[5], age = c[6], dirty = c[7], sePct = c[8], eigPct = c[9], bDeg = c[10], isLos = c[11];
    const tau = meta.tau_mem || 5.0;
    const wMin = meta.w_min || 1.5;
    const decayVal = age >= 90 ? 0.0 : Math.exp(-age / tau);
    const statusTxt = dirty
      ? (wEff >= wMin ? "Graduated · Pending 3 AM retrain" : "Collecting pilots")
      : (wEff >= wMin ? "Consolidated into Fourier RM" : "Pre-survey");

    el.innerHTML = `
      <div class="sh-insp-hdr">
        <span class="sh-insp-title">Cell ${c[0]}, ${c[1]} · ${isLos ? "LoS" : "NLoS"}</span>
        <button type="button" class="sh-insp-close" id="btn-sh-insp-close" title="Close">×</button>
      </div>
      <div class="sh-insp-badge" style="background:${col}22;color:${col};border:1px solid ${col}66">${srcLbl}</div>
      <div class="sh-insp-grid">
        <div class="sh-insp-kv"><span>Own Cell</span><strong>${wOwn.toFixed(2)} cars</strong></div>
        <div class="sh-insp-kv"><span>3×3 Pooled</span><strong>${wEff.toFixed(2)} ${wEff >= wMin ? "✓" : ""}</strong></div>
        <div class="sh-insp-kv"><span>Baseline SNR</span><strong>${sDb.toFixed(1)} dB</strong></div>
        <div class="sh-insp-kv"><span>Net Throughput</span><strong>${sePct.toFixed(1)}%</strong></div>
        <div class="sh-insp-kv"><span>Top-Eig Share</span><strong>${eigPct.toFixed(1)}%</strong></div>
        <div class="sh-insp-kv"><span>Beam Aim</span><strong>${bDeg.toFixed(0)}°</strong></div>
      </div>
      <div class="sh-insp-state">${statusTxt}</div>
      <div class="sh-insp-hint">Click any 2 m cell to inspect.</div>
    `;
    el.classList.remove("hidden");
    const closeBtn = $("btn-sh-insp-close");
    if (closeBtn) {
      closeBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        state.shSelectedKey = null;
        el.classList.add("hidden");
        renderMap();
      });
    }
  }

  function renderSelfHealingChart() {
    const dpr = window.devicePixelRatio || 1;
    const rect = chartCanvas.getBoundingClientRect();
    const w = Math.floor(rect.width);
    const h = Math.floor(rect.height);
    if (w <= 0 || h <= 0 || !state.shData) return;
    if (chartCanvas.width !== Math.round(w * dpr) || chartCanvas.height !== Math.round(h * dpr)) {
      chartCanvas.width = Math.round(w * dpr);
      chartCanvas.height = Math.round(h * dpr);
    }
    chartCtx.save();
    chartCtx.scale(dpr, dpr);
    chartCtx.clearRect(0, 0, w, h);

    const textCol = cssVar("--text");
    const mutedCol = cssVar("--muted");
    const gridCol = cssVar("--border");
    const cb = document.body.classList.contains("cb-mode");
    const pal = cb
      ? {
          oldSf: "#009e73", liveSe: "#0072b2", examRm: "#cc79a7", pilot: "#d55e00", pilotTxt: "#d55e00",
          scaffBar: "#d55e00", clearBar: "#0072b2",
          full: "#0072b2", noScell: "#009e73", noEwma: "#cc79a7", noProbe: "#e69f00", stat: "#64748b",
          scaffShade: "rgba(213, 94, 0, 0.12)", pilotFill: "rgba(213, 94, 0, 0.10)",
        }
      : {
          oldSf: "#0f766e", liveSe: "#2563eb", examRm: "#4f46e5", pilot: "#f97316", pilotTxt: "#ea580c",
          scaffBar: "#e11d48", clearBar: "#2563eb",
          full: "#2563eb", noScell: "#0d9488", noEwma: "#9333ea", noProbe: "#d97706", stat: "#64748b",
          scaffShade: "rgba(239, 68, 68, 0.13)", pilotFill: "rgba(234, 88, 12, 0.09)",
        };
    const isUnseen = state.shScenario === "unseen";
    const snap = shCurrentSnap();

    if (state.shChartMode === "bars") {
      // Bar chart at the selected Pass/Day (supports both % Oracle AND bps/Hz!)
      const usePct = state.percent;
      let entries = [];
      let chosenName = "";
      let maxVal = 100;
      if (isUnseen) {
        const u = state.shData.unseen_street;
        const b = u.baselines;
        const oTr = u.mean_oracle_bps || 3.4;
        const oEx = u.exam_oracle_bps || oTr;
        const oMp = u.mapped_oracle_bps || 6.0;
        const toVal = (pct, oBps) => (usePct ? pct : (pct / 100.0) * oBps);
        entries = [
          ["Unhealed RM", toVal(b.fourier_unhealed_exam_2m.rm_all, oEx), "#94a3b8"],
          ["Always RP 100%", toVal(b.always_rp100_traffic_all, oTr), pal.pilot],
          ["Live Healing", toVal(snap.all_pct, oTr), pal.liveSe],
          ["Healed RM", toVal(snap.exam_hyb_pct, oEx), pal.examRm],
          ["Old SF", toVal(snap.mapped_sf_pct, oMp), pal.oldSf],
        ];
        chosenName = "Healed RM";
        if (!usePct) maxVal = Math.max(...entries.map((e) => e[1]), 1.0) * 1.18;
      } else {
        // Grouped 2-Phase Method Bars for Scaffolding: Scaffolding Healed (P21-40) vs Post-Clear (P56-70)
        const sc = state.shData.scaffolding;
        const oScaff = sc.mean_oracle_scaff_bps || 3.0;
        const oNorm = sc.mean_oracle_normal_bps || 6.0;
        const toVal = (pct, oBps) => (usePct ? pct : (pct / 100.0) * oBps);
        const order = ["full_self_healing", "no_s_cell", "no_ewma", "no_staleness_probe", "static_no_healing"];
        const shortLbl = {
          full_self_healing: "Full System",
          no_s_cell: "No S_cell",
          no_ewma: "No EWMA",
          no_staleness_probe: "No Probe",
          static_no_healing: "Static Map",
        };
        const groups = order.map((k) => {
          const sm = sc.summaries[k];
          return {
            key: k,
            name: shortLbl[k] || k,
            scaffVal: toVal(sm.phase2_healed_scaff.all_pct, oScaff),
            scaffPil: sm.phase2_healed_scaff.pilot_pct,
            clearVal: toVal(sm.phase3_recovered.all_pct, oNorm),
            clearPil: sm.phase3_recovered.pilot_pct,
          };
        });
        if (!usePct) {
          maxVal = Math.max(oNorm * 1.1, ...groups.flatMap((g) => [g.scaffVal, g.clearVal]), 1.0);
        }

        const padL = 56, padR = 14, padT = 26, padB = 56;
        const plotW = w - padL - padR, plotH = h - padT - padB;
        chartCtx.save();
        chartCtx.translate(13, padT + plotH / 2);
        chartCtx.rotate(-Math.PI / 2);
        chartCtx.fillStyle = mutedCol;
        chartCtx.font = "600 10.5px -apple-system, sans-serif";
        chartCtx.textAlign = "center";
        chartCtx.textBaseline = "middle";
        chartCtx.fillText(usePct ? "Net Throughput" : "Net Throughput · bps/Hz", 0, 0);
        chartCtx.restore();

        // Compact top legend for the two phase bars
        chartCtx.save();
        chartCtx.font = "600 10px -apple-system, sans-serif";
        chartCtx.textBaseline = "middle";
        const [sp0, sp1] = sc.scaffolding_passes;
        const pItems = [
          [pal.scaffBar, `Scaffolding · P${sp0 + 10}–${sp1}`],
          [pal.clearBar, `Post-Clear · P${sp1 + 16}–70`],
        ];
        let plx = padL;
        pItems.forEach(([c, t]) => {
          chartCtx.fillStyle = c;
          chartCtx.fillRect(plx, 7, 9, 9);
          chartCtx.fillStyle = mutedCol;
          chartCtx.textAlign = "left";
          chartCtx.fillText(t, plx + 13, 11.5);
          plx += chartCtx.measureText(t).width + 26;
        });
        chartCtx.restore();

        chartCtx.font = "11px -apple-system, sans-serif";
        chartCtx.textAlign = "right";
        chartCtx.textBaseline = "middle";
        for (let i = 0; i <= 5; i++) {
          const v = (maxVal * i) / 5;
          const y = padT + plotH - (v / maxVal) * plotH;
          chartCtx.strokeStyle = gridCol;
          chartCtx.beginPath(); chartCtx.moveTo(padL, y); chartCtx.lineTo(w - padR, y); chartCtx.stroke();
          chartCtx.fillStyle = mutedCol;
          chartCtx.fillText(usePct ? `${Math.round(v)}%` : v.toFixed(1), padL - 6, y);
        }

        const slotW = plotW / groups.length;
        const barW = Math.min(34, slotW * 0.34);
        const gap = Math.max(3, barW * 0.14);
        groups.forEach((g, i) => {
          const gcx = padL + slotW * (i + 0.5);
          const isBest = g.key === "full_self_healing";
          const pairs = [
            [gcx - barW / 2 - gap / 2, g.scaffVal, g.scaffPil, pal.scaffBar],
            [gcx + barW / 2 + gap / 2, g.clearVal, g.clearPil, pal.clearBar],
          ];
          pairs.forEach(([cx, val, pil, col]) => {
            const bh = Math.max(0, (Math.min(maxVal, val) / maxVal) * plotH);
            const bx = cx - barW / 2, by = padT + plotH - bh;
            chartCtx.fillStyle = col;
            chartCtx.fillRect(bx, by, barW, bh);
            if (isBest) {
              chartCtx.strokeStyle = textCol;
              chartCtx.lineWidth = 1.5;
              chartCtx.strokeRect(bx, by, barW, bh);
            }
            chartCtx.fillStyle = textCol;
            chartCtx.font = `${isBest ? "700" : "600"} 9.5px -apple-system, sans-serif`;
            chartCtx.textAlign = "center";
            chartCtx.textBaseline = "bottom";
            chartCtx.fillText(usePct ? `${val.toFixed(1)}%` : `${val.toFixed(2)}`, cx, by - 3);
            if (bh >= 20) {
              chartCtx.fillStyle = "rgba(255,255,255,0.94)";
              chartCtx.font = "600 8.5px -apple-system, sans-serif";
              chartCtx.textBaseline = "top";
              chartCtx.fillText(`${pil.toFixed(0)}%p`, cx, by + 4);
            }
          });
          chartCtx.fillStyle = isBest ? textCol : mutedCol;
          chartCtx.font = `${isBest ? "700 " : ""}10px -apple-system, sans-serif`;
          chartCtx.textAlign = "center";
          chartCtx.textBaseline = "top";
          chartCtx.fillText(isBest ? `${g.name} ★` : g.name, gcx, padT + plotH + 8);
        });
        chartCtx.restore();
        return;
      }

      const padL = 56, padR = 14, padT = 20, padB = 58;
      const plotW = w - padL - padR, plotH = h - padT - padB;
      // Rotated Y-axis label
      chartCtx.save();
      chartCtx.translate(13, padT + plotH / 2);
      chartCtx.rotate(-Math.PI / 2);
      chartCtx.fillStyle = mutedCol;
      chartCtx.font = "600 10.5px -apple-system, sans-serif";
      chartCtx.textAlign = "center";
      chartCtx.textBaseline = "middle";
      chartCtx.fillText(usePct ? "Net Throughput" : "Net Throughput · bps/Hz", 0, 0);
      chartCtx.restore();
      chartCtx.font = "11px -apple-system, sans-serif";
      chartCtx.textAlign = "right";
      chartCtx.textBaseline = "middle";
      for (let i = 0; i <= 5; i++) {
        const v = (maxVal * i) / 5;
        const y = padT + plotH - (v / maxVal) * plotH;
        chartCtx.strokeStyle = gridCol;
        chartCtx.beginPath(); chartCtx.moveTo(padL, y); chartCtx.lineTo(w - padR, y); chartCtx.stroke();
        chartCtx.fillStyle = mutedCol;
        chartCtx.fillText(usePct ? `${Math.round(v)}%` : v.toFixed(1), padL - 6, y);
      }
      const slotW = plotW / entries.length;
      const barW = Math.min(62, slotW * 0.56);
      entries.forEach(([name, val, col, pilPct], i) => {
        const cx = padL + slotW * (i + 0.5);
        const bh = Math.max(0, (Math.min(maxVal, val) / maxVal) * plotH);
        const bx = cx - barW / 2, by = padT + plotH - bh;
        chartCtx.fillStyle = col;
        chartCtx.fillRect(bx, by, barW, bh);
        if (name === chosenName) {
          chartCtx.strokeStyle = textCol;
          chartCtx.lineWidth = 1.8;
          chartCtx.strokeRect(bx, by, barW, bh);
        }
        chartCtx.fillStyle = textCol;
        chartCtx.font = "700 11px -apple-system, sans-serif";
        chartCtx.textAlign = "center";
        chartCtx.textBaseline = "bottom";
        chartCtx.fillText(usePct ? `${val.toFixed(1)}%` : `${val.toFixed(2)}`, cx, by - 4);
        if (pilPct !== undefined && bh >= 22) {
          chartCtx.fillStyle = "rgba(255,255,255,0.92)";
          chartCtx.font = "600 9.5px -apple-system, sans-serif";
          chartCtx.textBaseline = "top";
          chartCtx.fillText(`${pilPct.toFixed(0)}%p`, cx, by + 5);
        }
        chartCtx.fillStyle = name === chosenName ? textCol : mutedCol;
        chartCtx.font = `${name === chosenName ? "700 " : ""}9.5px -apple-system, sans-serif`;
        chartCtx.textBaseline = "top";
        wrapLabel(name, Math.max(9, Math.floor(slotW / 5.8))).slice(0, 3).forEach((ln, li) => {
          chartCtx.fillText(ln, cx, padT + plotH + 6 + li * 11.5);
        });
      });
      chartCtx.restore();
      return;
    }

    // Dual-axis Healing Curve (both Unseen Street & Scaffolding show right-axis Pilot Rate!)
    const padL = 56, padR = 58, padT = 22, padB = 52;
    const plotW = w - padL - padR, plotH = h - padT - padB;
    const yMin = isUnseen ? 20 : 58, yMax = 100;
    const yOf = (v) => padT + plotH - ((Math.max(yMin, Math.min(yMax, v)) - yMin) / (yMax - yMin)) * plotH;

    state.shLegendBoxes = [];
    // Rotated Left Y-axis label
    chartCtx.save();
    chartCtx.translate(13, padT + plotH / 2);
    chartCtx.rotate(-Math.PI / 2);
    chartCtx.fillStyle = mutedCol;
    chartCtx.font = "600 10.5px -apple-system, sans-serif";
    chartCtx.textAlign = "center";
    chartCtx.textBaseline = "middle";
    chartCtx.fillText("Net Throughput", 0, 0);
    chartCtx.restore();

    // Horizontal gridlines
    chartCtx.font = "10.5px -apple-system, sans-serif";
    chartCtx.textAlign = "right";
    chartCtx.textBaseline = "middle";
    for (let v = yMin; v <= yMax; v += 20) {
      const y = yOf(v);
      chartCtx.strokeStyle = gridCol;
      chartCtx.lineWidth = 1;
      chartCtx.beginPath(); chartCtx.moveTo(padL, y); chartCtx.lineTo(padL + plotW, y); chartCtx.stroke();
      chartCtx.fillStyle = mutedCol;
      chartCtx.fillText(`${v}%`, padL - 6, y);
    }

    if (isUnseen) {
      const passes = state.shData.unseen_street.passes;
      const xOf = (p) => padL + (p / Math.max(1, passes.length - 1)) * plotW;

      // 3 AM Nightly Retrain vertical markers
      passes.forEach((ps) => {
        if (!ps.retrain) return;
        const rx = xOf(ps.p);
        chartCtx.save();
        chartCtx.strokeStyle = "rgba(79, 70, 229, 0.35)";
        chartCtx.setLineDash([4, 3]);
        chartCtx.beginPath(); chartCtx.moveTo(rx, padT); chartCtx.lineTo(rx, padT + plotH); chartCtx.stroke();
        chartCtx.fillStyle = "#4f46e5";
        chartCtx.font = "600 9.5px -apple-system, sans-serif";
        chartCtx.textAlign = "center";
        chartCtx.textBaseline = "bottom";
        chartCtx.fillText(`3 AM · D${ps.day}`, rx, padT - 3);
        chartCtx.restore();
      });

      // Always-RP100 dashed baseline
      const rpY = yOf(state.shData.unseen_street.baselines.always_rp100_traffic_all);
      chartCtx.save();
      chartCtx.strokeStyle = "#94a3b8";
      chartCtx.setLineDash([5, 4]);
      chartCtx.globalAlpha = state.shHoverSeries ? 0.35 : 0.9;
      chartCtx.beginPath(); chartCtx.moveTo(padL, rpY); chartCtx.lineTo(padL + plotW, rpY); chartCtx.stroke();
      chartCtx.restore();

      const hov = state.shHoverSeries;
      const yPil = (pct) => padT + plotH - (Math.max(0, Math.min(100, pct)) / 100) * plotH;
      const drawSeries = (key, vals, col, lw, dash, yFn, dotIndices) => {
        const active = !hov || hov === key;
        const boost = hov === key;
        chartCtx.save();
        chartCtx.strokeStyle = col;
        chartCtx.lineWidth = boost ? lw + 1.6 : lw;
        chartCtx.globalAlpha = active ? 1.0 : 0.18;
        chartCtx.setLineDash(dash);
        chartCtx.beginPath();
        vals.forEach((v, idx) => {
          const x = xOf(idx), y = yFn(v);
          if (idx === 0) chartCtx.moveTo(x, y); else chartCtx.lineTo(x, y);
        });
        chartCtx.stroke();
        chartCtx.setLineDash([]);
        chartCtx.fillStyle = col;
        dotIndices.forEach((idx) => {
          const x = xOf(idx), y = yFn(vals[idx]);
          chartCtx.beginPath();
          chartCtx.arc(x, y, boost ? 3.5 : 2.5, 0, Math.PI * 2);
          chartCtx.fill();
        });
        chartCtx.restore();
      };

      const allIdx = passes.map((_, i) => i);
      const retrainIdx = passes.filter((ps) => ps.p === 0 || ps.retrain).map((ps) => ps.p);
      drawSeries("old_sf", passes.map((ps) => ps.mapped_sf_pct), pal.oldSf, 1.8, [], yOf, retrainIdx);
      drawSeries("live_se", passes.map((ps) => ps.all_pct), pal.liveSe, 2.3, [], yOf, allIdx);
      drawSeries("exam_rm", passes.map((ps) => ps.exam_hyb_pct), pal.examRm, 2.2, [5, 3], yOf, retrainIdx);
      drawSeries("pilots", passes.map((ps) => ps.pilot_pct), pal.pilot, 1.8, [4, 3], yPil, allIdx);

      // Right axis ticks (Pilot Rate — clean, no heavy vertical spine)
      chartCtx.save();
      chartCtx.fillStyle = pal.pilotTxt;
      chartCtx.globalAlpha = !hov || hov === "pilots" ? 1.0 : 0.35;
      chartCtx.font = "10.5px -apple-system, sans-serif";
      chartCtx.textAlign = "left";
      chartCtx.textBaseline = "middle";
      for (const pv of [0, 25, 50, 75, 100]) {
        const py = yPil(pv);
        chartCtx.fillText(`${pv}%`, padL + plotW + 6, py);
      }
      chartCtx.translate(w - 10, padT + plotH / 2);
      chartCtx.rotate(Math.PI / 2);
      chartCtx.font = "600 10.5px -apple-system, sans-serif";
      chartCtx.textAlign = "center";
      chartCtx.textBaseline = "middle";
      chartCtx.fillText("Pilot Rate", 0, 0);
      chartCtx.restore();

      // Synced live highlight dots on Live SE (blue), Healed RM (indigo) & Pilot Rate (orange)
      const cx = xOf(state.idx);
      const curSnap = passes[Math.min(state.idx, passes.length - 1)];
      chartCtx.save();
      if (curSnap) {
        const rightSide = state.idx > passes.length * 0.72;
        const dxLbl = rightSide ? -6 : 6;
        for (const [k, yy, col, txt, below] of [
          ["live_se", yOf(curSnap.all_pct), pal.liveSe, `${curSnap.all_pct.toFixed(1)}%`, false],
          ["exam_rm", yOf(curSnap.exam_hyb_pct), pal.examRm, `${curSnap.exam_hyb_pct.toFixed(1)}%`, true],
          ["pilots", yPil(curSnap.pilot_pct), pal.pilotTxt, `${curSnap.pilot_pct.toFixed(1)}%`, curSnap.pilot_pct > 90],
        ]) {
          chartCtx.globalAlpha = !hov || hov === k ? 1.0 : 0.2;
          chartCtx.beginPath();
          chartCtx.arc(cx, yy, 4.8, 0, Math.PI * 2);
          chartCtx.fillStyle = col;
          chartCtx.fill();
          chartCtx.strokeStyle = "#ffffff";
          chartCtx.lineWidth = 1.5;
          chartCtx.stroke();
          chartCtx.fillStyle = col;
          chartCtx.font = "700 9.5px -apple-system, sans-serif";
          chartCtx.textAlign = rightSide ? "right" : "left";
          chartCtx.textBaseline = below ? "top" : "bottom";
          chartCtx.fillText(txt, cx + dxLbl, below ? yy + 6 : yy - 5);
        }
      }
      chartCtx.restore();

      // X ticks + X-axis label
      chartCtx.fillStyle = mutedCol;
      chartCtx.textAlign = "center";
      chartCtx.textBaseline = "top";
      for (const p of [0, 2, 5, 10, 15, 20]) {
        chartCtx.fillText(`P${p}`, xOf(p), padT + plotH + 5);
      }
      chartCtx.font = "600 10px -apple-system, sans-serif";
      chartCtx.fillText("Cars Passed Along Street", padL + plotW / 2, padT + plotH + 19);

      // Interactive hoverable inline legend along bottom
      chartCtx.font = "600 9.5px -apple-system, sans-serif";
      const items = [
        ["old_sf", pal.oldSf, "Old SF"],
        ["live_se", pal.liveSe, "Live SE"],
        ["exam_rm", pal.examRm, "Healed RM"],
        ["pilots", pal.pilot, "Pilot Rate"],
      ];
      let lx = padL;
      items.forEach(([key, col, txt]) => {
        const tw = chartCtx.measureText(txt).width;
        const itemW = tw + 15;
        const isHov = hov === key;
        chartCtx.save();
        if (isHov) {
          chartCtx.fillStyle = col + "22";
          chartCtx.fillRect(lx - 3, h - 16, itemW + 2, 14);
        }
        chartCtx.globalAlpha = !hov || isHov ? 1.0 : 0.4;
        chartCtx.fillStyle = col;
        chartCtx.fillRect(lx, h - 13, 8, 8);
        chartCtx.fillStyle = isHov ? textCol : mutedCol;
        chartCtx.textAlign = "left";
        chartCtx.textBaseline = "middle";
        chartCtx.fillText(txt, lx + 11, h - 9);
        chartCtx.restore();
        state.shLegendBoxes.push({ key, x0: lx - 6, x1: lx + itemW + 6, y0: h - 22, y1: h + 2 });
        lx += tw + 20;
      });
    } else {
      // Scaffolding & Post-Clear Recovery curves for all ablations
      const sc = state.shData.scaffolding;
      const nP = sc.curves.full_self_healing.length;
      const xOf = (i) => padL + (i / Math.max(1, nP - 1)) * plotW;

      // Shaded scaffolding phase (read dynamically from scaffolding_passes)
      const [sp0, sp1] = sc.scaffolding_passes;
      const sx0 = xOf(sp0 - 1);
      const sx1 = xOf(sp1 - 1);
      chartCtx.fillStyle = pal.scaffShade;
      chartCtx.fillRect(sx0, padT, sx1 - sx0, plotH);
      chartCtx.fillStyle = pal.scaffBar;
      chartCtx.font = "600 9.5px -apple-system, sans-serif";
      chartCtx.textAlign = "center";
      chartCtx.textBaseline = "bottom";
      chartCtx.fillText(`Scaffolding Blocked · P${sp0}–${sp1}`, (sx0 + sx1) / 2, padT - 3);

      const hov = state.shHoverSeries;
      const yPil = (pct) => padT + plotH - (Math.max(0, Math.min(100, pct)) / 100) * plotH;
      const specs = [
        ["static_no_healing", pal.stat, 1.3, [2, 3]],
        ["no_s_cell", pal.noScell, 1.5, [4, 2, 1, 2]],
        ["no_ewma", pal.noEwma, 1.5, [5, 3]],
        ["no_staleness_probe", pal.noProbe, 1.9, [5, 3]],
        ["full_self_healing", pal.full, 2.4, []],
      ];

      // Active system's Pilot Rate curve (shown when a System is selected OR when hovering a key/pill)
      const activeVar = (hov && sc.curves[hov]) ? hov : (state.shVariant || (hov === "pilots" ? "full_self_healing" : null));
      const selArr = activeVar ? sc.curves[activeVar] : null;
      if (selArr && selArr.length) {
        const pilActive = !hov || hov === "pilots" || hov === activeVar;
        chartCtx.save();
        chartCtx.beginPath();
        selArr.forEach((row, idx) => {
          const x = xOf(idx), y = yPil(row[4]);
          if (idx === 0) chartCtx.moveTo(x, y); else chartCtx.lineTo(x, y);
        });
        chartCtx.lineTo(xOf(selArr.length - 1), padT + plotH);
        chartCtx.lineTo(xOf(0), padT + plotH);
        chartCtx.closePath();
        chartCtx.fillStyle = pal.pilotFill;
        chartCtx.globalAlpha = pilActive ? 1.0 : 0.15;
        chartCtx.fill();

        chartCtx.strokeStyle = pal.pilotTxt;
        chartCtx.lineWidth = hov === "pilots" ? 2.4 : 1.5;
        chartCtx.globalAlpha = pilActive ? 0.9 : 0.18;
        chartCtx.setLineDash([4, 3]);
        chartCtx.beginPath();
        selArr.forEach((row, idx) => {
          const x = xOf(idx), y = yPil(row[4]);
          if (idx === 0) chartCtx.moveTo(x, y); else chartCtx.lineTo(x, y);
        });
        chartCtx.stroke();
        chartCtx.restore();
      }

      // Right axis ticks (Pilot Rate)
      chartCtx.save();
      chartCtx.fillStyle = pal.pilotTxt;
      chartCtx.globalAlpha = selArr ? ((!hov || hov === "pilots" || Boolean(sc.curves[hov])) ? 1.0 : 0.35) : 0.25;
      chartCtx.font = "10.5px -apple-system, sans-serif";
      chartCtx.textAlign = "left";
      chartCtx.textBaseline = "middle";
      for (const pv of [0, 25, 50, 75, 100]) {
        chartCtx.fillText(`${pv}%`, padL + plotW + 6, yPil(pv));
      }
      chartCtx.translate(w - 10, padT + plotH / 2);
      chartCtx.rotate(Math.PI / 2);
      chartCtx.font = "600 10.5px -apple-system, sans-serif";
      chartCtx.textAlign = "center";
      chartCtx.textBaseline = "middle";
      chartCtx.fillText("Pilot Rate", 0, 0);
      chartCtx.restore();

      specs.forEach(([k, col, lw, dash]) => {
        const arr = sc.curves[k];
        const isSel = k === state.shVariant;
        const isHov = hov === k;
        chartCtx.save();
        chartCtx.strokeStyle = col;
        if (hov) {
          chartCtx.lineWidth = isHov ? 2.8 : 1.3;
          chartCtx.globalAlpha = isHov ? 1.0 : 0.18;
        } else if (state.shVariant === null) {
          chartCtx.lineWidth = 1.95;
          chartCtx.globalAlpha = 0.90;
        } else {
          chartCtx.lineWidth = isSel ? 2.6 : 1.35;
          chartCtx.globalAlpha = isSel ? 1.0 : 0.38;
        }
        chartCtx.setLineDash(dash);
        chartCtx.beginPath();
        arr.forEach((row, idx) => {
          const x = xOf(idx), y = yOf(row[1]);
          if (idx === 0) chartCtx.moveTo(x, y); else chartCtx.lineTo(x, y);
        });
        chartCtx.stroke();
        chartCtx.restore();
      });

      // Live highlight dots on active ablation's SE & Pilot Rate
      if (selArr && selArr.length) {
        const idxClamped = Math.min(state.idx, selArr.length - 1);
        const cx = xOf(idxClamped);
        const cy = yOf(selArr[idxClamped][1]);
        const py = yPil(selArr[idxClamped][4]);
        const selSpec = specs.find(([k]) => k === activeVar);
        const selCol = selSpec ? selSpec[1] : pal.full;
        const rightSide = idxClamped > selArr.length * 0.78;
        const dxLbl = rightSide ? -6 : 6;
        chartCtx.save();
        for (const [k, yy, col, txt, below] of [
          [activeVar, cy, selCol, `${selArr[idxClamped][1].toFixed(1)}%`, false],
          ["pilots", py, pal.pilotTxt, `${selArr[idxClamped][4].toFixed(0)}%p`, selArr[idxClamped][4] > 88],
        ]) {
          chartCtx.globalAlpha = !hov || hov === k || hov === activeVar ? 1.0 : 0.2;
          chartCtx.beginPath();
          chartCtx.arc(cx, yy, 4.6, 0, Math.PI * 2);
          chartCtx.fillStyle = col;
          chartCtx.fill();
          chartCtx.strokeStyle = "#ffffff";
          chartCtx.lineWidth = 1.5;
          chartCtx.stroke();
          chartCtx.fillStyle = col;
          chartCtx.font = "700 9.5px -apple-system, sans-serif";
          chartCtx.textAlign = rightSide ? "right" : "left";
          chartCtx.textBaseline = below ? "top" : "bottom";
          chartCtx.fillText(txt, cx + dxLbl, below ? yy + 6 : yy - 5);
        }
        chartCtx.restore();
      }

      chartCtx.fillStyle = mutedCol;
      chartCtx.textAlign = "center";
      chartCtx.textBaseline = "top";
      for (const p of [1, 10, 20, 30, 40, 55, 70]) {
        chartCtx.fillText(`P${p}`, xOf(p - 1), padT + plotH + 5);
      }
      chartCtx.font = "600 10px -apple-system, sans-serif";
      chartCtx.fillText("Cars Passed Along Street", padL + plotW / 2, padT + plotH + 19);

      chartCtx.font = "600 9px -apple-system, sans-serif";
      const items = [
        ["full_self_healing", pal.full, "Full"],
        ["no_s_cell", pal.noScell, "No S_cell"],
        ["no_ewma", pal.noEwma, "No EWMA"],
        ["no_staleness_probe", pal.noProbe, "No Probe"],
        ["static_no_healing", pal.stat, "Static"],
        ["pilots", pal.pilotTxt, "Pilot Rate"],
      ];
      let lx = padL;
      items.forEach(([key, col, txt]) => {
        const tw = chartCtx.measureText(txt).width;
        const itemW = tw + 15;
        const isHov = hov === key;
        chartCtx.save();
        if (isHov) {
          chartCtx.fillStyle = col + "22";
          chartCtx.fillRect(lx - 3, h - 16, itemW + 2, 14);
        }
        chartCtx.globalAlpha = !hov || isHov ? 1.0 : 0.4;
        chartCtx.fillStyle = col;
        chartCtx.fillRect(lx, h - 13, 8, 8);
        chartCtx.fillStyle = isHov ? textCol : mutedCol;
        chartCtx.textAlign = "left";
        chartCtx.textBaseline = "middle";
        chartCtx.fillText(txt, lx + 11, h - 9);
        chartCtx.restore();
        state.shLegendBoxes.push({ key, x0: lx - 6, x1: lx + itemW + 6, y0: h - 22, y1: h + 2 });
        lx += tw + 18;
      });
    }
    chartCtx.restore();
  }

  // ---- Rendering: Bar Chart (No Oracle column, no 100% dashed line in % mode) ----
  function renderChart() {
    if (isSelfHealingTab()) {
      renderSelfHealingChart();
      return;
    }
    const dpr = window.devicePixelRatio || 1;
    const rect = chartCanvas.getBoundingClientRect();
    const w = Math.floor(rect.width);
    const h = Math.floor(rect.height);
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

    const narrow = w < 420;
    const padL = narrow ? 38 : 48, padR = narrow ? 8 : 14, padT = 20, padB = narrow ? 54 : 60;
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

    const chosenName = activeChosenModel();
    // Show only colour-key items that actually exist in the current chart
    const colorKey = document.querySelector(".color-key");
    if (colorKey) {
      const used = new Set();
      entries.forEach(([name]) => {
        const u = name.toUpperCase();
        if (name === chosenName || u.includes("MGAP") || u.includes("TRIGGER")) used.add("c-mgap");
        else if (u.includes("STALE") || u.includes("BASELINE")) used.add("c-stale");
        else if (u.includes("PILOT") || u.includes("RP") || u.includes("INT") || u.includes("SVM")) used.add("c-pilot");
        else if (!u.includes("GBM") || u.includes("HYBRID")) used.add("c-map");
      });
      colorKey.querySelectorAll(".key-item").forEach((el) => {
        const dot = el.querySelector(".dot");
        const cls = ["c-stale", "c-map", "c-mgap", "c-pilot"].find((c) => dot && dot.classList.contains(c));
        el.classList.toggle("hidden", Boolean(cls && !used.has(cls)));
      });
    }
    entries.forEach(([name], i) => {
      const v = vals[i];
      const isChosen = name === chosenName;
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
      const valPx = narrow ? 9.5 : (isChosen ? 12 : 11.5);
      chartCtx.font = `${isChosen ? "700" : "600"} ${valPx}px -apple-system, sans-serif`;
      chartCtx.textAlign = "center";
      chartCtx.textBaseline = "bottom";
      chartCtx.fillText(usePct ? `${v.toFixed(1)}%` : v.toFixed(2), cx, by - 4);

      // Clean wrapped x-axis label perfectly centred under bar (bold + ★ for chosen model)
      chartCtx.fillStyle = isChosen ? textCol : mutedCol;
      const smallLbl = entries.length >= 5 || narrow;
      const lblPx = narrow ? 8.8 : (smallLbl ? 10 : 11);
      chartCtx.font = `${isChosen ? "700 " : ""}${lblPx}px -apple-system, sans-serif`;
      chartCtx.textBaseline = "top";
      const displayName = isChosen ? `${name} ★` : name;
      const lines = wrapLabel(displayName, Math.max(7, Math.floor(slotW / (narrow ? 5.1 : (smallLbl ? 5.8 : 6.4)))));
      lines.slice(0, 3).forEach((line, li) => {
        chartCtx.fillText(line, cx, padT + plotH + 6 + li * (narrow ? 10.5 : (smallLbl ? 12 : 14)));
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

  function renderKpiStrip() {
    const strip = $("kpi-strip");
    if (!state.matches.length) { strip.classList.add("hidden"); return; }
    const keys = Object.keys(state.matches[0].rates);
    const chosen = activeChosenModel() || keys[keys.length - 1];
    const hasTrg = state.matches.some((m) => m.trg !== undefined);
    const pills = [];

    if (hasTrg) {
      const pPct = (100 * state.matches.filter((m) => m.trg).length) / state.matches.length;
      pills.push(`MGAP Pilots: <strong>${pPct.toFixed(1)}%</strong> (${(100 - pPct).toFixed(0)}% saved)`);
    }

    // Compute Outage (<1 bps/Hz) & p10 worst-case tail on usable links (Oracle >= 2.0 bps/Hz)
    const usable = state.matches.filter((m) => m.ref >= 2.0);
    if (usable.length >= 5) {
      const vals = usable.map((m) => m.rates[chosen] ?? 0).sort((a, b) => a - b);
      const outPct = (100 * vals.filter((v) => v < 1.0).length) / vals.length;
      const p10 = vals[Math.floor(0.10 * (vals.length - 1))];
      pills.push(`Outage (&lt;1 bps/Hz): <strong>${outPct.toFixed(1)}%</strong>`);
      pills.push(`p10 Tail (${chosen}): <strong>${p10.toFixed(2)} bps/Hz</strong>`);
    }

    const losPct = (100 * state.matches.filter((m) => m.los).length) / state.matches.length;
    pills.push(`LoS share: <strong>${losPct.toFixed(0)}%</strong>`);

    strip.innerHTML = pills.map((html) => `<span class="kpi-pill">${html}</span>`).join("");
    strip.classList.remove("hidden");
  }

  // ---- Header & Badge Updates ----
  function renderMeta() {
    if (isSelfHealingTab()) {
      renderSelfHealingMeta();
      return;
    }
    const exp = currentExp();
    const f = currentFrame();
    const cityTag = state.city === "munich" ? " · Munich" : "";
    const bandTag = (state.city === "sf" && exp.frames_28ghz) ? ` (${state.band} GHz)` : "";
    const upaTag = (state.city === "sf" && state.band === "28" && exp.frames_28ghz_upa)
      ? ` · ${state.upaArray === "1x32" ? "1×32 ULA" : `${state.upaArray.replace("x", "×")} UPA${state.upaGps === "gps2m" ? " · 2 m GPS" : ""}`}`
      : "";
    $("chart-title").textContent = exp.title + cityTag + bandTag + upaTag;
    const hdrSub = $("header-sub");
    if (hdrSub) {
      hdrSub.textContent = (state.city === "sf" && state.band === "28" && exp.frames_28ghz_upa && state.upaArray !== "1x32")
        ? `28 GHz FR2 · ${state.upaArray.replace("x", "×")} 2D UPA · Sionna RT 2.2.0`
        : "3.5 GHz / 28 GHz · 32-element ULA · Sionna RT 2.2.0";
    }
    if (!f) {
      $("map-title").textContent = "No matching samples";
      $("map-sub").textContent = "Try switching Visibility to All";
      $("chart-sub").textContent = "";
      elBadge.classList.add("hidden");
      $("kpi-strip").classList.add("hidden");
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
      renderKpiStrip();
    } else {
      $("chart-sub").textContent = `Oracle reference: ${f.ref.toFixed(3)} bps/Hz${f.ref < 0.5 ? " (weak channel)" : ""}`;
      $("kpi-strip").classList.add("hidden");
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

  function renderSelfHealingMeta() {
    const snap = shCurrentSnap();
    const isUnseen = state.shScenario === "unseen";
    const sc = state.shData ? state.shData.scaffolding : null;
    $("chart-title").textContent = isUnseen
      ? "Self-Healing RM · Unseen Vallejo & Powell St · 2 m GPS"
      : `Self-Healing RM · Permanent Scaffolding · ${sc ? (state.shVariant ? sc.variant_meta[state.shVariant] : "All Systems") : ""}`;
    const hdrSub = $("header-sub");
    if (hdrSub) hdrSub.textContent = "3.5 GHz · 1×32 ULA · Two-Timescale 3×3 EWMA + Nightly Fourier RM";
    if (!snap || !state.shData) return;

    const passes = shCurrentPasses();
    const inp = $("input-idx");
    inp.max = passes.length;
    if (document.activeElement !== inp) inp.value = state.idx + 1;
    $("slider-total").textContent = `/ ${passes.length}`;
    $("frame-slider").value = state.idx;
    $("sh-timeline-slider").value = state.idx;
    [...$("sh-timeline-ticks").children].forEach((b) => {
      const hasRange = b.dataset.min !== undefined && b.dataset.max !== undefined;
      const active = hasRange
        ? (state.idx >= Number(b.dataset.min) && state.idx <= Number(b.dataset.max))
        : (Number(b.dataset.idx) === state.idx);
      b.classList.toggle("active", active);
    });

    const strip = $("kpi-strip");
    const cap = $("sh-timeline-caption");
    if (isUnseen) {
      const drvPrev = $("btn-sh-drive-prev");
      const drvBtn = $("btn-sh-drive");
      const drvNext = $("btn-sh-drive-next");
      const drvSpd = $("btn-sh-drive-speed");
      const drvSl = $("sh-drive-slider");
      const drvPct = $("sh-drive-pct");
      const canDrive = snap.p > 0;
      if (drvBtn && drvSl && drvPct) {
        if (drvPrev) drvPrev.disabled = !canDrive;
        drvBtn.disabled = !canDrive;
        drvSl.disabled = !canDrive;
        if (drvNext) drvNext.disabled = !canDrive;
        if (drvSpd) drvSpd.textContent = SH_DRIVE_SPEEDS[state.shDriveSpeedIdx].label;
        drvBtn.textContent = state.shDrivePlaying ? "⏸ Pause" : "▶ Drive";
        drvSl.value = Math.round(state.shDriveT * 100);
        const legTxt = state.shDriveT >= 0.999 ? "100%" : (state.shDriveT <= 0.48 ? `Powell ${Math.round((state.shDriveT / 0.48) * 100)}%` : `Vallejo ${Math.round(((state.shDriveT - 0.48) / 0.52) * 100)}%`);
        drvPct.textContent = canDrive ? legTxt : "Day 0";
      }
      const carWord = snap.p === 1 ? "1 car" : `${snap.p} cars`;
      $("map-title").textContent = `Day ${snap.day} · Pass ${snap.p} / 20 · ${carWord} along street · ${snap.cells.length} cells`;
      $("map-sub").textContent = snap.retrain
        ? `3 AM retrain consolidated ${snap.n_real_cells} real cells into Fourier RM · ✓ validation passed`
        : "Each pass = 1 car driving the full street · Click any 2 m cell to inspect";
      $("chart-sub").textContent = "";
      elBadge.textContent = snap.retrain
        ? `3 AM Retrain · Exam ${snap.exam_hyb_pct.toFixed(1)}%`
        : `Day ${snap.day} · Pilots ${snap.pilot_pct.toFixed(1)}%`;
      elBadge.style.color = snap.retrain ? "#4f46e5" : "#f97316";
      elBadge.style.borderColor = snap.retrain ? "#4f46e5" : "#f97316";
      elBadge.classList.remove("hidden");
      strip.innerHTML = [
        `Live SE: <strong>${snap.all_pct.toFixed(1)}%</strong>`,
        `FS3 Pilots: <strong>${snap.pilot_pct.toFixed(1)}%</strong>`,
        `Healed RM: <strong>${snap.exam_hyb_pct.toFixed(1)}%</strong>`,
        `Old SF: <strong>${snap.mapped_sf_pct.toFixed(2)}%</strong>`,
      ].map((h) => `<span class="kpi-pill">${h}</span>`).join("");
      strip.classList.remove("hidden");

      if (cap) {
        if (snap.p === 0) {
          cap.textContent = "Day 0: Vallejo & Powell St were excluded from initial training — NLoS cells start unmapped.";
        } else if (snap.retrain) {
          const nextTxt = snap.p < 20 ? ` · live from Pass ${snap.p + 1}` : "";
          cap.textContent = `After Pass ${snap.p} (End of Day ${snap.day}): 3 AM retrain consolidated ${snap.n_real_cells} real EWMA cells into Fourier RM · ✓ validation passed${nextTxt}.`;
        } else {
          cap.textContent = `Pass ${snap.p} · Day ${snap.day}: 1 car drives the full street; unmapped patches fire Failsafe 3 while graduated cyan patches serve via 3×3 EWMA.`;
        }
      }
    } else {
      const effVar = shEffectiveVariant();
      const crow = sc.curves[effVar][state.idx];
      const [sp0, sp1] = sc.scaffolding_passes;
      const phase = snap.p < sp0 ? "Phase 1 · Normal" : (snap.p <= sp1 ? "Phase 2 · Scaffolding Blocked" : "Phase 3 · Post-Clear Recovery");
      $("map-title").textContent = `Pass ${snap.p} / ${sc.curves.full_self_healing.length} · ${phase} · ${sc.n_los} LoS + ${sc.n_nlos} NLoS Spots`;
      $("map-sub").textContent = state.shVariant
        ? "Scaffolding blocks only the dominant path on 39 mapped canyon spots · Click any cell to inspect"
        : "Map shows Full System cells · Select any System pill below to inspect its KPIs & pilot curve";
      $("chart-sub").textContent = "";
      if (state.shVariant) {
        elBadge.textContent = snap.is_blocked ? `Scaffolding Active · FS2 ${crow[5].toFixed(1)}%` : `${phase} · SE ${crow[1].toFixed(1)}%`;
        elBadge.style.color = snap.is_blocked ? "#dc2626" : "#2563eb";
        elBadge.style.borderColor = snap.is_blocked ? "#dc2626" : "#2563eb";
        elBadge.classList.remove("hidden");
        const sm = sc.summaries[effVar];
        strip.innerHTML = [
          `Pass ${snap.p} SE: <strong>${crow[1].toFixed(1)}%</strong>`,
          `FS2 Pilots: <strong>${crow[5].toFixed(1)}%</strong>`,
          `Healed Scaff Avg: <strong>${sm.phase2_healed_scaff.all_pct.toFixed(1)}%</strong>`,
          `Post-Clear Avg: <strong>${sm.phase3_recovered.all_pct.toFixed(1)}%</strong>`,
        ].map((h) => `<span class="kpi-pill">${h}</span>`).join("");
        strip.classList.remove("hidden");
      } else {
        elBadge.textContent = phase;
        elBadge.style.color = snap.is_blocked ? "#dc2626" : "#2563eb";
        elBadge.style.borderColor = snap.is_blocked ? "#dc2626" : "#2563eb";
        elBadge.classList.remove("hidden");
        strip.classList.add("hidden");
      }

      if (cap) {
        if (snap.p < sp0) cap.textContent = `Pass ${snap.p} · Normal: All 39 canyon spots operate normally at ~91% Oracle with baseline SNR stored in S_cell.`;
        else if (snap.p <= sp1) cap.textContent = `Pass ${snap.p} · Scaffolding Blocked: Dominant ray blocked — Failsafe 2 fires, EWMA adapts R_cell & S_cell to surviving reflections.`;
        else cap.textContent = `Pass ${snap.p} · Scaffolding Cleared: Original path restored — Failsafe 2 stays quiet, so the Staleness Probe detects the +4.5 dB jump and fast-resets back to the base map.`;
      }
    }
  }

  function renderAll() {
    renderMeta();
    renderMap();
    renderChart();
  }

  // ---- Playback ----
  function stopShDrive() {
    if (state.shDrivePlaying) {
      state.shDrivePlaying = false;
      if (state.shDriveRaf) cancelAnimationFrame(state.shDriveRaf);
      state.shDriveRaf = null;
      const b = $("btn-sh-drive");
      if (b) b.textContent = "▶ Drive";
    }
  }

  function startShDrive() {
    if (!isSelfHealingTab() || state.shScenario !== "unseen" || state.idx <= 0) return;
    stopPlay();
    if (state.shDriveT >= 0.999) state.shDriveT = 0.0;
    state.shDrivePlaying = true;
    state.shDriveLastMs = performance.now();
    const b = $("btn-sh-drive");
    if (b) b.textContent = "⏸ Pause";
    const step = (now) => {
      if (!state.shDrivePlaying) return;
      const dt = Math.min(0.1, (now - state.shDriveLastMs) / 1000);
      state.shDriveLastMs = now;
      const durSec = SH_DRIVE_SPEEDS[state.shDriveSpeedIdx].sec;
      state.shDriveT = Math.min(1.0, state.shDriveT + dt / durSec);
      const sl = $("sh-drive-slider");
      const pct = $("sh-drive-pct");
      if (sl) sl.value = Math.round(state.shDriveT * 100);
      if (pct) {
        pct.textContent = state.shDriveT >= 0.999
          ? "100%"
          : (state.shDriveT <= 0.48 ? `Powell ${Math.round((state.shDriveT / 0.48) * 100)}%` : `Vallejo ${Math.round(((state.shDriveT - 0.48) / 0.52) * 100)}%`);
      }
      renderMap();
      if (state.shDriveT >= 1.0) {
        stopShDrive();
        renderMap();
        return;
      }
      state.shDriveRaf = requestAnimationFrame(step);
    };
    state.shDriveRaf = requestAnimationFrame(step);
  }

  function stopPlay() {
    stopShDrive();
    if (state.playing) {
      state.playing = false;
      clearInterval(state.playTimer);
      state.playTimer = null;
      $("btn-play").textContent = "▶ Play";
    }
  }

  function stepIndex(delta) {
    if (!state.matches.length) return;
    state.shDriveT = 1.0;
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

    $("cb-btn").addEventListener("click", () => {
      const cb = document.body.classList.toggle("cb-mode");
      Object.assign(SH_COLORS, cb ? SH_COLORS_CB : SH_COLORS_STD);
      $("cb-btn").classList.toggle("btn-accent", cb);
      $("cb-btn").textContent = cb ? "CB palette ✓" : "CB palette";
      renderAll();
    });

    $("theme-btn").addEventListener("click", () => {
      const dark = document.body.classList.toggle("dark");
      $("theme-btn").textContent = dark ? "Light mode" : "Dark mode";
      renderAll();
    });

    const openCityMaps = (cityKey) => {
      const sc = state.scenes && state.scenes[cityKey];
      if (!sc || !sc.bs) return;
      const ll = worldToLatLon(sc.bs[0], sc.bs[1], sc);
      if (ll) {
        window.open(`https://www.google.com/maps?q=${ll[0].toFixed(6)},${ll[1].toFixed(6)}`, "_blank", "noopener,noreferrer");
      }
    };
    const setCity = (c) => {
      if (c === "munich" && !currentExp().frames_munich) return;
      state.city = c;
      updateCityAndBandToggles();
      initExperimentControls(true);
    };
    $("btn-city-sf").addEventListener("click", (e) => {
      if (e.metaKey || e.ctrlKey || e.target.closest(".city-map-ico")) {
        e.preventDefault();
        openCityMaps("sf");
        return;
      }
      setCity("sf");
    });
    $("btn-city-munich").addEventListener("click", (e) => {
      if (e.metaKey || e.ctrlKey || e.target.closest(".city-map-ico")) {
        e.preventDefault();
        openCityMaps("munich");
        return;
      }
      setCity("munich");
    });

    const setBand = (b) => {
      if (b === "28" && (state.city !== "sf" || !currentExp().frames_28ghz)) return;
      state.band = b;
      updateCityAndBandToggles();
      initExperimentControls(false);
    };
    $("btn-band-3p5").addEventListener("click", () => setBand("3.5"));
    $("btn-band-28").addEventListener("click", () => setBand("28"));

    $("frame-slider").addEventListener("input", (e) => {
      stopShDrive();
      state.shDriveT = 1.0;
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
      if (isSelfHealingTab()) fitSelfHealingView();
      else fitWholeScene();
      renderMap();
    });
    $("btn-scope-single").addEventListener("click", () => {
      if (isSelfHealingTab()) {
        state.shChartMode = "curve";
        $("btn-scope-single").classList.add("active");
        $("btn-scope-avg").classList.remove("active");
        $("btn-unit-pct").parentElement.classList.add("hidden");
        renderMeta();
        renderChart();
        return;
      }
      state.chartScope = "single";
      $("btn-scope-single").classList.add("active");
      $("btn-scope-avg").classList.remove("active");
      renderMeta();
      renderChart();
    });
    $("btn-scope-avg").addEventListener("click", () => {
      if (isSelfHealingTab()) {
        state.shChartMode = "bars";
        $("btn-scope-avg").classList.add("active");
        $("btn-scope-single").classList.remove("active");
        $("btn-unit-pct").parentElement.classList.remove("hidden");
        renderMeta();
        renderChart();
        return;
      }
      state.chartScope = "avg";
      $("btn-scope-avg").classList.add("active");
      $("btn-scope-single").classList.remove("active");
      renderMeta();
      renderChart();
    });
    $("sh-timeline-slider").addEventListener("input", (e) => {
      stopPlay();
      state.shDriveT = 1.0;
      state.idx = parseInt(e.target.value, 10) || 0;
      $("frame-slider").value = state.idx;
      renderAll();
    });
    const stepShDrive = (delta) => {
      if (!isSelfHealingTab() || state.shScenario !== "unseen" || state.idx <= 0) return;
      stopPlay();
      stopShDrive();
      state.shDriveT = Math.min(1.0, Math.max(0.0, Math.round((state.shDriveT + delta) * 100) / 100));
      const sl = $("sh-drive-slider");
      const pct = $("sh-drive-pct");
      if (sl) sl.value = Math.round(state.shDriveT * 100);
      if (pct) {
        pct.textContent = state.shDriveT >= 0.999
          ? "100%"
          : (state.shDriveT <= 0.48 ? `Powell ${Math.round((state.shDriveT / 0.48) * 100)}%` : `Vallejo ${Math.round(((state.shDriveT - 0.48) / 0.52) * 100)}%`);
      }
      renderMap();
    };
    $("btn-sh-drive-prev").addEventListener("click", () => stepShDrive(-0.02));
    $("btn-sh-drive").addEventListener("click", () => {
      if (state.shDrivePlaying) stopShDrive();
      else startShDrive();
    });
    $("btn-sh-drive-next").addEventListener("click", () => stepShDrive(0.02));
    $("btn-sh-drive-speed").addEventListener("click", () => {
      state.shDriveSpeedIdx = (state.shDriveSpeedIdx + 1) % SH_DRIVE_SPEEDS.length;
      $("btn-sh-drive-speed").textContent = SH_DRIVE_SPEEDS[state.shDriveSpeedIdx].label;
    });
    $("sh-drive-slider").addEventListener("input", (e) => {
      stopShDrive();
      state.shDriveT = (parseInt(e.target.value, 10) || 0) / 100.0;
      const pct = $("sh-drive-pct");
      if (pct) {
        pct.textContent = state.shDriveT >= 0.999
          ? "100%"
          : (state.shDriveT <= 0.48 ? `Powell ${Math.round((state.shDriveT / 0.48) * 100)}%` : `Vallejo ${Math.round(((state.shDriveT - 0.48) / 0.52) * 100)}%`);
      }
      renderMap();
    });

    // Hover over bottom legend keys on Tab 8 Healing Curve -> highlight curve + 1-sentence tooltip
    chartCanvas.addEventListener("mousemove", (e) => {
      if (!isSelfHealingTab() || state.shChartMode !== "curve" || !state.shLegendBoxes.length) {
        if (state.shHoverSeries !== null) {
          state.shHoverSeries = null;
          chartCanvas.style.cursor = "";
          elTooltip.classList.add("hidden");
          renderChart();
        }
        return;
      }
      const rect = chartCanvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      let hit = null;
      let hitBox = null;
      for (const b of state.shLegendBoxes) {
        if (mx >= b.x0 && mx <= b.x1 && my >= b.y0 && my <= b.y1) {
          hit = b.key;
          hitBox = b;
          break;
        }
      }
      chartCanvas.style.cursor = hit ? "pointer" : "";
      if (hit && SH_LEGEND_TIPS[hit]) {
        elTooltip.textContent = SH_LEGEND_TIPS[hit];
        elTooltip.classList.remove("hidden");
        const tw = Math.min(340, elTooltip.offsetWidth || 300);
        const th = elTooltip.offsetHeight || 42;
        const left = Math.min(Math.max(12, rect.left + hitBox.x0), window.innerWidth - tw - 12);
        const top = Math.max(12, rect.top + hitBox.y0 - th - 8);
        elTooltip.style.left = `${left}px`;
        elTooltip.style.top = `${top}px`;
      } else {
        elTooltip.classList.add("hidden");
      }
      if (hit !== state.shHoverSeries) {
        state.shHoverSeries = hit;
        renderChart();
      }
    });
    chartCanvas.addEventListener("mouseleave", () => {
      if (state.shHoverSeries !== null) {
        state.shHoverSeries = null;
        chartCanvas.style.cursor = "";
        elTooltip.classList.add("hidden");
        renderChart();
      }
    });
    $("chk-sh-hits").addEventListener("change", (e) => { state.shShowHits = e.target.checked; renderMap(); });
    $("chk-sh-exam").addEventListener("change", (e) => { state.shShowExam = e.target.checked; renderMap(); });
    $("chk-sh-stencil").addEventListener("change", (e) => { state.shShowStencil = e.target.checked; renderMap(); });
    $("chk-sh-beam").addEventListener("change", (e) => { state.shShowBeam = e.target.checked; renderMap(); });
    $("btn-random").addEventListener("click", () => {
      if (isSelfHealingTab()) {
        const snap = shCurrentSnap();
        if (snap && snap.cells.length) {
          const c = snap.cells[Math.floor(Math.random() * snap.cells.length)];
          state.shSelectedKey = `${c[0]},${c[1]}`;
          renderMap();
        }
        return;
      }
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
    $("chk-rays").addEventListener("change", (e) => { state.showRays = e.target.checked; renderMap(); });
    $("ray-count").addEventListener("input", (e) => {
      state.rayCount = parseInt(e.target.value, 10) || 3;
      $("ray-count-lbl").textContent = `Top ${state.rayCount}`;
      renderMap();
    });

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

    // Map click-and-drag pan + scroll-wheel zoom + clean hover coordinates + Tab 8 cell click
    function pickSelfHealingCellAt(clientX, clientY) {
      if (!isSelfHealingTab()) return;
      const snap = shCurrentSnap();
      if (!snap || !snap.cells.length) return;
      const cs = state.shScenario === "unseen" ? state.shData.unseen_street.cell_size_m : state.shData.scaffolding.cell_size_m;
      const rect = mapCanvas.getBoundingClientRect();
      const [wx, wy] = screenToWorld(clientX - rect.left, clientY - rect.top, rect.width, rect.height);
      let best = null, bestD = (4.5) ** 2; // 4.5 m forgiving tap/click radius
      for (const c of snap.cells) {
        const cx = (c[0] + 0.5) * cs, cy = (c[1] + 0.5) * cs;
        const d2 = (wx - cx) ** 2 + (wy - cy) ** 2;
        if (d2 < bestD) { bestD = d2; best = c; }
      }
      if (best) {
        state.shSelectedKey = `${best[0]},${best[1]}`;
        renderMap();
      }
    }

    mapStage.addEventListener("mousedown", (e) => {
      if (e.button !== 0 || e.target !== mapCanvas) return;
      state.dragging = true;
      state.dragMoved = false;
      state.dragStart = { x: e.clientX, y: e.clientY, cx: state.view.cx, cy: state.view.cy };
      mapStage.classList.add("dragging");
    });

    window.addEventListener("mousemove", (e) => {
      if (state.dragging && state.dragStart) {
        if (Math.hypot(e.clientX - state.dragStart.x, e.clientY - state.dragStart.y) > 4) {
          state.dragMoved = true;
        }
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
        const ll = worldToLatLon(wx, wy);
        const gpsStr = ll ? ` · ${ll[0].toFixed(5)}, ${ll[1].toFixed(5)}` : "";
        elCoords.textContent = `x = ${wx.toFixed(1)} m, y = ${wy.toFixed(1)} m${gpsStr} · ${kind}`;
      }
    });

    window.addEventListener("mouseup", (e) => {
      if (state.dragging && !state.dragMoved && e.target === mapCanvas) {
        pickSelfHealingCellAt(e.clientX, e.clientY);
      }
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

    // Touch pan (1 finger), pinch-to-zoom (2 fingers), and double-tap reset for mobile viewers
    let touchMode = null;
    let touchPan = null;
    let pinchStart = null;
    let lastTapMs = 0;

    const touchDist = (t0, t1) => Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
    const touchMid = (t0, t1, rect) => [(t0.clientX + t1.clientX) / 2 - rect.left, (t0.clientY + t1.clientY) / 2 - rect.top];

    mapCanvas.addEventListener("touchstart", (e) => {
      if (e.touches.length === 1) {
        const now = Date.now();
        if (now - lastTapMs < 300) {
          e.preventDefault();
          if (isSelfHealingTab()) fitSelfHealingView();
          else fitWholeScene();
          renderMap();
          lastTapMs = 0;
          touchMode = null;
          return;
        }
        lastTapMs = now;
        touchMode = "pan";
        touchPan = { x: e.touches[0].clientX, y: e.touches[0].clientY, cx: state.view.cx, cy: state.view.cy, moved: false };
      } else if (e.touches.length === 2) {
        e.preventDefault();
        const rect = mapCanvas.getBoundingClientRect();
        const [mx, my] = touchMid(e.touches[0], e.touches[1], rect);
        const [wx, wy] = screenToWorld(mx, my, rect.width, rect.height);
        touchMode = "pinch";
        pinchStart = { dist: Math.max(10, touchDist(e.touches[0], e.touches[1])), scale: state.view.scale, wx, wy };
      }
    }, { passive: false });

    mapCanvas.addEventListener("touchmove", (e) => {
      if (touchMode === "pan" && e.touches.length === 1 && touchPan) {
        e.preventDefault();
        if (Math.hypot(e.touches[0].clientX - touchPan.x, e.touches[0].clientY - touchPan.y) > 8) {
          touchPan.moved = true;
        }
        const dx = (e.touches[0].clientX - touchPan.x) / state.view.scale;
        const dy = (e.touches[0].clientY - touchPan.y) / state.view.scale;
        state.view.cx = touchPan.cx - dx;
        state.view.cy = touchPan.cy + dy;
        renderMap();
      } else if (touchMode === "pinch" && e.touches.length === 2 && pinchStart) {
        e.preventDefault();
        const rect = mapCanvas.getBoundingClientRect();
        const dist = Math.max(10, touchDist(e.touches[0], e.touches[1]));
        const [mx, my] = touchMid(e.touches[0], e.touches[1], rect);
        state.view.scale = Math.min(Math.max(pinchStart.scale * (dist / pinchStart.dist), 0.45), 25.0);
        const [wxAfter, wyAfter] = screenToWorld(mx, my, rect.width, rect.height);
        state.view.cx += pinchStart.wx - wxAfter;
        state.view.cy += pinchStart.wy - wyAfter;
        renderMap();
      }
    }, { passive: false });

    mapCanvas.addEventListener("touchend", (e) => {
      if (e.touches.length === 0) {
        if (touchMode === "pan" && touchPan && !touchPan.moved && e.changedTouches.length === 1) {
          pickSelfHealingCellAt(e.changedTouches[0].clientX, e.changedTouches[0].clientY);
        }
        touchMode = null;
        touchPan = null;
        pinchStart = null;
      } else if (e.touches.length === 1) {
        touchMode = "pan";
        touchPan = { x: e.touches[0].clientX, y: e.touches[0].clientY, cx: state.view.cx, cy: state.view.cy, moved: true };
      }
    });

    // Swipe left/right on the chart/controls panel to switch between the 7 experiments on mobile
    const rightCol = document.querySelector(".right-col");
    let swipeStart = null;
    rightCol.addEventListener("touchstart", (e) => {
      if (e.touches.length !== 1) { swipeStart = null; return; }
      const tag = e.target.tagName;
      if (tag === "INPUT" || tag === "SELECT") { swipeStart = null; return; }
      swipeStart = { x: e.touches[0].clientX, y: e.touches[0].clientY };
    }, { passive: true });

    rightCol.addEventListener("touchend", (e) => {
      if (!swipeStart || e.changedTouches.length !== 1) { swipeStart = null; return; }
      const dx = e.changedTouches[0].clientX - swipeStart.x;
      const dy = e.changedTouches[0].clientY - swipeStart.y;
      swipeStart = null;
      if (Math.abs(dx) > 65 && Math.abs(dx) > 1.6 * Math.abs(dy)) {
        const nextIdx = state.expIdx + (dx < 0 ? 1 : -1);
        if (nextIdx >= 0 && nextIdx < state.exps.length) {
          selectExperiment(nextIdx);
        }
      }
    }, { passive: true });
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
