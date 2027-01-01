"""Upgrade 6B — Munich Second-City Generalisation Study (3.5 GHz, 1x32 ULA).

Tests whether our Radio Map (Fourier + Physics + GPS aug), Hybrid (3D GBM / Fourier),
and MGAP Beam-Divergence Turn Trigger generalise to a completely different city
geometry: Munich old town's winding irregular European street network around
BS = (229, 156, 25 m), radius = 200 m.

Stages:
  prepare     Sample 1,000/200/300 static road split + Munich OSM routes & mobility endpoints (~5 s)
  trace       Trace static (1,500) + mobility (~280) positions in Sionna Munich scene (~11 min GPU)
  train_eval  Train Baseline/Wider/Fourier/Fourier+Phys+GPS/RP50/RP100 & evaluate Static + MGAP Turns
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial import cKDTree

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "tor-mpl-cache"))

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config
from models.radio_map import RadioMapNet
from models.reduced_pilot import ReducedPilotNet
from scripts.checks.los_ring_maps import los_with_terrain
from scripts.checks.munich_overlay import GROUND_MAX_M, UE_HEIGHT_M, munich_xml, rasterise, to_index
from scripts.checks.sf_road_trajectories import SCENE_DIR, build_graph, drive
from scripts.experiments import evaluate_mobility_sf_ideal as ideal
from scripts.experiments import evaluate_mobility_sf_noisy as noisy
from scripts.experiments import evaluate_sf_baselines as base
from scripts.experiments import evaluate_sf_loren_and_trigger as loren
from scripts.experiments import evaluate_sf_mmwave_28ghz as mm28
from scripts.experiments.ablate_sf_radio_map import FourierRadioMapNet, WiderRadioMapNet
from scripts.experiments.check_sf_rigour_and_physics import PhysicsFourierRadioMapNet
from scripts.experiments.train_sf_final_rm import build_phys_tensor
from utils.metrics import add_fading, cal_SE, cal_opt_SE, normalise_V
from utils.tracking import gnss_correlated_noise

BS_XYZ = np.array([229.0, 156.0, 25.0], dtype=float)
RADIUS_M = 250.0
FREQ_HZ = 3.5e9
SUBCARRIER_OFFSETS_HZ = np.arange(config.NC, dtype=float) * 15.0e3  # 12 x 15 kHz (identical to SF 3.5 GHz)
OVERHEAD_50 = 1.0 / 21.0
OVERHEAD_100 = 2.0 / 21.0

OUT = ROOT / "outputs/munich_3p5ghz"


def _is_open_road(xy: np.ndarray, heights: np.ndarray, ground_mask: np.ndarray, origin: np.ndarray) -> np.ndarray:
    idx = to_index(xy, origin)
    h, w = heights.shape
    in_b = (idx[:, 0] >= 0) & (idx[:, 0] < w) & (idx[:, 1] >= 0) & (idx[:, 1] < h)
    ok = np.zeros(len(xy), dtype=bool)
    ok[in_b] = ground_mask[idx[in_b, 1], idx[in_b, 0]] & (heights[idx[in_b, 1], idx[in_b, 0]] <= GROUND_MAX_M)
    return ok


def _sample_road_points(nodes, edges, heights, ground_mask, origin, n_total=1500, min_sep_m=1.0, seed=1):
    """Densify Munich OSM road segments inside 200 m and greedily draw n_total points >= min_sep_m apart."""
    cand = []
    seen = set()
    for a, links in edges.items():
        for b, _ in links:
            key = (min(a, b), max(a, b))
            if key in seen:
                continue
            seen.add(key)
            pa, pb = nodes[a], nodes[b]
            L = float(np.linalg.norm(pb - pa))
            if L < 0.2:
                continue
            steps = max(2, int(np.ceil(L / 0.5)) + 1)
            ts = np.linspace(0.0, 1.0, steps)
            pts = pa[None, :] + ts[:, None] * (pb - pa)[None, :]
            d = np.linalg.norm(pts - BS_XYZ[:2][None, :], axis=-1)
            pts = pts[(d >= 8.0) & (d <= RADIUS_M)]
            if len(pts):
                cand.append(pts)
    pool = np.vstack(cand)
    pool = pool[_is_open_road(pool, heights, ground_mask, origin)]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pool))
    picked = []
    for i in order:
        pt = pool[i]
        if not picked:
            picked.append(pt)
        else:
            # Fast squared distance check
            arr = np.asarray(picked)
            if float(np.min(np.sum((arr - pt[None, :]) ** 2, axis=-1))) >= min_sep_m ** 2:
                picked.append(pt)
                if len(picked) == n_total:
                    break
    assert len(picked) == n_total, f"Only found {len(picked)}/{n_total} valid Munich road points >= {min_sep_m} m apart"
    xy = np.asarray(picked, dtype=float)
    xyz = np.column_stack([xy, np.full(len(xy), UE_HEIGHT_M)])
    split = np.array(["train"] * 1000 + ["validation"] * 200 + ["test"] * 300)
    return xyz, split


def _build_munich_routes(nodes, edges, ways, heights, ground_mask, origin, n_routes=80, seed=0):
    starts = [(a, b, w) for a, links in edges.items() for b, w in links
              if np.linalg.norm((nodes[a] + nodes[b]) / 2 - BS_XYZ[:2]) <= RADIUS_M]
    length = np.array([np.linalg.norm(nodes[b] - nodes[a]) for a, b, _ in starts])
    rng = np.random.default_rng(seed)
    routes = []
    for _ in range(4000):
        st = starts[rng.choice(len(starts), p=length / length.sum())]
        xy, t, s, v, h, w_arr, segments = drive(
            rng, st, nodes, edges, ways, BS_XYZ[:2], RADIUS_M, 45.0, 0.1, return_segments=True,
        )
        xy = np.asarray(xy, dtype=float)
        t = np.asarray(t, dtype=float)
        s = np.asarray(s, dtype=float)
        if len(s) < 2 or s[-1] - s[0] < 60.0:
            continue
        if not np.all(_is_open_road(xy, heights, ground_mask, origin)):
            continue
        routes.append(dict(xy=xy, t=t, s=s, segments=segments))
        if len(routes) == n_routes:
            break
    assert len(routes) >= 20, f"Only found {len(routes)} valid Munich drives"
    return routes


def _advance_by_arclength(xy: np.ndarray, s: np.ndarray, s_target: float):
    x = float(np.interp(s_target, s, xy[:, 0]))
    y = float(np.interp(s_target, s, xy[:, 1]))
    return np.array([x, y], dtype=float)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    nodes, edges, ways = build_graph(SCENE_DIR / "munich_osm_roads.geojson", SCENE_DIR / "munich_osm_roads_overlay.json")
    heights, ground_mask, origin = rasterise(munich_xml())

    xyz_st, split_st = _sample_road_points(nodes, edges, heights, ground_mask, origin, n_total=1500, min_sep_m=0.8, seed=1)
    tr_tree = cKDTree(xyz_st[split_st == "train", :2])

    routes = _build_munich_routes(nodes, edges, ways, heights, ground_mask, origin, n_routes=60, seed=0)

    # Sample 120 paired starts across Munich routes for 15 m and 30 m displacements
    rng = np.random.default_rng(7)
    n_trials = 120
    # Store 5-step 10 Hz history ([-0.4..0.0s] at 10 m/s -> 4 m back) + 15 m & 30 m future endpoints
    mob_start_xy = []
    mob_hist_xy = []  # (N, 5, 2)
    mob_end15_xy = []
    mob_end30_xy = []
    mob_turn15 = []
    mob_turn30 = []
    mob_route_id = []

    for attempt in range(5000):
        rid = int(rng.integers(len(routes)))
        rt = routes[rid]
        xy, s = rt["xy"], rt["s"]
        if s[-1] < 42.0:
            continue
        s0 = float(rng.uniform(6.0, s[-1] - 32.0))
        p0 = _advance_by_arclength(xy, s, s0)
        p15 = _advance_by_arclength(xy, s, s0 + 15.0)
        p30 = _advance_by_arclength(xy, s, s0 + 30.0)
        # Keep endpoints >= 0.4 m from static training points and on open roads
        if min(tr_tree.query(p0)[0], tr_tree.query(p15)[0], tr_tree.query(p30)[0]) < 0.4:
            continue
        pts_check = np.vstack([p0, p15, p30])
        if not np.all(_is_open_road(pts_check, heights, ground_mask, origin)):
            continue
        if np.any(np.linalg.norm(pts_check - BS_XYZ[:2][None, :], axis=-1) > RADIUS_M):
            continue
        # 5-point history at 10 m/s over [-0.4, -0.3, -0.2, -0.1, 0.0] s
        hist = np.array([_advance_by_arclength(xy, s, s0 + dt * 10.0) for dt in (-0.4, -0.3, -0.2, -0.1, 0.0)])
        v_init = hist[-1] - hist[0]
        vn = float(np.linalg.norm(v_init))
        if vn < 1.0:
            continue
        u_init = v_init / vn
        # Label as a turn if straight-line extrapolation misses the actual road endpoint by > 3.5 m
        t15 = float(np.linalg.norm((p0 + 15.0 * u_init) - p15)) > 3.5
        t30 = float(np.linalg.norm((p0 + 30.0 * u_init) - p30)) > 5.0
        mob_start_xy.append(p0)
        mob_hist_xy.append(hist)
        mob_end15_xy.append(p15)
        mob_end30_xy.append(p30)
        mob_turn15.append(t15)
        mob_turn30.append(t30)
        mob_route_id.append(rid)
        if len(mob_start_xy) == n_trials:
            break

    assert len(mob_start_xy) == n_trials, f"Only found {len(mob_start_xy)}/{n_trials} Munich mobility trials"
    mob_start_xy = np.asarray(mob_start_xy)
    mob_hist_xy = np.asarray(mob_hist_xy)
    mob_end15_xy = np.asarray(mob_end15_xy)
    mob_end30_xy = np.asarray(mob_end30_xy)
    mob_turn15 = np.asarray(mob_turn15, dtype=bool)
    mob_turn30 = np.asarray(mob_turn30, dtype=bool)

    # Stack unique mobility endpoints (240 = 120x15m + 120x30m) + 120 starts = 360 positions
    mob_xyz = np.column_stack([
        np.vstack([mob_start_xy, mob_end15_xy, mob_end30_xy]),
        np.full(3 * n_trials, UE_HEIGHT_M),
    ])

    np.savez_compressed(
        OUT / "dataset_plan.npz",
        bs_xyz=BS_XYZ,
        static_xyz=xyz_st,
        static_split=split_st,
        mob_xyz=mob_xyz,
        mob_hist_xy=mob_hist_xy,
        mob_turn15=mob_turn15,
        mob_turn30=mob_turn30,
        mob_route_id=np.asarray(mob_route_id),
    )

    # Save visual verification overlay of Munich layout
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(7.6, 7.6), constrained_layout=True)
    bmask = heights > GROUND_MAX_M
    extent = (origin[0], origin[0] + heights.shape[1], origin[1], origin[1] + heights.shape[0])
    ax.imshow(np.where(bmask, 1.0, np.nan), extent=extent, origin="lower", cmap="Greys", vmin=0, vmax=2.8, interpolation="nearest")
    ax.set_facecolor("#faf9f6")
    for rt in routes[:30]:
        ax.plot(*rt["xy"].T, color="0.55", lw=0.9, alpha=0.45)
    tr_m = split_st == "train"
    te_m = split_st == "test"
    ax.scatter(*xyz_st[tr_m, :2].T, s=7, c="#3b82f6", alpha=0.65, label="Train (1,000)")
    ax.scatter(*xyz_st[te_m, :2].T, s=10, c="#f97316", alpha=0.85, label="Test (300)")
    ax.scatter(*mob_end30_xy[mob_turn30].T, s=24, marker="D", c="#dc2626", edgecolor="black", lw=0.4,
               label=f"30 m turn endpoints ({int(mob_turn30.sum())}/120)")
    ax.add_patch(Circle(BS_XYZ[:2], RADIUS_M, fill=False, ls="--", color="0.3", lw=1.2))
    ax.scatter(*BS_XYZ[:2], marker="^", s=140, c="black", zorder=8, label="BS (229, 156, 25 m)")
    pad_r = RADIUS_M + 20.0
    ax.set(xlim=(BS_XYZ[0] - pad_r, BS_XYZ[0] + pad_r), ylim=(BS_XYZ[1] - pad_r, BS_XYZ[1] + pad_r),
           aspect="equal", xlabel="Scene x (m)", ylabel="Scene y (m)",
           title=f"Upgrade 6B Munich Layout (R={int(RADIUS_M)} m | 15m turns: {int(mob_turn15.sum())}/120 | 30m turns: {int(mob_turn30.sum())}/120)")
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(OUT / "munich_layout.png", dpi=150)
    plt.close(fig)
    print(
        f"Prepared Munich plan -> {OUT / 'dataset_plan.npz'} | static=1500, mob=360 | "
        f"15m turns={int(mob_turn15.sum())}/120, 30m turns={int(mob_turn30.sum())}/120 | plot={OUT / 'munich_layout.png'}",
        flush=True,
    )


def trace():
    import sionna.rt as srt
    from sionna.rt import PathSolver, PlanarArray, Receiver, Transmitter, load_scene

    with np.load(OUT / "dataset_plan.npz", allow_pickle=True) as d:
        bs_xyz = d["bs_xyz"]
        static_xyz = d["static_xyz"]
        static_split = d["static_split"]
        mob_xyz = d["mob_xyz"]

    scene = load_scene(srt.scene.munich)
    scene.frequency = FREQ_HZ
    scene.tx_array = PlanarArray(num_rows=1, num_cols=config.NT, horizontal_spacing=0.5, vertical_spacing=0.5, pattern="iso", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.add(Transmitter(name="bs", position=bs_xyz.tolist(), orientation=[0.0, 0.0, 0.0]))
    rx = Receiver(name="ue", position=static_xyz[0].tolist(), orientation=[0.0, 0.0, 0.0])
    scene.add(rx)
    for mat in scene.radio_materials.values():
        mat.scattering_coefficient = 0.2

    solver = PathSolver(deterministic=True)

    def run_pts(pts, tag):
        n = len(pts)
        csi = np.zeros((n, config.NC, 1, config.NT), dtype=np.complex64)
        los = np.zeros(n, dtype=bool)
        n_zero = 0
        t0 = perf_counter()
        for k in range(n):
            rx.position = pts[k].tolist()
            paths = solver(
                scene, max_depth=5, samples_per_src=10_000_000, max_num_paths_per_src=10_000_000,
                synthetic_array=True, los=True, specular_reflection=True, diffuse_reflection=True,
                refraction=False, diffraction=True, edge_diffraction=True, seed=1,
            )
            cfr = np.asarray(paths.cfr(frequencies=SUBCARRIER_OFFSETS_HZ, normalize=False, normalize_delays=False, out_type="numpy"))
            h = cfr[0, 0, 0, :, 0, :].T[:, None, :].astype(np.complex64)
            assert np.isfinite(h).all()
            if np.mean(np.abs(h) ** 2) == 0.0:
                n_zero += 1
            csi[k] = h
            n_p = np.asarray(paths.valid).shape[-1]
            if n_p > 0:
                valid = np.asarray(paths.valid).reshape(-1, n_p)[0]
                inter = np.asarray(paths.interactions).reshape(5, -1, n_p)[:, 0]
                los[k] = bool(np.any(valid & (inter == 0).all(0)))
            else:
                los[k] = False
            if (k + 1) % 150 == 0 or (k + 1) == n:
                el = perf_counter() - t0
                rem = (n - k - 1) / max((k + 1) / max(el, 1e-6), 1e-6)
                print(f"  [{tag}] {k+1:4d}/{n} | elapsed {el:6.1f}s | ETA {rem:5.1f}s | LoS={int(los[:k+1].sum())} | zero={n_zero}", flush=True)
        return csi, los, perf_counter() - t0, n_zero

    csi_st, los_st, t_st, z_st = run_pts(static_xyz, "Munich static")
    csi_mb, los_mb, t_mb, z_mb = run_pts(mob_xyz, "Munich mobility")

    # Training-only 15 dB linear-mean calibration
    tr = static_split == "train"
    te = static_split == "test"
    scale = float(np.max(np.abs(csi_st[tr])))
    mean_tr_pow = float(np.mean(np.abs(csi_st[tr] / scale) ** 2))
    noise_power = mean_tr_pow / (10.0 ** (15.0 / 10.0))
    xy_tr = static_xyz[tr, :2]
    bounds = [xy_tr.min(axis=0).tolist(), xy_tr.max(axis=0).tolist()]
    snr_te_db = 10.0 * np.log10(np.maximum(np.mean(np.abs(csi_st[te] / scale) ** 2, axis=(1, 2, 3)), 1e-30) / noise_power)

    np.save(OUT / "CSI_static.npy", csi_st)
    np.save(OUT / "LoS_static.npy", los_st)
    np.save(OUT / "CSI_mob.npy", csi_mb)
    np.save(OUT / "LoS_mob.npy", los_mb)

    cal = dict(
        scene="munich",
        bs_xyz=bs_xyz.tolist(),
        radius_m=RADIUS_M,
        frequency_hz=FREQ_HZ,
        subcarrier_spacing_hz=15.0e3,
        channel_scale_train_max_abs=scale,
        noise_power=noise_power,
        location_bounds_train=bounds,
        static_los=int(los_st.sum()),
        static_nlos=int((~los_st).sum()),
        static_zero=int(z_st),
        mob_los=int(los_mb.sum()),
        mob_zero=int(z_mb),
        test_snr_db=dict(
            median_all=round(float(np.median(snr_te_db)), 2),
            median_los=round(float(np.median(snr_te_db[los_st[te]])), 2) if los_st[te].any() else None,
            median_nlos=round(float(np.median(snr_te_db[~los_st[te]])), 2) if (~los_st[te]).any() else None,
        ),
        trace_static_s=round(t_st, 2),
        trace_mob_s=round(t_mb, 2),
    )
    (OUT / "calibration.json").write_text(json.dumps(cal, indent=2) + "\n")
    print("Munich trace complete:", json.dumps(cal, indent=2), flush=True)


def train_eval(eval_only=False):
    torch.set_num_threads(4)
    cal = json.loads((OUT / "calibration.json").read_text())
    scale = cal["channel_scale_train_max_abs"]
    bounds = np.array(cal["location_bounds_train"])
    noise = cal["noise_power"]

    with np.load(OUT / "dataset_plan.npz", allow_pickle=True) as d:
        bs_xyz = d["bs_xyz"]
        xyz_st = d["static_xyz"]
        split_st = d["static_split"]
        mob_hist_xy = d["mob_hist_xy"]
        mob_turn15 = d["mob_turn15"]
        mob_turn30 = d["mob_turn30"]
    tr, va, te = split_st == "train", split_st == "validation", split_st == "test"
    xy_st = xyz_st[:, :2]

    h_st = add_fading((np.load(OUT / "CSI_static.npy") / scale).astype(np.complex64), 0.1, seed=1)
    los_st = np.load(OUT / "LoS_static.npy")
    h_mb = add_fading((np.load(OUT / "CSI_mob.npy") / scale).astype(np.complex64), 0.1, seed=1)
    los_mb = np.load(OUT / "LoS_mob.npy")

    rng_obs = np.random.default_rng(1)
    std_obs = np.sqrt(noise / 2.0)
    h_st_noisy = h_st + (rng_obs.normal(0, std_obs, h_st.shape) + 1j * rng_obs.normal(0, std_obs, h_st.shape)).astype(np.complex64)

    heights, _, origin = rasterise(munich_xml())
    ground = np.zeros_like(heights)
    x_norm = ((xy_st - bounds[0]) / (bounds[1] - bounds[0])).astype(np.float32)
    x_phys = build_phys_tensor(xy_st, bounds, bs_xyz, heights, origin, ground)

    x_tr_t = torch.as_tensor(x_norm[tr], dtype=torch.float32)
    x_va_t = torch.as_tensor(x_norm[va], dtype=torch.float32)
    x_te_t = torch.as_tensor(x_norm[te], dtype=torch.float32)
    xp_va_t = torch.as_tensor(x_phys[va], dtype=torch.float32)
    xp_te_t = torch.as_tensor(x_phys[te], dtype=torch.float32)
    y_tr_clean = torch.as_tensor(h_st[tr], dtype=torch.complex64)
    y_va_clean = torch.as_tensor(h_st[va], dtype=torch.complex64)
    y_tr_noisy = torch.as_tensor(h_st_noisy[tr], dtype=torch.complex64)
    y_va_noisy = torch.as_tensor(h_st_noisy[va], dtype=torch.complex64)
    xy_tr_raw = torch.as_tensor(xy_st[tr], dtype=torch.float32)
    los_tr_t = torch.as_tensor(x_phys[tr, 5:6], dtype=torch.float32)

    h_te = h_st[te]
    los_te = los_st[te]
    opt_te = cal_opt_SE(h_te, noise)

    def score_st(b_np):
        se = cal_SE(h_te, b_np, noise)
        return dict(
            all=round(float(100.0 * se.mean() / opt_te.mean()), 2),
            los=round(float(100.0 * se[los_te].mean() / opt_te[los_te].mean()), 2),
            nlos=round(float(100.0 * se[~los_te].mean() / opt_te[~los_te].mean()), 2),
        )

    if eval_only and (OUT / "munich_results.json").exists():
        static_res = json.loads((OUT / "munich_results.json").read_text())["static_munich"]
        m_four = FourierRadioMapNet(config.NC, config.NT)
        m_four.load_state_dict(torch.load(OUT / "fourier_clean.pth", map_location="cpu", weights_only=True))
        m_four.eval()
        rps = {}
        for eta in (50, 100):
            rp_m = ReducedPilotNet(config.NC, config.NT)
            rp_m.load_state_dict(torch.load(OUT / f"RP_munich_{eta}.pth", map_location="cpu", weights_only=True))
            rp_m.eval()
            rps[eta] = rp_m
        print("Loaded cached Munich checkpoints for fast mobility re-evaluation.", flush=True)
    else:
        static_res = {}
        b_gbm = base.gbm_3d_beams(xy_st[te], ground, origin, bs_xyz)
        static_res["gbm_3d"] = score_st(b_gbm)
        print("  Munich 3D GBM          :", static_res["gbm_3d"], flush=True)

        m_base, ep, dt = mm28._train_torch_rm(RadioMapNet(config.NC, config.NT), x_tr_t, y_tr_noisy, x_va_t, y_va_noisy, noise)
        torch.save(m_base.state_dict(), OUT / "baseline.pth")
        with torch.no_grad():
            static_res["baseline_noisy"] = score_st(normalise_V(m_base(x_te_t).numpy()))
        print(f"  Munich Baseline ({dt:.1f}s) :", static_res["baseline_noisy"], flush=True)

        m_wide, ep, dt = mm28._train_torch_rm(WiderRadioMapNet(config.NC, config.NT), x_tr_t, y_tr_clean, x_va_t, y_va_clean, noise)
        torch.save(m_wide.state_dict(), OUT / "wider_mlp.pth")
        with torch.no_grad():
            static_res["wider_mlp"] = score_st(normalise_V(m_wide(x_te_t).numpy()))
        print(f"  Munich Wider MLP ({dt:.1f}s):", static_res["wider_mlp"], flush=True)

        m_four, ep, dt = mm28._train_torch_rm(FourierRadioMapNet(config.NC, config.NT), x_tr_t, y_tr_clean, x_va_t, y_va_clean, noise)
        torch.save(m_four.state_dict(), OUT / "fourier_clean.pth")
        with torch.no_grad():
            b_four = normalise_V(m_four(x_te_t).numpy())
        static_res["fourier_clean"] = score_st(b_four)
        print(f"  Munich Fourier ({dt:.1f}s)  :", static_res["fourier_clean"], flush=True)

        m_fpg, ep, dt = mm28._train_torch_rm(
            PhysicsFourierRadioMapNet(config.NC, config.NT), None, y_tr_clean, xp_va_t, y_va_clean, noise,
            gps_jitter_m=1.5, xy_tr_raw=xy_tr_raw, bounds=bounds, bs_xyz=bs_xyz, los_tr_t=los_tr_t, is_phys=True,
        )
        torch.save(m_fpg.state_dict(), OUT / "fourier_physics_gps_aug.pth")
        with torch.no_grad():
            b_fpg = normalise_V(m_fpg(xp_te_t).numpy())
        static_res["fourier_physics_gps_aug"] = score_st(b_fpg)
        print(f"  Munich Four+Phys+GPS   :", static_res["fourier_physics_gps_aug"], flush=True)

        geom_los_te = los_with_terrain(bs_xyz, xy_st[te], ground + heights, ground, origin).astype(bool)
        b_hyb = np.where(geom_los_te[:, None, None, None], b_gbm, b_four)
        static_res["hybrid_static"] = score_st(b_hyb)
        print("  Munich Hybrid (0% p)   :", static_res["hybrid_static"], flush=True)

        # Train Munich RP 50% and RP 100% (standard 15 kHz staggered grid — same as SF 3.5 GHz)
        rps = {}
        for eta, ovh in [(50, OVERHEAD_50), (100, OVERHEAD_100)]:
            torch.manual_seed(1)
            np.random.seed(1)
            x_tr_rp = torch.as_tensor(base.make_pilot_features(h_st[tr], noise, eta=eta, seed=1), dtype=torch.float32)
            x_va_rp = torch.as_tensor(base.make_pilot_features(h_st[va], noise, eta=eta, seed=101), dtype=torch.float32)
            rp_m = ReducedPilotNet(config.NC, config.NT)
            opt_r = torch.optim.Adam(rp_m.parameters(), lr=1e-3)
            sched_r = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_r, mode="min", factor=0.5, patience=20, min_lr=1e-5)
            from torch.utils.data import DataLoader, TensorDataset
            from utils.metrics import SELoss
            lf = SELoss(noise)
            ds = DataLoader(TensorDataset(x_tr_rp, y_tr_clean), batch_size=64, shuffle=True)
            bv, bs_st = float("inf"), None
            for _ in range(180):
                rp_m.train()
                for xb, yb in ds:
                    opt_r.zero_grad()
                    lf(yb, rp_m(xb)).backward()
                    opt_r.step()
                rp_m.eval()
                with torch.no_grad():
                    vl = float(lf(y_va_clean, rp_m(x_va_rp)).item())
                sched_r.step(vl)
                if vl < bv:
                    bv = vl
                    bs_st = {k: v.detach().cpu().clone() for k, v in rp_m.state_dict().items()}
            rp_m.load_state_dict(bs_st)
            rp_m.eval()
            torch.save(rp_m.state_dict(), OUT / f"RP_munich_{eta}.pth")
            rps[eta] = rp_m
            b_rp = base.predict_torch(rp_m, base.make_pilot_features(h_te, noise, eta=eta, seed=12))
            se_net = cal_SE(h_te, b_rp, noise) * (1.0 - ovh)
            static_res[f"rp_{eta}_net"] = dict(
                all=round(float(100.0 * se_net.mean() / opt_te.mean()), 2),
                los=round(float(100.0 * se_net[los_te].mean() / opt_te[los_te].mean()), 2),
                nlos=round(float(100.0 * se_net[~los_te].mean() / opt_te[~los_te].mean()), 2),
            )
            print(f"  Munich RP {eta}% net     :", static_res[f"rp_{eta}_net"], flush=True)

    # --- Mobility Munich: MGAP Turn Trigger at 15 m & 30 m (1 / 2 / 5 m GNSS) ---
    nodes, edges, _ = build_graph(SCENE_DIR / "munich_osm_roads.geojson", SCENE_DIR / "munich_osm_roads_overlay.json")
    matcher = loren.StreetGraphMatcher(nodes, edges)

    def hybrid_beams(xy_arr):
        b_rm = noisy.infer_beams(m_four, xy_arr, bounds)
        b_g = base.gbm_3d_beams(xy_arr, ground, origin, bs_xyz)
        gl = los_with_terrain(bs_xyz, xy_arr, ground + heights, ground, origin).astype(bool)
        return np.where(gl[:, None, None, None], b_g, b_rm), gl

    n_tr = len(mob_hist_xy)
    report_times = np.array([-0.4, -0.3, -0.2, -0.1, 0.0])
    mob_res = {}
    for gps_m in (1.0, 2.0, 5.0):
        gkey = f"{int(gps_m)}m"
        mob_res[gkey] = {}
        for cname, offset, dist_m, is_turn in [("15m", n_tr, 15.0, mob_turn15), ("30m", 2 * n_tr, 30.0, mob_turn30)]:
            h_end = h_mb[offset : offset + n_tr]
            los_end = los_mb[offset : offset + n_tr]
            opt_end = cal_opt_SE(h_end, noise)

            b_rp50 = base.predict_torch(rps[50], base.make_pilot_features(h_end, noise, eta=50, seed=12))
            b_rp100 = base.predict_torch(rps[100], base.make_pilot_features(h_end, noise, eta=100, seed=12))
            se_rp50 = cal_SE(h_end, b_rp50, noise) * (1.0 - OVERHEAD_50)
            se_rp100 = cal_SE(h_end, b_rp100, noise) * (1.0 - OVERHEAD_100)

            se_am_acc = np.zeros(n_tr)
            se_road_acc = np.zeros(n_tr)
            se_mg50_acc = np.zeros(n_tr)
            se_mg100_acc = np.zeros(n_tr)
            se_mroad50_acc = np.zeros(n_tr)
            se_mroad100_acc = np.zeros(n_tr)
            pf_acc = np.zeros(n_tr)
            for gseed in (1, 2, 3):
                pred_cv = np.zeros((n_tr, 2))
                pred_road = np.zeros((n_tr, 2))
                min_ov = np.ones(n_tr)
                any_los_cand = np.zeros(n_tr, dtype=bool)
                for j in range(n_tr):
                    rng_j = np.random.default_rng(gseed * 10000 + j)
                    nh = mob_hist_xy[j] + gnss_correlated_noise(report_times, n_users=1, loc_std=gps_m, rng=rng_j)[:, 0, :]
                    v_vec = (nh[-1] - nh[0]) / 0.4
                    vn = float(np.linalg.norm(v_vec))
                    u_dir = v_vec / vn if vn > 1e-3 else np.array([1.0, 0.0])
                    pred_cv[j] = nh[-1] + u_dir * dist_m
                    pred_road[j] = matcher.primary_continuation(nh[-1], u_dir, dist_m)

                    cands = matcher.plausible_endpoints(nh[-1], u_dir, dist_m, along_delta=gps_m)
                    if len(cands) >= 2:
                        cb, clos = hybrid_beams(cands)
                        any_los_cand[j] = bool(np.any(clos))
                        ov_min = 1.0
                        for a in range(len(cb)):
                            ov_vec = loren.beam_overlap(cb[a], cb[a + 1 :])
                            if len(ov_vec):
                                ov_min = min(ov_min, float(np.min(ov_vec)))
                        min_ov[j] = ov_min
                    else:
                        any_los_cand[j] = bool(los_with_terrain(bs_xyz, pred_road[j : j + 1], ground + heights, ground, origin)[0])
                        min_ov[j] = 1.0
                b_cv, _ = hybrid_beams(pred_cv)
                b_rd, _ = hybrid_beams(pred_road)
                se_cv = cal_SE(h_end, b_cv, noise)
                se_rd = cal_SE(h_end, b_rd, noise)
                fired = (min_ov < 0.70) & any_los_cand
                se_am_acc += se_cv
                se_road_acc += se_rd
                se_mg50_acc += np.where(fired, se_rp50, se_cv)
                se_mg100_acc += np.where(fired, se_rp100, se_cv)
                se_mroad50_acc += np.where(fired, se_rp50, se_rd)
                se_mroad100_acc += np.where(fired, se_rp100, se_rd)
                pf_acc += fired.astype(float)

            se_am = se_am_acc / 3.0
            se_rd = se_road_acc / 3.0
            se_mg50 = se_mg50_acc / 3.0
            se_mg100 = se_mg100_acc / 3.0
            se_mr50 = se_mroad50_acc / 3.0
            se_mr100 = se_mroad100_acc / 3.0
            pf = float(pf_acc.mean() / 3.0)

            def pct(sv, m=None):
                if m is None:
                    return round(float(100.0 * sv.mean() / opt_end.mean()), 2)
                return round(float(100.0 * sv[m].mean() / opt_end[m].mean()), 2) if m.any() else None

            mob_res[gkey][cname] = dict(
                n=int(n_tr),
                n_turn=int(is_turn.sum()),
                pilot_fraction=round(pf, 4),
                always_map=dict(all=pct(se_am), turn=pct(se_am, is_turn), los=pct(se_am, los_end), nlos=pct(se_am, ~los_end)),
                always_map_road=dict(all=pct(se_rd), turn=pct(se_rd, is_turn), los=pct(se_rd, los_end), nlos=pct(se_rd, ~los_end)),
                mgap_rp50=dict(all=pct(se_mg50), turn=pct(se_mg50, is_turn), los=pct(se_mg50, los_end), nlos=pct(se_mg50, ~los_end)),
                mgap_rp100=dict(all=pct(se_mg100), turn=pct(se_mg100, is_turn), los=pct(se_mg100, los_end), nlos=pct(se_mg100, ~los_end)),
                mgap_road_rp50=dict(all=pct(se_mr50), turn=pct(se_mr50, is_turn), los=pct(se_mr50, los_end), nlos=pct(se_mr50, ~los_end)),
                mgap_road_rp100=dict(all=pct(se_mr100), turn=pct(se_mr100, is_turn), los=pct(se_mr100, los_end), nlos=pct(se_mr100, ~los_end)),
                always_pilot_50=dict(all=pct(se_rp50), turn=pct(se_rp50, is_turn)),
                always_pilot_100=dict(all=pct(se_rp100), turn=pct(se_rp100, is_turn)),
            )
            rc = mob_res[gkey][cname]
            print(
                f"  [Munich {gkey} {cname}] CV={rc['always_map']['all']:5.2f}% | Road={rc['always_map_road']['all']:5.2f}% (turn {rc['always_map_road']['turn']}) | "
                f"MGAP-Road50={rc['mgap_road_rp50']['all']:5.2f}% | MGAP-Road100={rc['mgap_road_rp100']['all']:5.2f}% (turn {rc['mgap_road_rp100']['turn']}) | "
                f"Pilots={100*pf:4.1f}% | Always-RP50={rc['always_pilot_50']['all']:5.2f}%",
                flush=True,
            )

    summary = dict(calibration=cal, static_munich=static_res, mobility_munich=mob_res)
    (OUT / "munich_results.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Plot Munich Static + Mobility side-by-side
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), constrained_layout=True)
    # Left: Static Munich
    ax = axes[0]
    sk = ["baseline_noisy", "wider_mlp", "fourier_clean", "fourier_physics_gps_aug", "gbm_3d", "hybrid_static", "rp_50_net"]
    sl = ["Baseline\n(noisy)", "Wider\nMLP", "Fourier\n(clean)", "Fourier+\nPhys+GPS", "3D GBM", "Hybrid\n(0% pilot)", "RP 50%\n(net)"]
    x = np.arange(len(sk))
    w = 0.26
    ax.bar(x - w, [static_res[k]["all"] for k in sk], w, label="All (300)", color="#2563eb")
    ax.bar(x, [static_res[k]["los"] for k in sk], w, label=f"LoS ({int(los_te.sum())})", color="#16a34a")
    ax.bar(x + w, [static_res[k]["nlos"] for k in sk], w, label=f"NLoS ({int((~los_te).sum())})", color="#f97316")
    ax.set_xticks(x, sl, fontsize=8.5)
    ax.set(ylim=(0, 108), ylabel="% of optimal rate", title="Munich Old Town (3.5 GHz) — Static Benchmark")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Right: Mobility Munich (2 m GNSS, 15 m & 30 m)
    ax = axes[1]
    cns = ["15m", "30m"]
    cls = ["15 m displacement\n(2 m GNSS)", "30 m displacement\n(2 m GNSS)"]
    x2 = np.arange(len(cns))
    w2 = 0.20
    g2 = mob_res["2m"]
    ax.bar(x2 - 1.5 * w2, [g2[c]["always_map"]["all"] for c in cns], w2, label="Always-Map (Straight CV)", color="#94a3b8")
    ax.bar(x2 - 0.5 * w2, [g2[c]["always_map_road"]["all"] for c in cns], w2, label="Always-Map (OSM Road)", color="#2563eb")
    ax.bar(x2 + 0.5 * w2, [g2[c]["mgap_road_rp100"]["all"] for c in cns], w2, label="MGAP (OSM Road + RP 100%)", color="#4f46e5")
    ax.bar(x2 + 1.5 * w2, [g2[c]["always_pilot_50"]["all"] for c in cns], w2, label="Always-Pilot (RP 50%)", color="#0d9488")
    for i, c in enumerate(cns):
        ax.text(x2[i] + 0.5 * w2, g2[c]["mgap_road_rp100"]["all"] + 1.2, f"{100*g2[c]['pilot_fraction']:.0f}%p", ha="center", fontsize=8, color="#4f46e5", fontweight="bold")
    ax.set_xticks(x2, cls, fontsize=9)
    ax.set(ylim=(0, 108), ylabel="% of optimal rate", title="Munich Old Town — OSM Road-Following + MGAP Trigger")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    fig.savefig(OUT / "munich_results.png", dpi=160)
    plt.close(fig)
    print(f"Saved Munich results plot -> {OUT / 'munich_results.png'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "trace", "train_eval", "eval_mobility", "all"], default="all", nargs="?")
    args = parser.parse_args()
    if args.stage in ("prepare", "all"):
        prepare()
    if args.stage in ("trace", "all"):
        trace()
    if args.stage in ("train_eval", "all"):
        train_eval(eval_only=False)
    if args.stage == "eval_mobility":
        train_eval(eval_only=True)
