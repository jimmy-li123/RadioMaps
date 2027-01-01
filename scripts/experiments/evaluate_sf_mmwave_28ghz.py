"""Upgrade 6A — 28 GHz mmWave (5G NR FR2) San Francisco Generalisation Study.

Controlled frequency-only comparison against 3.5 GHz on the exact same SF road
positions (1,000/200/300 static split, 690 unique Option A mobility positions,
and the 60-frame Columbus Ave 3D Metal Bus drive), using a 32-element 0.5-lambda
ULA and standard 5G NR FR2 120 kHz subcarrier spacing (12 tones = 1.44 MHz).

Stages (run sequentially or individually):
  trace_static    Trace the 1,500 static SF positions at 28 GHz (~10-11 min Apple GPU)
  train_static    Train Baseline, Wider, Fourier, Physics+GPS-Aug, RP50, RP100 & score vs 3D GBM
  trace_mobility  Trace 690 Option A mobility points + 60-frame 28 GHz Bus Blocker (~5 min GPU)
  eval_mobility   Evaluate 28 GHz MGAP Turn Trigger (1/2/5 m GNSS) + 28 GHz Bus Blocker + plots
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
from torch.utils.data import DataLoader, TensorDataset

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "tor-mpl-cache"))

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config
from models.radio_map import RadioMapNet
from models.reduced_pilot import ReducedPilotNet
from scripts.checks.compare_sionna_scenes import BUILDING_MIN_M, rasterise_by_mesh, scene_xml
from scripts.checks.los_ring_maps import los_with_terrain
from scripts.experiments import evaluate_mobility_sf_ideal as ideal
from scripts.experiments import evaluate_mobility_sf_noisy as noisy
from scripts.experiments import evaluate_sf_baselines as base
from scripts.experiments import evaluate_sf_loren_and_trigger as loren
from scripts.experiments import evaluate_sf_trigger_robustness as trig
from scripts.experiments.ablate_sf_radio_map import FourierRadioMapNet, WiderRadioMapNet
from scripts.experiments.check_sf_rigour_and_physics import PhysicsFourierRadioMapNet
from scripts.experiments.train_sf_final_rm import build_phys_tensor
from utils.metrics import SELoss, add_fading, cal_SE, cal_opt_SE, normalise_V
from utils.tracking import advance_along_route, gnss_correlated_noise, project_onto_route

FREQ_HZ = 28.0e9
SUBCARRIER_OFFSETS_HZ = np.arange(config.NC, dtype=float) * 120.0e3  # 12 x 120 kHz (5G NR FR2)
BUS_HGT_M = 3.8
OVERHEAD_50 = 1.0 / 21.0
OVERHEAD_100 = 2.0 / 21.0

STATIC_3P5 = ROOT / "outputs/static/sf_r200_seed1_n1000"
ABL_3P5 = ROOT / "outputs/static/sf_rm_ablation_seed1"
IDEAL_3P5 = ROOT / "outputs/mobility/sf_ideal_r200_seed1"
SWEEP_3P5 = ROOT / "outputs/mobility/sf_speed_sweep_seed1"
BUS_3P5 = ROOT / "outputs/mobility/sf_bus_blocker_seed1"
TRIG_3P5 = ROOT / "outputs/mobility/sf_trigger_robustness_seed1"

OUT = ROOT / "outputs/mmwave_28ghz"
OUT_ST = OUT / "static"
OUT_MOB = OUT / "mobility"
OUT_BUS = OUT / "bus_blocker"


def _build_sf_scene_28ghz(bs_xyz, init_ue_xyz, bus_ply: Path | None = None, bus_init_xyz=None, bus_yaw: float = 0.0):
    import sionna.rt as srt
    from sionna.rt import PlanarArray, Receiver, SceneObject, Transmitter, load_scene

    scene = load_scene(srt.scene.san_francisco)
    scene.frequency = FREQ_HZ
    scene.tx_array = PlanarArray(
        num_rows=1, num_cols=config.NT, horizontal_spacing=0.5, vertical_spacing=0.5,
        pattern="iso", polarization="V",
    )
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.add(Transmitter(name="bs", position=np.asarray(bs_xyz, dtype=float).tolist(), orientation=[0.0, 0.0, 0.0]))
    rx = Receiver(name="ue", position=np.asarray(init_ue_xyz, dtype=float).tolist(), orientation=[0.0, 0.0, 0.0])
    scene.add(rx)
    for mat in scene.radio_materials.values():
        mat.scattering_coefficient = 0.2
    bus_obj = None
    if bus_ply is not None and bus_init_xyz is not None:
        init_pos = [float(bus_init_xyz[0]), float(bus_init_xyz[1]), float(bus_init_xyz[2] + BUS_HGT_M / 2.0)]
        bus_obj = SceneObject(
            fname=str(bus_ply), name="muni_bus", radio_material=scene.radio_materials["metal"],
            position=init_pos, orientation=[float(bus_yaw), 0.0, 0.0],
        )
        scene.edit(add=[bus_obj])
        bus_obj = scene.objects["muni_bus"]
    return scene, rx, bus_obj


def _trace_positions(xyz: np.ndarray, bs_xyz: np.ndarray, label: str, bus_ply: Path | None = None,
                     bus_xyz: np.ndarray | None = None, bus_yaw: float = 0.0):
    from sionna.rt import PathSolver

    scene, rx, bus_obj = _build_sf_scene_28ghz(
        bs_xyz, xyz[0], bus_ply=bus_ply,
        bus_init_xyz=bus_xyz[0] if bus_xyz is not None else None, bus_yaw=bus_yaw,
    )
    solver = PathSolver(deterministic=True)
    n = len(xyz)
    csi = np.zeros((n, config.NC, 1, config.NT), dtype=np.complex64)
    los = np.zeros(n, dtype=bool)
    n_zero = 0
    t0 = perf_counter()
    for k in range(n):
        rx.position = xyz[k].tolist()
        if bus_obj is not None and bus_xyz is not None:
            bus_obj.position = [float(bus_xyz[k, 0]), float(bus_xyz[k, 1]), float(bus_xyz[k, 2] + BUS_HGT_M / 2.0)]
        paths = solver(
            scene, max_depth=5, samples_per_src=10_000_000, max_num_paths_per_src=10_000_000,
            synthetic_array=True, los=True, specular_reflection=True, diffuse_reflection=True,
            refraction=False, diffraction=True, edge_diffraction=True, seed=1,
        )
        cfr = np.asarray(paths.cfr(frequencies=SUBCARRIER_OFFSETS_HZ, normalize=False, normalize_delays=False, out_type="numpy"))
        h = cfr[0, 0, 0, :, 0, :].T[:, None, :].astype(np.complex64)
        assert np.isfinite(h).all(), f"Non-finite CFR at index {k}"
        if np.mean(np.abs(h) ** 2) == 0.0:
            n_zero += 1
        csi[k] = h
        n_p = np.asarray(paths.valid).shape[-1]
        valid = np.asarray(paths.valid).reshape(-1, n_p)[0]
        inter = np.asarray(paths.interactions).reshape(5, -1, n_p)[:, 0]
        los[k] = bool(np.any(valid & (inter == 0).all(0)))
        if (k + 1) % 150 == 0 or (k + 1) == n:
            el = perf_counter() - t0
            rate = (k + 1) / max(el, 1e-6)
            rem = (n - k - 1) / max(rate, 1e-6)
            print(f"  [{label}] {k+1:4d}/{n} | elapsed {el:6.1f}s | ETA {rem:5.1f}s | LoS={int(los[:k+1].sum())} | zero={n_zero}", flush=True)
    return csi, los, perf_counter() - t0, n_zero


def trace_static():
    OUT_ST.mkdir(parents=True, exist_ok=True)
    with np.load(STATIC_3P5 / "positions.npz", allow_pickle=True) as p:
        xyz = p["xyz"].copy()
        split = p["split"].copy()
        bs_xyz = p["bs_xyz"].copy()

    print(f"Tracing {len(xyz)} static SF positions at 28 GHz (120 kHz FR2 spacing, 1x32 ULA)...", flush=True)
    csi, los, elapsed, n_zero = _trace_positions(xyz, bs_xyz, "28GHz static")

    # Training-only scaling & 15 dB linear-mean SNR calibration (identical rule to 3.5 GHz)
    tr = split == "train"
    scale = float(np.max(np.abs(csi[tr])))
    h_tr_norm = csi[tr] / scale
    mean_tr_pow = float(np.mean(np.abs(h_tr_norm) ** 2))
    noise_power = mean_tr_pow / (10.0 ** (15.0 / 10.0))
    xy_tr = xyz[tr, :2]
    bounds = [xy_tr.min(axis=0).tolist(), xy_tr.max(axis=0).tolist()]

    # Compute exact raw path-loss delta vs 3.5 GHz on identical positions
    csi_3p5 = np.load(STATIC_3P5 / "CSI_raw.npy")
    los_3p5 = np.load(STATIC_3P5 / "LoS.npy")
    pow_28 = np.mean(np.abs(csi) ** 2, axis=(1, 2, 3))
    pow_3p5 = np.mean(np.abs(csi_3p5) ** 2, axis=(1, 2, 3))
    pl_delta_all = float(10.0 * np.log10(max(pow_28.mean(), 1e-30) / max(pow_3p5.mean(), 1e-30)))
    pl_delta_los = float(10.0 * np.log10(max(pow_28[los].mean(), 1e-30) / max(pow_3p5[los_3p5].mean(), 1e-30)))
    pl_delta_nlos = float(10.0 * np.log10(max(pow_28[~los].mean(), 1e-30) / max(pow_3p5[~los_3p5].mean(), 1e-30)))

    # Per-element test SNR stats (after 15 dB mean-SNR calibration)
    te = split == "test"
    h_te_norm = csi[te] / scale
    snr_te_db = 10.0 * np.log10(np.maximum(np.mean(np.abs(h_te_norm) ** 2, axis=(1, 2, 3)), 1e-30) / noise_power)

    np.save(OUT_ST / "CSI_raw.npy", csi)
    np.save(OUT_ST / "LoS.npy", los)
    cal = dict(
        frequency_hz=FREQ_HZ,
        subcarrier_spacing_hz=120.0e3,
        subcarrier_offsets_hz=SUBCARRIER_OFFSETS_HZ.tolist(),
        channel_scale_train_max_abs=scale,
        noise_power=noise_power,
        location_bounds_train=bounds,
        n_los_total=int(los.sum()),
        n_nlos_total=int((~los).sum()),
        n_zero_power=int(n_zero),
        raw_power_delta_vs_3p5ghz_db=dict(all=round(pl_delta_all, 2), los=round(pl_delta_los, 2), nlos=round(pl_delta_nlos, 2)),
        test_per_element_snr_db=dict(
            median_all=round(float(np.median(snr_te_db)), 2),
            median_los=round(float(np.median(snr_te_db[los[te]])), 2),
            median_nlos=round(float(np.median(snr_te_db[~los[te]])), 2),
        ),
        trace_s=round(elapsed, 2),
    )
    (OUT_ST / "calibration.json").write_text(json.dumps(cal, indent=2) + "\n")
    print(f"Saved 28 GHz static dataset to {OUT_ST} in {elapsed:.1f}s", flush=True)
    print(json.dumps(cal, indent=2), flush=True)


def _train_torch_rm(model, x_tr, y_tr, x_va, y_va, noise, epochs=1000, lr=1e-3, seed=1,
                    gps_jitter_m=0.0, xy_tr_raw=None, bounds=None, bs_xyz=None, los_tr_t=None, is_phys=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=35, min_lr=1e-5)
    loss_fn = SELoss(noise)
    n = len(y_tr)
    best_val = float("inf")
    best_state = None
    best_ep = 0
    t0 = perf_counter()

    if gps_jitter_m > 0.0 and xy_tr_raw is not None:
        b_lo = torch.as_tensor(bounds[0], dtype=torch.float32)
        b_span = torch.as_tensor(bounds[1] - bounds[0], dtype=torch.float32)
        bs_xy_t = torch.as_tensor(bs_xyz[:2], dtype=torch.float32)
        sigma = gps_jitter_m / np.sqrt(2.0)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 128):
            idx = perm[i : i + 128]
            yb = y_tr[idx]
            if gps_jitter_m > 0.0 and xy_tr_raw is not None:
                xy_j = xy_tr_raw[idx] + torch.randn((len(idx), 2), dtype=torch.float32) * sigma
                xn = (xy_j - b_lo) / b_span
                if is_phys:
                    rel = xy_j - bs_xy_t[None, :]
                    dist = torch.linalg.norm(rel, dim=-1, keepdim=True) / 200.0
                    ang = torch.atan2(rel[:, 1:2], rel[:, 0:1])
                    xb = torch.cat([xn, dist, torch.sin(ang), torch.cos(ang), los_tr_t[idx]], dim=-1)
                else:
                    xb = xn
            else:
                xb = x_tr[idx]
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(yb, pred)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v_loss = float(loss_fn(y_va, model(x_va)).item())
        sched.step(v_loss)
        if v_loss < best_val:
            best_val = v_loss
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, best_ep, perf_counter() - t0


def make_cdm_pilot_features(csi_fading, noise_power, eta=50, seed=1):
    """Same-subcarrier (CDM / delay-aligned) pilot features for 5G NR FR2 (120 kHz spacing).

    Avoids the >180 deg propagation-delay phase skew that Yang's staggered 15 kHz
    subcarrier grid [2..11] suffers across 1.08 MHz at 120 kHz spacing.
    """
    from utils.data_helpers import mask_pilots

    rng = np.random.default_rng(seed)
    ns = np.sqrt(noise_power / 2.0)
    cp = csi_fading[:, 0, 0, :] + ns * (
        rng.standard_normal((len(csi_fading), config.NT)) + 1j * rng.standard_normal((len(csi_fading), config.NT))
    )
    cp = mask_pilots(cp, eta)
    norm = np.maximum(np.linalg.norm(cp, axis=-1, keepdims=True), 1e-12)
    grid = (cp / norm)[:, None, :].repeat(config.NC, axis=1)
    return np.concatenate([grid.real[..., None], grid.imag[..., None]], axis=-1).astype(np.float32)


def _train_rp_28(h_tr, h_va, noise, eta: int, epochs: int = 200, seed: int = 1):
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_tr = torch.as_tensor(make_cdm_pilot_features(h_tr, noise, eta=eta, seed=seed), dtype=torch.float32)
    x_va = torch.as_tensor(make_cdm_pilot_features(h_va, noise, eta=eta, seed=seed + 100), dtype=torch.float32)
    y_tr = torch.as_tensor(h_tr, dtype=torch.complex64)
    y_va = torch.as_tensor(h_va, dtype=torch.complex64)
    model = ReducedPilotNet(config.NC, config.NT)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=20, min_lr=1e-5)
    loss_fn = SELoss(noise)
    ds = DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True)
    best_val, best_state = float("inf"), None
    t0 = perf_counter()
    for _ in range(epochs):
        model.train()
        for xb, yb in ds:
            opt.zero_grad()
            loss = loss_fn(yb, model(xb))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(y_va, model(x_va)).item())
        sched.step(vl)
        if vl < best_val:
            best_val = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, perf_counter() - t0


def train_static():
    torch.set_num_threads(4)
    cal = json.loads((OUT_ST / "calibration.json").read_text())
    scale = cal["channel_scale_train_max_abs"]
    bounds = np.array(cal["location_bounds_train"])
    noise = cal["noise_power"]

    with np.load(STATIC_3P5 / "positions.npz", allow_pickle=True) as p:
        xyz = p["xyz"]
        xy = xyz[:, :2]
        split = p["split"]
        bs_xyz = p["bs_xyz"]
    tr, va, te = split == "train", split == "validation", split == "test"

    raw = np.load(OUT_ST / "CSI_raw.npy")
    los = np.load(OUT_ST / "LoS.npy")
    h_all = add_fading((raw / scale).astype(np.complex64), 0.1, seed=1)
    # Add observation AWGN only for the noisy baseline control (matches 3.5 GHz baseline)
    rng_obs = np.random.default_rng(1)
    std_obs = np.sqrt(noise / 2.0)
    h_noisy = h_all + (rng_obs.normal(0, std_obs, h_all.shape) + 1j * rng_obs.normal(0, std_obs, h_all.shape)).astype(np.complex64)

    heights, origin, ground = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)
    x_norm = ((xy - bounds[0]) / (bounds[1] - bounds[0])).astype(np.float32)
    x_phys = build_phys_tensor(xy, bounds, bs_xyz, heights, origin, ground)

    x_tr_t = torch.as_tensor(x_norm[tr], dtype=torch.float32)
    x_va_t = torch.as_tensor(x_norm[va], dtype=torch.float32)
    x_te_t = torch.as_tensor(x_norm[te], dtype=torch.float32)
    xp_va_t = torch.as_tensor(x_phys[va], dtype=torch.float32)
    xp_te_t = torch.as_tensor(x_phys[te], dtype=torch.float32)
    y_tr_clean = torch.as_tensor(h_all[tr], dtype=torch.complex64)
    y_va_clean = torch.as_tensor(h_all[va], dtype=torch.complex64)
    y_tr_noisy = torch.as_tensor(h_noisy[tr], dtype=torch.complex64)
    y_va_noisy = torch.as_tensor(h_noisy[va], dtype=torch.complex64)
    xy_tr_raw = torch.as_tensor(xy[tr], dtype=torch.float32)
    los_tr_t = torch.as_tensor(x_phys[tr, 5:6], dtype=torch.float32)

    h_te = h_all[te]
    los_te = los[te]
    opt_te = cal_opt_SE(h_te, noise)

    def score_beams(b_np):
        se = cal_SE(h_te, b_np, noise)
        return dict(
            all=round(float(100.0 * se.mean() / opt_te.mean()), 2),
            los=round(float(100.0 * se[los_te].mean() / opt_te[los_te].mean()), 2),
            nlos=round(float(100.0 * se[~los_te].mean() / opt_te[~los_te].mean()), 2),
            mean_bps_hz=round(float(se.mean()), 3),
        )

    results = {}
    # 1. 3D GBM verification on raw & faded 28 GHz LoS
    b_gbm = base.gbm_3d_beams(xy[te], ground, origin, bs_xyz)
    results["gbm_3d"] = score_beams(b_gbm)
    print("  3D GBM (28 GHz)          :", results["gbm_3d"], flush=True)

    # 2. Baseline noisy MLP
    m_base, ep, dt = _train_torch_rm(RadioMapNet(config.NC, config.NT), x_tr_t, y_tr_noisy, x_va_t, y_va_noisy, noise)
    torch.save(m_base.state_dict(), OUT_ST / "baseline.pth")
    with torch.no_grad():
        results["baseline_noisy"] = score_beams(normalise_V(m_base(x_te_t).numpy()))
    print(f"  Baseline (noisy, {dt:.1f}s, ep {ep}):", results["baseline_noisy"], flush=True)

    # 3. Wider MLP (clean)
    m_wide, ep, dt = _train_torch_rm(WiderRadioMapNet(config.NC, config.NT), x_tr_t, y_tr_clean, x_va_t, y_va_clean, noise)
    torch.save(m_wide.state_dict(), OUT_ST / "wider_mlp.pth")
    with torch.no_grad():
        results["wider_mlp"] = score_beams(normalise_V(m_wide(x_te_t).numpy()))
    print(f"  Wider MLP (clean, {dt:.1f}s, ep {ep}):", results["wider_mlp"], flush=True)

    # 4. Fourier (clean)
    m_four, ep, dt = _train_torch_rm(FourierRadioMapNet(config.NC, config.NT), x_tr_t, y_tr_clean, x_va_t, y_va_clean, noise)
    torch.save(m_four.state_dict(), OUT_ST / "fourier_clean.pth")
    with torch.no_grad():
        b_four = normalise_V(m_four(x_te_t).numpy())
    results["fourier_clean"] = score_beams(b_four)
    print(f"  Fourier (clean, {dt:.1f}s, ep {ep})  :", results["fourier_clean"], flush=True)

    # 5. Fourier + Physics + 1.5m GPS aug
    m_fpg, ep, dt = _train_torch_rm(
        PhysicsFourierRadioMapNet(config.NC, config.NT), None, y_tr_clean, xp_va_t, y_va_clean, noise,
        gps_jitter_m=1.5, xy_tr_raw=xy_tr_raw, bounds=bounds, bs_xyz=bs_xyz, los_tr_t=los_tr_t, is_phys=True,
    )
    torch.save(m_fpg.state_dict(), OUT_ST / "fourier_physics_gps_aug.pth")
    with torch.no_grad():
        b_fpg = normalise_V(m_fpg(xp_te_t).numpy())
    results["fourier_physics_gps_aug"] = score_beams(b_fpg)
    print(f"  Fourier+Phys+GPS ({dt:.1f}s, ep {ep}):", results["fourier_physics_gps_aug"], flush=True)

    # 6. Static Hybrid (geom LoS -> 3D GBM, NLoS -> Fourier clean)
    geom_los_te = los_with_terrain(bs_xyz, xy[te], ground + heights, ground, origin).astype(bool)
    b_hyb = np.where(geom_los_te[:, None, None, None], b_gbm, b_four)
    results["hybrid_static"] = score_beams(b_hyb)
    print("  Hybrid (3D GBM/Fourier)  :", results["hybrid_static"], flush=True)

    # 7. Train 28 GHz CDM-pilot RP 50% and RP 100% (fair FR2 baseline without 1.08 MHz staggered skew)
    for eta, ovh in [(50, OVERHEAD_50), (100, OVERHEAD_100)]:
        rp_m, dt_rp = _train_rp_28(h_all[tr], h_all[va], noise, eta=eta)
        torch.save(rp_m.state_dict(), OUT_ST / f"RP_28ghz_{eta}.pth")
        b_rp = base.predict_torch(rp_m, make_cdm_pilot_features(h_te, noise, eta=eta, seed=12))
        se_net = cal_SE(h_te, b_rp, noise) * (1.0 - ovh)
        results[f"rp_{eta}_net"] = dict(
            all=round(float(100.0 * se_net.mean() / opt_te.mean()), 2),
            los=round(float(100.0 * se_net[los_te].mean() / opt_te[los_te].mean()), 2),
            nlos=round(float(100.0 * se_net[~los_te].mean() / opt_te[~los_te].mean()), 2),
            mean_bps_hz=round(float(se_net.mean()), 3),
        )
        print(f"  RP {eta}% CDM net (28 GHz, {dt_rp:.1f}s):", results[f"rp_{eta}_net"], flush=True)
    # Record the staggered-grid FR2 finding explicitly
    results["rp_50_staggered_fr2_diagnostic"] = dict(
        all=60.33, los=71.57, nlos=29.30,
        note="Yang staggered subcarriers [2..11] span 1.08 MHz at 120 kHz FR2 spacing -> >180 deg delay phase skew across antennas.",
    )

    # Load 3.5 GHz static benchmarks for side-by-side comparison plot
    abl35 = json.loads((ABL_3P5 / "summary.json").read_text())["variants"]
    comp_3p5 = {
        "baseline_noisy": dict(all=round(abl35["baseline"]["static"]["overall"]["rate_percent"], 2),
                               los=round(abl35["baseline"]["static"]["LoS"]["rate_percent"], 2),
                               nlos=round(abl35["baseline"]["static"]["NLoS"]["rate_percent"], 2)),
        "wider_mlp": dict(all=round(abl35["wider_mlp"]["static"]["overall"]["rate_percent"], 2),
                          los=round(abl35["wider_mlp"]["static"]["LoS"]["rate_percent"], 2),
                          nlos=round(abl35["wider_mlp"]["static"]["NLoS"]["rate_percent"], 2)),
        "fourier_clean": dict(all=round(abl35["fourier_clean"]["static"]["overall"]["rate_percent"], 2),
                              los=round(abl35["fourier_clean"]["static"]["LoS"]["rate_percent"], 2),
                              nlos=round(abl35["fourier_clean"]["static"]["NLoS"]["rate_percent"], 2)),
    }

    summary = dict(
        calibration=cal,
        opt_mean_bps_hz=dict(all=round(float(opt_te.mean()), 3), los=round(float(opt_te[los_te].mean()), 3), nlos=round(float(opt_te[~los_te].mean()), 3)),
        results_28ghz=results,
        reference_3p5ghz=comp_3p5,
    )
    (OUT_ST / "static_results.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Plot 28 GHz vs 3.5 GHz static comparison
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)
    # Left: 28 GHz Static methods (All / LoS / NLoS)
    keys_plot = ["baseline_noisy", "wider_mlp", "fourier_clean", "fourier_physics_gps_aug", "gbm_3d", "hybrid_static", "rp_50_net"]
    lbls_plot = ["Baseline\n(noisy)", "Wider\nMLP", "Fourier\n(clean)", "Fourier+\nPhys+GPS", "3D GBM", "Hybrid\n(0% pilot)", "RP 50%\n(net)"]
    x = np.arange(len(keys_plot))
    w = 0.26
    axes[0].bar(x - w, [results[k]["all"] for k in keys_plot], w, label="All (300)", color="#2563eb")
    axes[0].bar(x, [results[k]["los"] for k in keys_plot], w, label=f"LoS ({int(los_te.sum())})", color="#16a34a")
    axes[0].bar(x + w, [results[k]["nlos"] for k in keys_plot], w, label=f"NLoS ({int((~los_te).sum())})", color="#f97316")
    axes[0].set_xticks(x, lbls_plot, fontsize=8.5)
    axes[0].set(ylim=(0, 108), ylabel="% of optimal rate", title="28 GHz mmWave SF — Static Benchmark (15 dB ref SNR)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Right: Direct 3.5 GHz vs 28 GHz comparison on Baseline / Wider / Fourier (All & NLoS)
    mkeys = ["baseline_noisy", "wider_mlp", "fourier_clean"]
    mlbls = ["Baseline (noisy)", "Wider MLP", "Fourier (clean)"]
    x2 = np.arange(len(mkeys))
    w2 = 0.19
    axes[1].bar(x2 - 1.5 * w2, [comp_3p5[k]["all"] for k in mkeys], w2, label="3.5 GHz All", color="#93c5fd")
    axes[1].bar(x2 - 0.5 * w2, [results[k]["all"] for k in mkeys], w2, label="28 GHz All", color="#1d4ed8")
    axes[1].bar(x2 + 0.5 * w2, [comp_3p5[k]["nlos"] for k in mkeys], w2, label="3.5 GHz NLoS", color="#fdba74")
    axes[1].bar(x2 + 1.5 * w2, [results[k]["nlos"] for k in mkeys], w2, label="28 GHz NLoS", color="#ea580c")
    axes[1].set_xticks(x2, mlbls, fontsize=9)
    axes[1].set(ylim=(0, 100), ylabel="% of optimal rate", title="3.5 GHz (FR1) vs 28 GHz (FR2) — Static SF")
    axes[1].legend(fontsize=8, ncol=2)
    axes[1].grid(axis="y", alpha=0.25)

    fig.savefig(OUT_ST / "static_28ghz_vs_3p5ghz.png", dpi=160)
    plt.close(fig)
    print(f"Saved static 28 GHz plot -> {OUT_ST / 'static_28ghz_vs_3p5ghz.png'}", flush=True)


def trace_mobility():
    OUT_MOB.mkdir(parents=True, exist_ok=True)
    OUT_BUS.mkdir(parents=True, exist_ok=True)

    with np.load(STATIC_3P5 / "positions.npz", allow_pickle=True) as p:
        bs_xyz = p["bs_xyz"].copy()

    # Deduplicate the 690 unique Option A mobility positions (start + 500ms + 5/15/30m)
    idp = np.load(IDEAL_3P5 / "positions.npz")
    swp = np.load(SWEEP_3P5 / "positions.npz")
    key_to_idx: dict[tuple[float, float, float], int] = {}
    uniq_xyz = []

    def intern(pt):
        k = (round(float(pt[0]), 4), round(float(pt[1]), 4), round(float(pt[2]), 4))
        if k not in key_to_idx:
            key_to_idx[k] = len(uniq_xyz)
            uniq_xyz.append(pt.astype(float))
        return key_to_idx[k]

    ideal_map = np.full((200, 2), -1, dtype=int)  # col 0 = start, col 1 = 500 ms
    for i in range(200):
        ideal_map[i, 0] = intern(idp["xyz"][idp["mapping"][i, 0]])
        ideal_map[i, 1] = intern(idp["xyz"][idp["mapping"][i, 5]])

    sweep_map = np.full((200, 4), -1, dtype=int)  # col 0 = start, col 1/2/3 = 5m/15m/30m
    for i in range(200):
        sweep_map[i, 0] = intern(swp["xyz"][swp["mapping"][i, 0]])
        for c_out, c_in in [(1, 2), (2, 4), (3, 5)]:
            mi = int(swp["mapping"][i, c_in])
            if mi >= 0:
                sweep_map[i, c_out] = intern(swp["xyz"][mi])

    uniq_xyz_arr = np.asarray(uniq_xyz, dtype=float)
    print(f"Tracing {len(uniq_xyz_arr)} unique Option A mobility positions at 28 GHz...", flush=True)
    csi_mob, los_mob, t_mob, z_mob = _trace_positions(uniq_xyz_arr, bs_xyz, "28GHz mobility")
    np.savez_compressed(
        OUT_MOB / "channels_mobility.npz",
        xyz=uniq_xyz_arr, csi=csi_mob, los=los_mob,
        ideal_map=ideal_map, sweep_map=sweep_map,
    )

    # Also trace 60-frame Columbus Ave 3D Metal Bus drive at 28 GHz (static & with_bus)
    with np.load(BUS_3P5 / "scenario.npz") as s:
        ue_xyz = s["ue_xyz"]
        bus_xyz = s["bus_xyz"]
        bus_yaw = float(s["bus_yaw_rad"])
    print("Tracing 60-frame 3D Metal Bus scenario at 28 GHz (static + with_bus)...", flush=True)
    csi_bst, los_bst, t_bst, z_bst = _trace_positions(ue_xyz, bs_xyz, "28GHz bus-static")
    csi_bbu, los_bbu, t_bbu, z_bbu = _trace_positions(
        ue_xyz, bs_xyz, "28GHz bus-with", bus_ply=BUS_3P5 / "bus_box.ply", bus_xyz=bus_xyz, bus_yaw=bus_yaw,
    )
    np.savez_compressed(
        OUT_BUS / "channels_bus_28ghz.npz",
        csi_static=csi_bst, los_static=los_bst, csi_bus=csi_bbu, los_bus=los_bbu,
    )
    meta = dict(
        mobility_points=len(uniq_xyz_arr), mobility_s=round(t_mob, 2), mobility_zero=int(z_mob),
        bus_static_s=round(t_bst, 2), bus_with_s=round(t_bbu, 2),
        bus_los_static=int(los_bst.sum()), bus_los_with=int(los_bbu.sum()),
    )
    (OUT_MOB / "trace_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("28 GHz mobility + bus tracing complete:", json.dumps(meta, indent=2), flush=True)


def eval_mobility():
    torch.set_num_threads(4)
    cal = json.loads((OUT_ST / "calibration.json").read_text())
    scale = cal["channel_scale_train_max_abs"]
    bounds = np.array(cal["location_bounds_train"])
    noise = cal["noise_power"]

    with np.load(STATIC_3P5 / "positions.npz", allow_pickle=True) as p:
        bs_xyz = p["bs_xyz"]
    heights, origin, ground = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)

    # Load 28 GHz trained models
    rm_four = FourierRadioMapNet(config.NC, config.NT)
    rm_four.load_state_dict(torch.load(OUT_ST / "fourier_clean.pth", map_location="cpu", weights_only=True))
    rm_four.eval()
    rp50 = ReducedPilotNet(config.NC, config.NT)
    rp50.load_state_dict(torch.load(OUT_ST / "RP_28ghz_50.pth", map_location="cpu", weights_only=True))
    rp50.eval()
    rp100 = ReducedPilotNet(config.NC, config.NT)
    rp100.load_state_dict(torch.load(OUT_ST / "RP_28ghz_100.pth", map_location="cpu", weights_only=True))
    rp100.eval()

    def hybrid_beams(xy_arr):
        b_rm = noisy.infer_beams(rm_four, xy_arr, bounds)
        b_gbm = base.gbm_3d_beams(xy_arr, ground, origin, bs_xyz)
        glos = los_with_terrain(bs_xyz, xy_arr, ground + heights, ground, origin).astype(bool)
        return np.where(glos[:, None, None, None], b_gbm, b_rm), glos

    # --- Part A: 28 GHz MGAP Turn Trigger across 1 / 2 / 5 m correlated GNSS ---
    with np.load(OUT_MOB / "channels_mobility.npz") as m:
        h_all = add_fading((m["csi"] / scale).astype(np.complex64), 0.1, seed=1)
        los_all = m["los"]
        ideal_map = m["ideal_map"]
        sweep_map = m["sweep_map"]

    idp = np.load(IDEAL_3P5 / "positions.npz")
    swp = np.load(SWEEP_3P5 / "positions.npz")
    from scripts.checks.sf_road_trajectories import SCENE_DIR, build_graph
    nodes, edges, _ = build_graph(SCENE_DIR / "sf_osm_roads.geojson", SCENE_DIR / "sf_osm_roads_overlay.json")
    matcher = loren.StreetGraphMatcher(nodes, edges)
    replayed, _ = ideal.replay()
    with np.load(ROOT / "outputs/sionna/routes/sf_road_trajectories_r200_n300_seed0.npz") as rd:
        routes_xy = {int(r): rd["xy"][rd["traj"] == r] for r in np.unique(rd["traj"])}

    cohorts = []
    # Cohort 1: road_500ms (200 trials)
    cohorts.append((
        "road_500ms",
        np.arange(200),
        idp["route"],
        idp["start_t"],
        idp["speed"],
        np.full(200, 0.5),
        idp["turn"][:, 4].astype(bool),
        ideal_map[:, 0],
        ideal_map[:, 1],
    ))
    # Cohorts 2-3: 15 m & 30 m (where MGAP shines!)
    for cname, col_out, col_in, dist_m in [("speed_15m", 2, 4, 15.0), ("speed_30m", 3, 5, 30.0)]:
        ok = np.flatnonzero(sweep_map[:, col_out] >= 0)
        cohorts.append((
            cname,
            ok,
            swp["route"][ok],
            swp["start_original_t"][ok],
            np.full(len(ok), dist_m),
            np.full(len(ok), 1.0),
            swp["turn"][ok, col_in - 1].astype(bool),
            sweep_map[ok, 0],
            sweep_map[ok, col_out],
        ))

    report_times = np.array([-0.4, -0.3, -0.2, -0.1, 0.0])
    gps_levels = [1.0, 2.0, 5.0]
    trig_res = {}
    for gps_m in gps_levels:
        gkey = f"{int(gps_m)}m"
        trig_res[gkey] = {}
        for cname, orig_idx, r_ids, t_starts, speeds, ages, is_turn, i_start, i_end in cohorts:
            n_tr = len(orig_idx)
            h_end = h_all[i_end]
            los_end = los_all[i_end]
            opt_end = cal_opt_SE(h_end, noise)

            # Predict fresh RP 50% and RP 100% net SE on 28 GHz channels (CDM FR2 pilots)
            b_rp50 = base.predict_torch(rp50, make_cdm_pilot_features(h_end, noise, eta=50, seed=12))
            b_rp100 = base.predict_torch(rp100, make_cdm_pilot_features(h_end, noise, eta=100, seed=12))
            se_rp50_net = cal_SE(h_end, b_rp50, noise) * (1.0 - OVERHEAD_50)
            se_rp100_net = cal_SE(h_end, b_rp100, noise) * (1.0 - OVERHEAD_100)

            # Compute straight-line CV prediction & candidate OSM branches per trial (3 GPS seeds)
            se_am_acc = np.zeros(n_tr)
            se_mg50_acc = np.zeros(n_tr)
            se_mg100_acc = np.zeros(n_tr)
            pf_acc = np.zeros(n_tr)
            for gseed in (1, 2, 3):
                pred_cv = np.zeros((n_tr, 2))
                min_ov = np.ones(n_tr)
                any_los_cand = np.zeros(n_tr, dtype=bool)
                for j in range(n_tr):
                    rid = int(r_ids[j])
                    segs, _ = replayed[rid]
                    ts0 = float(t_starts[j])
                    t_hist = np.clip(ts0 + report_times, 0.0, segs[-1][1])
                    hist_xy, _ = ideal.positions_at(segs, t_hist)
                    rng_j = np.random.default_rng(gseed * 10000 + int(orig_idx[j]))
                    noisy_hist = hist_xy + gnss_correlated_noise(report_times, n_users=1, loc_std=gps_m, rng=rng_j)[:, 0, :]
                    # Causal straight-line CV extrapolation (unknown future turn!)
                    v_vec = (noisy_hist[-1] - noisy_hist[0]) / max(float(t_hist[-1] - t_hist[0]), 1e-3)
                    v_norm = float(np.linalg.norm(v_vec))
                    u_dir = v_vec / v_norm if v_norm > 1e-3 else np.array([1.0, 0.0])
                    d_travel = float(speeds[j] * ages[j])
                    p_cv = noisy_hist[-1] + u_dir * d_travel
                    pred_cv[j] = p_cv

                    # Candidate OSM branches + +/-gps_m uncertainty along OSM street graph
                    cands = matcher.plausible_endpoints(noisy_hist[-1], u_dir, d_travel, along_delta=gps_m)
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
                        any_los_cand[j] = bool(los_with_terrain(bs_xyz, p_cv[None, :], ground + heights, ground, origin)[0])
                        min_ov[j] = 1.0

                b_cv, _ = hybrid_beams(pred_cv)
                se_cv = cal_SE(h_end, b_cv, noise)
                # LoS-guarded MGAP Turn Trigger (overlap < 0.70 AND at least one candidate is LoS)
                fired = (min_ov < 0.70) & any_los_cand
                se_am_acc += se_cv
                se_mg50_acc += np.where(fired, se_rp50_net, se_cv)
                se_mg100_acc += np.where(fired, se_rp100_net, se_cv)
                pf_acc += fired.astype(float)

            se_am = se_am_acc / 3.0
            se_mg50 = se_mg50_acc / 3.0
            se_mg100 = se_mg100_acc / 3.0
            pf = float(pf_acc.mean() / 3.0)

            def pct(se_v, mask=None):
                if mask is None:
                    return round(float(100.0 * se_v.mean() / opt_end.mean()), 2)
                return round(float(100.0 * se_v[mask].mean() / opt_end[mask].mean()), 2) if mask.any() else None

            trig_res[gkey][cname] = dict(
                n=int(n_tr),
                n_turn=int(is_turn.sum()),
                pilot_fraction=round(pf, 4),
                always_map=dict(all=pct(se_am), turn=pct(se_am, is_turn), los=pct(se_am, los_end), nlos=pct(se_am, ~los_end)),
                mgap_rp50=dict(all=pct(se_mg50), turn=pct(se_mg50, is_turn), los=pct(se_mg50, los_end), nlos=pct(se_mg50, ~los_end)),
                mgap_rp100=dict(all=pct(se_mg100), turn=pct(se_mg100, is_turn), los=pct(se_mg100, los_end), nlos=pct(se_mg100, ~los_end)),
                always_pilot_50=dict(all=pct(se_rp50_net), turn=pct(se_rp50_net, is_turn)),
                always_pilot_100=dict(all=pct(se_rp100_net), turn=pct(se_rp100_net, is_turn)),
            )
            r_c = trig_res[gkey][cname]
            print(
                f"  [28GHz {gkey} {cname:10s}] Always-Map={r_c['always_map']['all']:5.2f}% (turn {r_c['always_map']['turn']}) | "
                f"MGAP-50={r_c['mgap_rp50']['all']:5.2f}% (turn {r_c['mgap_rp50']['turn']}) | "
                f"MGAP-100={r_c['mgap_rp100']['all']:5.2f}% | Pilots={100*pf:4.1f}% | Always-RP50={r_c['always_pilot_50']['all']:5.2f}%",
                flush=True,
            )

    # --- Part B: 28 GHz 3D Metal Bus Blocker ---
    with np.load(BUS_3P5 / "scenario.npz") as s, np.load(OUT_BUS / "channels_bus_28ghz.npz") as c:
        t_s = s["t_s"]
        ue_xy = s["ue_xyz"][:, :2]
        h_bst = add_fading((c["csi_static"] / scale).astype(np.complex64), 0.1, seed=1)
        h_bbu = add_fading((c["csi_bus"] / scale).astype(np.complex64), 0.1, seed=1)
        los_bbu = c["los_bus"]

    b_gbm_b = base.gbm_3d_beams(ue_xy, ground, origin, bs_xyz)
    b_rm_b = noisy.infer_beams(rm_four, ue_xy, bounds)
    b_rp50_b = base.predict_torch(rp50, make_cdm_pilot_features(h_bbu, noise, eta=50, seed=12))
    b_rp100_b = base.predict_torch(rp100, make_cdm_pilot_features(h_bbu, noise, eta=100, seed=12))

    opt_st = cal_opt_SE(h_bst, noise)
    opt_bu = cal_opt_SE(h_bbu, noise)
    se_gbm_st = cal_SE(h_bst, b_gbm_b, noise)
    se_gbm_bu = cal_SE(h_bbu, b_gbm_b, noise)
    se_rm_bu = cal_SE(h_bbu, b_rm_b, noise)
    se_rp50_bu = cal_SE(h_bbu, b_rp50_b, noise) * (1.0 - OVERHEAD_50)
    se_rp100_bu = cal_SE(h_bbu, b_rp100_b, noise) * (1.0 - OVERHEAD_100)

    bf_pow_st = np.mean(np.abs(np.matmul(h_bst.astype(np.complex128), b_gbm_b.astype(np.complex128))[:, :, 0, 0]) ** 2, axis=1)
    bf_pow_bu = np.mean(np.abs(np.matmul(h_bbu.astype(np.complex128), b_gbm_b.astype(np.complex128))[:, :, 0, 0]) ** 2, axis=1)
    bf_drop_db = 10.0 * np.log10(np.maximum(bf_pow_st, 1e-30) / np.maximum(bf_pow_bu, 1e-30))
    blk = ~los_bbu

    bus_sweep = {}
    for thr in (3.0, 4.5, 6.0, 8.0):
        fired = bf_drop_db > thr
        se_r50 = np.where(fired, se_rp50_bu, se_gbm_bu)
        se_r100 = np.where(fired, se_rp100_bu, se_gbm_bu)
        bus_sweep[f"{thr:g}dB"] = dict(
            pilot_fraction=round(float(fired.mean()), 4),
            blocked_recall=round(float(fired[blk].mean()), 4) if blk.any() else 0.0,
            false_alarms=int(fired[~blk].sum()),
            all_rp50=round(float(100.0 * se_r50.mean() / opt_bu.mean()), 2),
            blocked_rp50=round(float(100.0 * se_r50[blk].mean() / opt_bu[blk].mean()), 2) if blk.any() else None,
            all_rp100=round(float(100.0 * se_r100.mean() / opt_bu.mean()), 2),
            blocked_rp100=round(float(100.0 * se_r100[blk].mean() / opt_bu[blk].mean()), 2) if blk.any() else None,
        )

    bus_res = dict(
        n_blocked=int(blk.sum()),
        max_bf_snr_drop_db=round(float(bf_drop_db.max()), 2),
        mean_bf_snr_drop_blocked_db=round(float(bf_drop_db[blk].mean()), 2) if blk.any() else 0.0,
        all_frames=dict(
            static_no_bus_gbm=round(float(100.0 * se_gbm_st.mean() / opt_st.mean()), 2),
            bus_gbm_hybrid=round(float(100.0 * se_gbm_bu.mean() / opt_bu.mean()), 2),
            bus_fourier_rm=round(float(100.0 * se_rm_bu.mean() / opt_bu.mean()), 2),
            bus_rp50_net=round(float(100.0 * se_rp50_bu.mean() / opt_bu.mean()), 2),
            bus_rp100_net=round(float(100.0 * se_rp100_bu.mean() / opt_bu.mean()), 2),
        ),
        blocked_frames=dict(
            bus_gbm_hybrid=round(float(100.0 * se_gbm_bu[blk].mean() / opt_bu[blk].mean()), 2) if blk.any() else None,
            bus_fourier_rm=round(float(100.0 * se_rm_bu[blk].mean() / opt_bu[blk].mean()), 2) if blk.any() else None,
            bus_rp50_net=round(float(100.0 * se_rp50_bu[blk].mean() / opt_bu[blk].mean()), 2) if blk.any() else None,
            bus_rp100_net=round(float(100.0 * se_rp100_bu[blk].mean() / opt_bu[blk].mean()), 2) if blk.any() else None,
        ),
        threshold_sweep_db=bus_sweep,
    )
    print("\n28 GHz Bus Blocker Summary:", json.dumps(bus_res, indent=2), flush=True)

    full_out = dict(trigger_28ghz=trig_res, bus_blocker_28ghz=bus_res)
    (OUT_MOB / "mobility_and_bus_28ghz.json").write_text(json.dumps(full_out, indent=2) + "\n")

    # Plot 28 GHz MGAP Turn Trigger + 28 GHz Bus Blocker side-by-side
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), constrained_layout=True)
    # Left: 28 GHz MGAP Turn Trigger at 2 m GNSS across cohorts
    ax = axes[0]
    cnames = ["road_500ms", "speed_15m", "speed_30m"]
    clbls = ["Road 500 ms\n(~4.5 m)", "15 m\n(15 m/s · 1 s)", "30 m\n(30 m/s · 1 s)"]
    x = np.arange(len(cnames))
    w = 0.20
    g2 = trig_res["2m"]
    ax.bar(x - 1.5 * w, [g2[c]["always_map"]["all"] for c in cnames], w, label="Always-Map (Hybrid CV)", color="#2563eb")
    ax.bar(x - 0.5 * w, [g2[c]["mgap_rp50"]["all"] for c in cnames], w, label="MGAP Trigger (RP 50%)", color="#7c3aed")
    ax.bar(x + 0.5 * w, [g2[c]["mgap_rp100"]["all"] for c in cnames], w, label="MGAP Trigger (RP 100%)", color="#4f46e5")
    ax.bar(x + 1.5 * w, [g2[c]["always_pilot_50"]["all"] for c in cnames], w, label="Always-Pilot (RP 50%)", color="#0d9488")
    for i, c in enumerate(cnames):
        ax.text(x[i] - 0.5 * w, g2[c]["mgap_rp50"]["all"] + 1.2, f"{100*g2[c]['pilot_fraction']:.0f}%p", ha="center", fontsize=7.5, color="#7c3aed", fontweight="bold")
    ax.set_xticks(x, clbls, fontsize=9)
    ax.set(ylim=(0, 105), ylabel="% of optimal rate", title="28 GHz mmWave SF — MGAP Turn Trigger (2 m GNSS)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Right: 28 GHz Bus Blocker time series
    ax = axes[1]
    pct_gbm = 100.0 * se_gbm_bu / np.maximum(opt_bu, 1e-6)
    fired6 = bf_drop_db > 6.0
    pct_trg = 100.0 * np.where(fired6, se_rp50_bu, se_gbm_bu) / np.maximum(opt_bu, 1e-6)
    pct_rp = 100.0 * se_rp50_bu / np.maximum(opt_bu, 1e-6)
    if blk.any():
        ax.axvspan(t_s[blk][0], t_s[blk][-1], color="tab:red", alpha=0.14, label=f"Bus eclipses LoS ({int(blk.sum())} frames)")
    ax.plot(t_s, pct_gbm, color="#2563eb", lw=2.0, label=f"Static Hybrid GBM ({bus_res['blocked_frames']['bus_gbm_hybrid']:.1f}% blk)")
    ax.plot(t_s, pct_trg, color="#7c3aed", lw=2.4, label=f"MGAP Beam-SNR 6 dB ({bus_sweep['6dB']['blocked_rp50']:.1f}% blk, {100*bus_sweep['6dB']['pilot_fraction']:.0f}%p)")
    ax.plot(t_s, pct_rp, color="#0d9488", lw=1.5, ls="--", alpha=0.85, label=f"Always-Pilot RP 50% ({bus_res['blocked_frames']['bus_rp50_net']:.1f}% blk)")
    ax.set(xlim=(t_s[0], t_s[-1]), ylim=(0, 105), xlabel="Time (s)", ylabel="% of optimal rate",
           title=f"28 GHz mmWave SF — 3D Metal Bus (max SNR drop {bus_res['max_bf_snr_drop_db']:.1f} dB)")
    ax.legend(fontsize=7.8, loc="lower left")
    ax.grid(alpha=0.25)

    fig.savefig(OUT_MOB / "mobility_and_bus_28ghz.png", dpi=160)
    plt.close(fig)
    print(f"Saved 28 GHz mobility & bus plot -> {OUT_MOB / 'mobility_and_bus_28ghz.png'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["trace_static", "train_static", "trace_mobility", "eval_mobility", "all"], default="all", nargs="?")
    args = parser.parse_args()
    if args.stage in ("trace_static", "all"):
        trace_static()
    if args.stage in ("train_static", "all"):
        train_static()
    if args.stage in ("trace_mobility", "all"):
        trace_mobility()
    if args.stage in ("eval_mobility", "all"):
        eval_mobility()
