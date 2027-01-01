"""Failsafe 3 (Unseen-Road OOD Guard) & Dynamic/Adaptive GNSS Report Age Evaluation.

Part 1 — Zero-Leakage Unseen-Street OOD Guard (Vallejo St & Powell St, n=272):
  - Trains fresh Fourier RM, RP 50%, and RP 100% strictly on the 1,028 non-held-out streets.
  - Evaluates MGAP Failsafe 3: 3D GBM in geometric LoS (0% pilots even on brand-new streets),
    and pure RP 100% in NLoS whenever min distance to surveyed training roads d_train > R_ood.
  - Verifies false-trigger rate on normal mapped roads (SF 300-point test split) and exports
    per-user unseen-street frames (with 32-antenna beam cones) for Web Explorer Tab 1.

Part 2 — Dynamic / Adaptive GNSS Report Age (2,700 Closed-Loop SF Frames):
  - Compares Fixed 0.2 / 0.5 / 1.0 / 2.0 Hz vs Adaptive (0.2 <-> 1.0 Hz) and (0.2 <-> 2.0 Hz)
    GNSS polling inside Unified MGAP (RP 100%) on the exact 3 x 30 s closed-loop drives.

Usage:
  arch -arm64 .venv/bin/python scripts/experiments/evaluate_sf_ood_and_adaptive_gnss.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config
from models.reduced_pilot import ReducedPilotNet
from scripts.experiments.ablate_sf_radio_map import FourierRadioMapNet
from scripts.checks.sf_los_map import los_with_terrain, rasterise_by_mesh
from scripts.checks.sf_osm_roads import scene_xml
from scripts.checks.sf_road_trajectories import build_graph
from scripts.experiments import (
    check_sf_rigour_and_physics as rigour,
    evaluate_mobility_sf_noisy as noisy,
    evaluate_sf_baselines as base,
    evaluate_sf_closed_loop as cl,
    evaluate_sf_loren_and_trigger as loren,
    evaluate_sf_mmwave_28ghz as mm28,
    evaluate_sf_trigger_robustness as trig,
)
from utils.metrics import SELoss, add_fading, cal_SE, cal_opt_SE, normalise_V
from utils.tracking import gnss_correlated_noise

STATIC = ROOT / "outputs/static/sf_r200_seed1_n1000"
CL_DIR = ROOT / "outputs/mobility/sf_closed_loop_seed1"
OUT = ROOT / "outputs/static/sf_ood_adaptive_gnss"
OVERHEAD_50 = 8.0 / 168.0
OVERHEAD_100 = 16.0 / 168.0


def _train_rp(h_tr, h_va, noise, eta, epochs=180):
    torch.manual_seed(1)
    np.random.seed(1)
    x_tr = torch.as_tensor(base.make_pilot_features(h_tr, noise, eta=eta, seed=1), dtype=torch.float32)
    x_va = torch.as_tensor(base.make_pilot_features(h_va, noise, eta=eta, seed=101), dtype=torch.float32)
    y_tr = torch.as_tensor(h_tr, dtype=torch.complex64)
    y_va = torch.as_tensor(h_va, dtype=torch.complex64)
    model = ReducedPilotNet(config.NC, config.NT)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=20, min_lr=1e-5)
    loss_fn = SELoss(noise)
    ds = DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True)
    best_vl, best_st = float("inf"), None
    for _ in range(epochs):
        model.train()
        for xb, yb in ds:
            opt.zero_grad()
            loss_fn(yb, model(xb)).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(y_va, model(x_va)).item())
        sched.step(vl)
        if vl < best_vl:
            best_vl = vl
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_st)
    model.eval()
    return model


def _cone_from_pattern(angles_deg, gain_norm, target_xy, bs_xy):
    rel = target_xy - bs_xy
    dist = float(np.hypot(rel[0], rel[1]))
    if dist < 1e-3:
        return None
    ue_ang = float(np.degrees(np.arctan2(rel[1], rel[0])))
    d_ang = ((angles_deg - ue_ang + 180.0) % 360.0) - 180.0
    vis = np.abs(d_ang) <= 90.0
    g_vis = np.where(vis, gain_norm, -1.0)
    pk_i = int(np.argmax(g_vis))
    pk_ang = float(angles_deg[pk_i])
    pk_g = float(gain_norm[pk_i])
    half = 0.5 * pk_g
    l_i, r_i = pk_i, pk_i
    n = len(gain_norm)
    while (pk_i - l_i) < n // 4 and gain_norm[(l_i - 1) % n] >= half:
        l_i -= 1
    while (r_i - pk_i) < n // 4 and gain_norm[(r_i + 1) % n] >= half:
        r_i += 1
    hw = max(2.2, min(14.0, 0.5 * (r_i - l_i)))
    return [round(pk_ang, 2), round(hw, 2)]


def run_ood_failsafe(force=False):
    cache = OUT / "ood_summary.json"
    if not force and cache.exists() and (OUT / "ood_web_bundle.json").exists():
        print("=== Part 1: Loaded cached Failsafe 3 OOD summary ===", flush=True)
        return json.loads(cache.read_text())
    print("=== Part 1: Failsafe 3 — Zero-Leakage Unseen-Street OOD Guard ===", flush=True)
    with np.load(STATIC / "positions.npz") as p:
        xy = p["xyz"][:, :2]
        bs_xyz = p["bs_xyz"]
        std_split = p["split"]
    raw_csi = np.load(STATIC / "CSI_raw.npy")
    los = np.load(STATIC / "LoS.npy")
    heights, origin, ground = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)

    # Reproduce exact held-out street split from check_sf_rigour_and_physics.py
    street_names = rigour.assign_street_names(xy)
    unique_names, counts = np.unique(street_names, return_counts=True)
    heldout_streets = []
    te_mask = np.zeros(len(xy), dtype=bool)
    for idx in np.argsort(-counts):
        name, cnt = str(unique_names[idx]), int(counts[idx])
        if name.startswith("unnamed_") or cnt > 160 or cnt < 45:
            continue
        m_st = street_names == name
        if los[m_st].sum() >= 5 and (~los[m_st]).sum() >= 5:
            heldout_streets.append(name)
            te_mask |= m_st
            if te_mask.sum() >= 250:
                break
    rem = np.flatnonzero(~te_mask)
    rem_perm = np.random.default_rng(42).permutation(rem)
    n_va = min(200, len(rem_perm) // 6)
    va_mask = np.zeros(len(xy), dtype=bool); va_mask[rem_perm[:n_va]] = True
    tr_mask = np.zeros(len(xy), dtype=bool); tr_mask[rem_perm[n_va:]] = True

    # Fit scale, noise, and bounds strictly on the 1,028 training points (zero leakage!)
    scale = float(np.max(np.abs(raw_csi[tr_mask])))
    h_all = add_fading((raw_csi / scale).astype(np.complex64), 0.1, seed=1)
    noise = float(np.mean(np.abs(h_all[tr_mask]) ** 2) / (10.0 ** (15.0 / 10.0)))
    bounds = np.vstack([xy[tr_mask].min(axis=0), xy[tr_mask].max(axis=0)])
    x_norm = ((xy - bounds[0]) / (bounds[1] - bounds[0])).astype(np.float32)

    t0 = perf_counter()
    m_four, _, dt_rm = mm28._train_torch_rm(
        FourierRadioMapNet(config.NC, config.NT),
        torch.as_tensor(x_norm[tr_mask], dtype=torch.float32),
        torch.as_tensor(h_all[tr_mask], dtype=torch.complex64),
        torch.as_tensor(x_norm[va_mask], dtype=torch.float32),
        torch.as_tensor(h_all[va_mask], dtype=torch.complex64),
        noise,
    )
    rp50 = _train_rp(h_all[tr_mask], h_all[va_mask], noise, eta=50)
    rp100 = _train_rp(h_all[tr_mask], h_all[va_mask], noise, eta=100)
    print(f"  Trained leak-free Fourier RM ({dt_rm:.1f}s) + RP 50% + RP 100% ({perf_counter() - t0:.1f}s total)", flush=True)

    # Evaluate on the 272 held-out unseen street points
    xy_te = xy[te_mask]
    h_te = h_all[te_mask]
    los_te = los[te_mask]
    opt_te = cal_opt_SE(h_te, noise)
    geom_los_te = los_with_terrain(bs_xyz, xy_te, ground + heights, ground, origin).astype(bool)
    d_train_te = cKDTree(xy[tr_mask]).query(xy_te)[0]

    with torch.no_grad():
        b_four = normalise_V(m_four(torch.as_tensor(x_norm[te_mask], dtype=torch.float32)).numpy())
    b_gbm = base.gbm_3d_beams(xy_te, ground, origin, bs_xyz)
    b_hyb = np.where(geom_los_te[:, None, None, None], b_gbm, b_four)
    b_rp50 = base.predict_torch(rp50, base.make_pilot_features(h_te, noise, eta=50, seed=12))
    b_rp100 = base.predict_torch(rp100, base.make_pilot_features(h_te, noise, eta=100, seed=12))

    se_four = cal_SE(h_te, b_four, noise)
    se_gbm = cal_SE(h_te, b_gbm, noise)
    se_hyb = cal_SE(h_te, b_hyb, noise)
    se_rp50 = cal_SE(h_te, b_rp50, noise) * (1.0 - OVERHEAD_50)
    se_rp100 = cal_SE(h_te, b_rp100, noise) * (1.0 - OVERHEAD_100)

    def grp_stats(se_arr):
        return dict(
            all=round(float(100.0 * se_arr.mean() / opt_te.mean()), 2),
            los=round(float(100.0 * se_arr[los_te].mean() / opt_te[los_te].mean()), 2),
            nlos=round(float(100.0 * se_arr[~los_te].mean() / opt_te[~los_te].mean()), 2),
        )

    # Also check false-trigger rate on the standard mapped test split (300 mapped test pts)
    std_tr_xy = xy[std_split == "train"]
    std_te_xy = xy[std_split == "test"]
    std_geom_los = los_with_terrain(bs_xyz, std_te_xy, ground + heights, ground, origin).astype(bool)
    d_train_mapped = cKDTree(std_tr_xy).query(std_te_xy)[0]

    sweep = {}
    for r_ood in (5.0, 8.0, 10.0, 15.0):
        fired_ood = (~geom_los_te) & (d_train_te > r_ood)
        se_mg50 = np.where(fired_ood, se_rp50, se_hyb)
        se_mg100 = np.where(fired_ood, se_rp100, se_hyb)
        false_mapped_pct = round(float(100.0 * np.mean((~std_geom_los) & (d_train_mapped > r_ood))), 2)
        sweep[f"{int(r_ood)}m"] = dict(
            ood_pilot_pct=round(float(100.0 * fired_ood.mean()), 2),
            mapped_false_trigger_pct=false_mapped_pct,
            mgap_ood_rp50=grp_stats(se_mg50),
            mgap_ood_rp100=grp_stats(se_mg100),
        )
        sw = sweep[f"{int(r_ood)}m"]
        print(
            f"  [R_ood={int(r_ood):2d}m] OOD Pilots={sw['ood_pilot_pct']:5.1f}% | Mapped False-Trig={sw['mapped_false_trigger_pct']:4.2f}% | "
            f"MGAP-50={sw['mgap_ood_rp50']['all']:5.2f}% (NLoS {sw['mgap_ood_rp50']['nlos']:5.2f}%) | "
            f"MGAP-100={sw['mgap_ood_rp100']['all']:5.2f}% (NLoS {sw['mgap_ood_rp100']['nlos']:5.2f}%)",
            flush=True,
        )

    ood_summary = dict(
        heldout_streets=heldout_streets,
        n_train=int(tr_mask.sum()),
        n_test=int(te_mask.sum()),
        n_los=int(los_te.sum()),
        n_nlos=int((~los_te).sum()),
        median_dist_to_train_m=round(float(np.median(d_train_te)), 2),
        mapped_max_dist_to_train_m=round(float(np.max(d_train_mapped)), 2),
        baselines=dict(
            fourier_clean=grp_stats(se_four),
            gbm_3d=grp_stats(se_gbm),
            hybrid_no_ood=grp_stats(se_hyb),
            rp_50_net=grp_stats(se_rp50),
            rp_100_net=grp_stats(se_rp100),
        ),
        threshold_sweep=sweep,
    )
    print("  Baselines on Unseen Streets:", json.dumps(ood_summary["baselines"]), flush=True)

    # Export per-user frames for Web Explorer Tab 1 [Mapped Roads | Unseen Streets] toggle (R_ood = 8 m)
    r_def = 8.0
    fired_def = (~geom_los_te) & (d_train_te > r_def)
    se_mg100_def = np.where(fired_def, se_rp100, se_hyb)
    ood_frames = []
    for i in range(len(xy_te)):
        act_b = b_rp100[i] if fired_def[i] else b_hyb[i]
        act_lbl = (
            f"UNMAPPED NLOS ({d_train_te[i]:.0f} m) -> RP 100%"
            if fired_def[i]
            else ("3D GBM (Unmapped LoS, 0% pilot)" if geom_los_te[i] else f"Fourier RM (Near Survey {d_train_te[i]:.1f} m)")
        )
        ang_d, g_n = trig.array_pattern_2d(act_b)
        cone = _cone_from_pattern(np.asarray(ang_d), np.asarray(g_n), xy_te[i], bs_xyz[:2])
        item = dict(
            a=int(i), r=None, sp=0.0, ag=0.0,
            s=[round(float(xy_te[i, 0]), 2), round(float(xy_te[i, 1]), 2)],
            t=[round(float(xy_te[i, 0]), 2), round(float(xy_te[i, 1]), 2)],
            ref=round(float(opt_te[i]), 4), los=bool(los_te[i]),
            act=act_lbl, trg=bool(fired_def[i]), dist_tr=round(float(d_train_te[i]), 1),
            rates={
                "Fourier RM (0% pilot)": round(float(se_four[i]), 4),
                "3D GBM (0% pilot)": round(float(se_gbm[i]), 4),
                "Hybrid (No OOD Guard)": round(float(se_hyb[i]), 4),
                "MGAP OOD Guard (RP 100%)": round(float(se_mg100_def[i]), 4),
                "Always-Pilot (RP 50% net)": round(float(se_rp50[i]), 4),
                "Always-Pilot (RP 100% net)": round(float(se_rp100[i]), 4),
            },
        )
        if cone is not None:
            item["beam"] = cone
        ood_frames.append(item)

    ood_web = dict(
        heldout_streets=heldout_streets,
        train_los=[[round(float(p[0]), 1), round(float(p[1]), 1)] for p in xy[tr_mask & los]],
        train_nlos=[[round(float(p[0]), 1), round(float(p[1]), 1)] for p in xy[tr_mask & (~los)]],
        frames=ood_frames,
    )
    (OUT / "ood_web_bundle.json").write_text(json.dumps(ood_web, separators=(",", ":")))
    (OUT / "ood_summary.json").write_text(json.dumps(ood_summary, indent=2) + "\n")
    return ood_summary


def run_adaptive_gnss():
    print("\n=== Part 2: Dynamic / Adaptive GNSS Report Age (2,700 Closed-Loop Frames) ===", flush=True)
    cal = json.loads((STATIC / "calibration.json").read_text())
    scale, bounds, noise = cal["channel_scale_train_max_abs"], np.array(cal["location_bounds_train"]), cal["noise_power"]

    with np.load(CL_DIR / "drives_plan.npz") as d, np.load(CL_DIR / "channels_closed_loop.npz") as c:
        bs_xyz = d["bs_xyz"]
        xyz_all = d["xyz"]
        spd_all = d["speed"]
        hdg_all = d["heading"]
        turn_all = d["turn_mask"]
        geom_los_all = d["geom_los"].astype(bool)
        bus_slice = d["bus_slice"]
        csi_raw = c["csi"]
        los_all = c["los"].astype(bool)
        bus_mask_all = np.zeros((3, 300), dtype=bool)
        b0, b1 = int(bus_slice[0]), int(bus_slice[1])
        bus_mask_all[0, b0:b1] = geom_los_all[0, b0:b1] & (~los_all[0, b0:b1])

    heights, origin, ground = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)
    nodes, edges, _ = build_graph(cl.SCENE_DIR / "sf_osm_roads.geojson", cl.SCENE_DIR / "sf_osm_roads_overlay.json")
    rm_fourier = noisy.load_models()["fourier_clean"][1]
    rp100 = ReducedPilotNet(config.NC, config.NT)
    rp100.load_state_dict(torch.load(ROOT / "outputs/mobility/sf_trigger_robustness_seed1/RP_sf_100.pth", map_location="cpu", weights_only=True))
    rp100.eval()

    def hybrid_beams(xy_arr):
        b_rm = noisy.infer_beams(rm_fourier, xy_arr, bounds)
        b_g = base.gbm_3d_beams(xy_arr, ground, origin, bs_xyz)
        gl = los_with_terrain(bs_xyz, xy_arr, ground + heights, ground, origin).astype(bool)
        return np.where(gl[:, None, None, None], b_g, b_rm), gl, b_g

    def beam_snr_db(h_frame, v_frame):
        p = float(np.mean(np.abs(np.matmul(h_frame.astype(np.complex128), v_frame.astype(np.complex128))[:, 0, 0]) ** 2))
        return 10.0 * np.log10(max(p, 1e-30) / noise)

    # Exact Upgrade 7 per-drive fading, Oracle, RP 100%, and noisy pilot channel for free LoS probe
    h_drives, opt_all, se_rp100_all, h_pilot_drives = [], [], [], []
    for dr in range(3):
        h_dr = add_fading((csi_raw[dr] / scale).astype(np.complex64), 0.1, seed=10 + dr)
        h_drives.append(h_dr)
        opt_all.append(cal_opt_SE(h_dr, noise))
        b_rp = base.predict_torch(rp100, base.make_pilot_features(h_dr, noise, eta=100, seed=12 + dr))
        se_rp100_all.append(cal_SE(h_dr, b_rp, noise) * (1.0 - OVERHEAD_100))
        rng_p = np.random.default_rng(99 + dr)
        ns = np.sqrt(noise / 2.0)
        h_pilot_drives.append(h_dr + ns * (rng_p.standard_normal(h_dr.shape) + 1j * rng_p.standard_normal(h_dr.shape)).astype(np.complex64))

    # Policies: (key, label, cruise_period_frames, alert_period_frames) at 10 Hz (10 frames = 1.0 s)
    policies = [
        ("fixed_0p2hz", "Fixed 0.2 Hz (every 5.0 s)", 50, 50),
        ("fixed_0p5hz", "Fixed 0.5 Hz (every 2.0 s)", 20, 20),
        ("fixed_1p0hz", "Fixed 1.0 Hz (every 1.0 s)", 10, 10),
        ("fixed_2p0hz", "Fixed 2.0 Hz (every 0.5 s)", 5, 5),
        ("adaptive_0p33_1p0hz", "Adaptive (0.33 <-> 1.0 Hz)", 30, 10),
        ("adaptive_0p5_2p0hz", "Adaptive (0.5 <-> 2.0 Hz)", 20, 5),
    ]
    times = np.arange(300, dtype=float) * 0.1
    pf_tracker = cl.RoadParticleFilter(nodes, edges, n_particles=60, gps_sigma_m=2.0)
    out_gnss = {}

    for pkey, plbl, cruise_step, alert_step in policies:
        se_list, opt_list, turn_list, bus_list, pilot_list = [], [], [], [], []
        gnss_fixes_total = 0

        for gseed in (1, 2, 3):
            for dr in range(3):
                rng = np.random.default_rng(gseed * 1000 + dr * 37)
                xy_true = xyz_all[dr, :, :2]
                spd = spd_all[dr]
                hdg = hdg_all[dr]
                h_dr = h_drives[dr]
                h_pil_dr = h_pilot_drives[dr]

                gnss_xy = xy_true + gnss_correlated_noise(times, n_users=1, loc_std=2.0, rng=rng)[:, 0, :]
                gps_hist = [(0, gnss_xy[0].copy())]
                hdg0_rad = float(np.radians(hdg[0]))
                cv_vel = np.array([np.cos(hdg0_rad), np.sin(hdg0_rad)]) * spd[0]
                pf_tracker.init_from_gps(gnss_xy[0], cv_vel, rng)
                last_gps_k = 0
                gnss_fixes_total += 1

                clear_snr_hist = []
                in_blocker_hold = False
                hold_left = 0
                pending_bus_trigger = False
                se_mg = np.zeros(300)
                fired_arr = np.zeros(300, dtype=bool)

                for k in range(300):
                    if k > 0:
                        pf_tracker.predict(float(spd[k - 1]), 0.1, rng)
                        est_tmp, cl_tmp = pf_tracker.branch_clusters(min_weight=0.08)
                        pos_p = pf_tracker.positions()
                        spread = float(np.sqrt(np.mean(np.sum((pos_p - est_tmp[None, :]) ** 2, axis=-1))))
                        in_alert = (len(cl_tmp) >= 2) or (spread >= 2.5)
                        req_step = alert_step if in_alert else cruise_step
                        if (k - last_gps_k) >= req_step:
                            cur_g = gnss_xy[k].copy()
                            # Smooth heading baseline over >= 1.0 s so 2 Hz bursts don't amplify GPS jitter
                            ref_k, ref_g = gps_hist[-1]
                            for hk, hg in reversed(gps_hist):
                                ref_k, ref_g = hk, hg
                                if (k - hk) >= 10:
                                    break
                            dt_g = max((k - ref_k) * 0.1, 0.5)
                            cv_vel = (cur_g - ref_g) / dt_g
                            gps_hist.append((k, cur_g))
                            pf_tracker.update_gps(cur_g, cv_vel, rng)
                            last_gps_k = k
                            gnss_fixes_total += 1

                    pf_xy, clusters = pf_tracker.branch_clusters(min_weight=0.08)
                    b_pf_all, glos_pf, b_gbm_pf = hybrid_beams(pf_xy[None, :])
                    b_pf, b_gbm, is_glos_pf = b_pf_all[0], b_gbm_pf[0], bool(glos_pf[0])
                    se_pf_k = float(cal_SE(h_dr[k : k + 1], b_pf[None], noise)[0])

                    # Failsafe 1: Proactive Turn Trigger (exact Upgrade 7)
                    turn_trig_k = False
                    if len(clusters) >= 2:
                        cb, clos, _ = hybrid_beams(clusters[:6])
                        if np.any(clos):
                            ov_min = 1.0
                            for a in range(len(cb)):
                                ov_v = loren.beam_overlap(cb[a], cb[a + 1 :])
                                if len(ov_v):
                                    ov_min = min(ov_min, float(np.min(ov_v)))
                            if ov_min < 0.50:
                                turn_trig_k = True

                    # Failsafe 2: Causal 1-frame-lag Schmitt-trigger hysteresis (exact Upgrade 7)
                    bus_trig_k = bool(in_blocker_hold or pending_bus_trigger)
                    if pending_bus_trigger:
                        in_blocker_hold = True
                        hold_left = 2
                        pending_bus_trigger = False

                    fired_k = turn_trig_k or bus_trig_k
                    fired_arr[k] = fired_k
                    se_mg[k] = se_rp100_all[dr][k] if fired_k else se_pf_k

                    d3_now = float(np.hypot(np.linalg.norm(pf_xy - bs_xyz[:2]), 23.5))
                    fspl_offset = 20.0 * float(np.log10(max(d3_now, 1.0)))
                    if in_blocker_hold:
                        hold_left = max(0, hold_left - 1)
                        probe_snr = beam_snr_db(h_pil_dr[k], b_gbm)
                        ref_med = (float(np.median(clear_snr_hist[-5:])) - fspl_offset) if clear_snr_hist else probe_snr
                        if hold_left == 0 and ((ref_med - probe_snr) < 2.0 or not is_glos_pf):
                            in_blocker_hold = False
                            clear_snr_hist.append(probe_snr + fspl_offset)
                    elif is_glos_pf and not turn_trig_k:
                        cur_snr = beam_snr_db(h_dr[k], b_pf)
                        if len(clear_snr_hist) >= 3:
                            ref_med = float(np.median(clear_snr_hist[-5:])) - fspl_offset
                            if (ref_med - cur_snr) > 4.5:
                                pending_bus_trigger = True
                            else:
                                clear_snr_hist.append(cur_snr + fspl_offset)
                        else:
                            clear_snr_hist.append(cur_snr + fspl_offset)

                se_list.append(se_mg)
                opt_list.append(opt_all[dr])
                turn_list.append(turn_all[dr])
                bus_list.append(bus_mask_all[dr])
                pilot_list.append(fired_arr)

        se_all = np.concatenate(se_list)
        op_all = np.concatenate(opt_list)
        tu_all = np.concatenate(turn_list).astype(bool)
        bu_all = np.concatenate(bus_list).astype(bool)
        pi_all = np.concatenate(pilot_list).astype(bool)
        usable = op_all >= 2.0
        fixes_per_drive = gnss_fixes_total / 9.0
        out_gnss[pkey] = dict(
            label=plbl,
            all_pct=round(float(100.0 * se_all.mean() / op_all.mean()), 2),
            turn_pct=round(float(100.0 * se_all[tu_all].mean() / op_all[tu_all].mean()), 2),
            bus_pct=round(float(100.0 * se_all[bu_all].mean() / op_all[bu_all].mean()), 2),
            outage_lt1_pct=round(float(100.0 * np.mean(se_all[usable] < 1.0)), 2),
            pilot_pct=round(float(100.0 * pi_all.mean()), 2),
            gnss_fixes_per_30s=round(float(fixes_per_drive), 1),
            gnss_saved_vs_1hz_pct=round(float(100.0 * (1.0 - fixes_per_drive / 30.0)), 1),
        )
        r = out_gnss[pkey]
        print(
            f"  {plbl:28s} | All={r['all_pct']:5.2f}% | Turn={r['turn_pct']:5.2f}% | "
            f"Pilots={r['pilot_pct']:4.1f}% | Outage={r['outage_lt1_pct']:4.2f}% | "
            f"GNSS={r['gnss_fixes_per_30s']:4.1f}/30s ({r['gnss_saved_vs_1hz_pct']:+5.1f}% vs 1Hz)",
            flush=True,
        )
    return out_gnss


def plot_summary(ood_res, gnss_res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7), constrained_layout=True)

    # Panel A: Unseen Streets Failsafe 3
    ax = axes[0]
    b = ood_res["baselines"]
    sw8 = ood_res["threshold_sweep"]["8m"]
    labels = ["Fourier RM\n(0%p)", "3D GBM\n(0%p)", "Hybrid\n(no OOD)", "MGAP OOD\n(8m, RP100)", "Always\nRP 50%", "Always\nRP 100%"]
    all_v = [b["fourier_clean"]["all"], b["gbm_3d"]["all"], b["hybrid_no_ood"]["all"], sw8["mgap_ood_rp100"]["all"], b["rp_50_net"]["all"], b["rp_100_net"]["all"]]
    nlos_v = [b["fourier_clean"]["nlos"], b["gbm_3d"]["nlos"], b["hybrid_no_ood"]["nlos"], sw8["mgap_ood_rp100"]["nlos"], b["rp_50_net"]["nlos"], b["rp_100_net"]["nlos"]]
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w / 2, all_v, w, label="All Unseen (272)", color="#2563eb")
    ax.bar(x + w / 2, nlos_v, w, label="Unseen NLoS (247)", color="#f97316")
    ax.text(3, sw8["mgap_ood_rp100"]["all"] + 2.0, f"{sw8['ood_pilot_pct']:.0f}%p\n({sw8['mapped_false_trigger_pct']:.1f}% mapped FP)", ha="center", fontsize=7.5, color="#4f46e5", fontweight="bold")
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set(ylim=(0, 102), ylabel="% of optimal rate", title="Failsafe 3: Held-Out Unseen Streets (Vallejo & Powell St)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Dynamic / Adaptive GNSS Report Age
    ax = axes[1]
    pkeys = ["fixed_0p2hz", "fixed_0p5hz", "fixed_1p0hz", "fixed_2p0hz", "adaptive_0p33_1p0hz", "adaptive_0p5_2p0hz"]
    plabs = ["Fixed\n0.2 Hz", "Fixed\n0.5 Hz", "Fixed\n1.0 Hz", "Fixed\n2.0 Hz", "Adaptive\n0.33↔1 Hz", "Adaptive\n0.5↔2 Hz"]
    fixes = [gnss_res[k]["gnss_fixes_per_30s"] for k in pkeys]
    rates = [gnss_res[k]["all_pct"] for k in pkeys]
    cols = ["#94a3b8", "#64748b", "#2563eb", "#0d9488", "#7c3aed", "#4f46e5"]
    offsets = {
        "fixed_0p2hz": (8, -6),
        "fixed_0p5hz": (-14, 10),
        "fixed_1p0hz": (8, 8),
        "fixed_2p0hz": (-28, -28),
        "adaptive_0p33_1p0hz": (8, -14),
        "adaptive_0p5_2p0hz": (8, -26),
    }
    for i, k in enumerate(pkeys):
        mk = "*" if "adaptive" in k else "o"
        sz = 190 if "adaptive" in k else 85
        ax.scatter(fixes[i], rates[i], s=sz, c=cols[i], marker=mk, edgecolor="black", lw=0.6, zorder=5)
        ax.annotate(f"{plabs[i].replace(chr(10), ' ')}\n({rates[i]:.2f}%, {gnss_res[k]['pilot_pct']:.1f}%p)",
                    (fixes[i], rates[i]), xytext=offsets[k], textcoords="offset points", fontsize=7.8)
    ax.set(xlabel="Uplink GNSS reports per 30 s drive (fewer = better)", ylabel="Unified MGAP net rate (% of optimal)",
           xlim=(0, 78), ylim=(min(rates) - 0.8, max(rates) + 0.8),
           title="Dynamic / Adaptive GNSS Report Age (2,700 Closed-Loop Frames)")
    ax.grid(alpha=0.25)

    fig.savefig(OUT / "ood_and_adaptive_gnss.png", dpi=160)
    plt.close(fig)
    print(f"Saved plot -> {OUT / 'ood_and_adaptive_gnss.png'}", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    ood_res = run_ood_failsafe()
    gnss_res = run_adaptive_gnss()
    summary = dict(ood_failsafe=ood_res, adaptive_gnss=gnss_res)
    (OUT / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_summary(ood_res, gnss_res)


if __name__ == "__main__":
    main()
