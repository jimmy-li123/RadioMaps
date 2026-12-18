"""Combine the two Upgrade 5 winners: Fourier + 3D Physics features + fresh 1.5 m GPS-noise augmentation.

Trains fourier_physics_gps_aug on the frozen 1,000 SF split (~20 s on CPU, zero
new Sionna ray tracing) and compares it directly against fourier_clean,
fourier_gps_aug, and wider_mlp on static 0 m, road_500ms, and speed_15m.
"""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.checks.compare_sionna_scenes import rasterise_by_mesh, scene_xml
from scripts.checks.los_ring_maps import los_with_terrain
from scripts.experiments import evaluate_mobility_sf_ideal as ideal
from scripts.experiments import evaluate_mobility_sf_noisy as noisy
from scripts.experiments.ablate_sf_radio_map import FourierRadioMapNet, evaluate_static
from scripts.experiments.check_sf_rigour_and_physics import PhysicsFourierRadioMapNet
from utils.metrics import SELoss, add_fading, cal_SE, cal_opt_SE, normalise_V
from utils.tracking import gnss_correlated_noise

STATIC = ROOT / "outputs/static/sf_r200_seed1_n1000"
OUT = ROOT / "outputs/static/sf_sample_efficiency_seed1"
GPS_SEEDS = [1, 2, 3]
REPORT_TIMES = np.array([-0.4, -0.3, -0.2, -0.1, 0.0])


def build_phys_tensor(xy_np, bounds, bs_xyz, heights, origin, ground):
    x_norm = ((xy_np - bounds[0]) / (bounds[1] - bounds[0])).astype(np.float32)
    geom_los = los_with_terrain(bs_xyz, xy_np, ground + heights, ground, origin).astype(np.float32)
    rel = xy_np - bs_xyz[:2][None, :]
    dist = (np.linalg.norm(rel, axis=-1) / 200.0).astype(np.float32)
    ang = np.arctan2(rel[:, 1], rel[:, 0]).astype(np.float32)
    return np.column_stack([x_norm, dist, np.sin(ang), np.cos(ang), geom_los]).astype(np.float32)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    cal = json.loads((STATIC / "calibration.json").read_text())
    scale = cal["channel_scale_train_max_abs"]
    bounds = np.array(cal["location_bounds_train"])
    noise = cal["noise_power"]

    with np.load(STATIC / "positions.npz") as p:
        xy = p["xyz"][:, :2]
        split = p["split"]
        bs_xyz = p["bs_xyz"]
    tr = split == "train"
    va = split == "validation"
    te = split == "test"

    raw = np.load(STATIC / "CSI_raw.npy")
    los = np.load(STATIC / "LoS.npy")
    channels = add_fading((raw / scale).astype(np.complex64), 0.1, seed=1)
    heights, origin, ground = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)

    feats_clean = build_phys_tensor(xy, bounds, bs_xyz, heights, origin, ground)
    xy_tr_t = torch.as_tensor(xy[tr], dtype=torch.float32)
    los_tr_t = torch.as_tensor(feats_clean[tr, 5:6], dtype=torch.float32)
    y_tr_t = torch.as_tensor(channels[tr], dtype=torch.complex64)
    x_va_t = torch.as_tensor(feats_clean[va], dtype=torch.float32)
    y_va_t = torch.as_tensor(channels[va], dtype=torch.complex64)

    b0_t = torch.as_tensor(bounds[0], dtype=torch.float32)
    span_t = torch.as_tensor(bounds[1] - bounds[0], dtype=torch.float32)
    bs_t = torch.as_tensor(bs_xyz[:2], dtype=torch.float32)
    axis_std = 1.5 / np.sqrt(2.0)

    torch.manual_seed(1)
    np.random.seed(1)
    model = PhysicsFourierRadioMapNet(12, 32)
    criterion = SELoss(noise)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.1, patience=50, min_lr=1e-6)
    loader = DataLoader(TensorDataset(xy_tr_t, los_tr_t, y_tr_t), batch_size=128, shuffle=True)

    best_val, best_ep, best_state = float("inf"), 0, None
    t0 = perf_counter()
    for ep in range(1, 1001):
        model.train()
        for bxy, blos, by in loader:
            jxy = bxy + torch.randn_like(bxy) * axis_std
            xn = (jxy - b0_t) / span_t
            rel = jxy - bs_t
            dist = torch.linalg.norm(rel, dim=-1, keepdim=True) / 200.0
            ang = torch.atan2(rel[:, 1:2], rel[:, 0:1])
            bf = torch.cat([xn, dist, torch.sin(ang), torch.cos(ang), blos], dim=-1)
            opt.zero_grad()
            loss = criterion(by, model(bf))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = criterion(y_va_t, model(x_va_t)).item()
        sched.step(vl)
        if vl < best_val:
            best_val, best_ep = vl, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_s = perf_counter() - t0
    model.load_state_dict(best_state)
    ckpt = OUT / "fourier_physics_gps_aug.pth"
    torch.save(best_state, ckpt)

    st_res, _, _ = evaluate_static(model, feats_clean[te], channels[te], los[te], noise)
    print(
        f"Static (0 m): All={st_res['overall']['rate_percent']:.2f}% | "
        f"LoS={st_res['LoS']['rate_percent']:.2f}% | NLoS={st_res['NLoS']['rate_percent']:.2f}% "
        f"[best_ep={best_ep}, {train_s:.1f}s]",
        flush=True,
    )

    routes, _ = ideal.replay()
    geoms = noisy.build_route_geoms(routes)
    cohorts = [
        noisy.prepare_road_speed_cohort(routes, geoms, scale),
        noisy.prepare_speed_sweep_cohort(routes, geoms, scale, 15.0, 1.0),
    ]

    mob = {}
    for cohort in cohorts:
        cname = cohort["name"]
        n = len(cohort["los_end"])
        age = cohort["age_s"]
        opt_all = float(cal_opt_SE(cohort["target_h"], noise).mean())
        unit_dir = cohort["true_vel"] / np.maximum(cohort["true_speed"][:, None], 1e-12)
        mob[cname] = {}
        for loc_std in [2.0, 5.0]:
            cv_pcts, sn_pcts = [], []
            for seed in GPS_SEEDS:
                rng = np.random.default_rng([seed, 950, int(loc_std * 100), int(age * 1000)])
                errs = gnss_correlated_noise(REPORT_TIMES, n, loc_std, tau_s=5.0, jitter_std=0.2, rng=rng)
                rep = cohort["true_history"][-1] + errs[-1]
                v_hat = np.maximum(cohort["true_speed"] + rng.normal(0.0, 0.2, size=n), 0.0)
                cv_xy = rep + (v_hat[:, None] * unit_dir) * age
                sn_xy = np.zeros((n, 2), dtype=float)
                for i in range(n):
                    sn_xy[i] = noisy.local_project_and_advance(rep[i], geoms[cohort["route_ids"][i]], cohort["s0"][i], v_hat[i] * age)
                for xy_p, bucket in [(cv_xy, cv_pcts), (sn_xy, sn_pcts)]:
                    ft = build_phys_tensor(xy_p, bounds, bs_xyz, heights, origin, ground)
                    with torch.no_grad():
                        b = normalise_V(model(torch.from_numpy(ft)).numpy())
                    bucket.append(float(100.0 * cal_SE(cohort["target_h"], b, noise).mean() / opt_all))
            mob[cname][f"{int(loc_std)}m"] = dict(cv_odo=float(np.mean(cv_pcts)), road_snapped=float(np.mean(sn_pcts)))
        print(
            f"  {cname:10s} | 2m: CV={mob[cname]['2m']['cv_odo']:5.2f}% Snap={mob[cname]['2m']['road_snapped']:5.2f}% | "
            f"5m: CV={mob[cname]['5m']['cv_odo']:5.2f}% Snap={mob[cname]['5m']['road_snapped']:5.2f}%",
            flush=True,
        )

    (OUT / "final_rm_summary.json").write_text(json.dumps(dict(static=st_res, mobility=mob, best_epoch=best_ep, train_s=round(train_s, 2)), indent=2) + "\n")


if __name__ == "__main__":
    main()
