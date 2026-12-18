"""Upgrade 5: SF training sample-size sweep (100/250/500/1,000) & fresh GPS-noise-augmented Fourier RM.

Zero new Sionna ray tracing. Reuses the frozen 1,000/200/300 SF split (seed 1):
  - Part A (Data efficiency): nested training subsets n_train in {100, 250, 500, 1000}
    comparing baseline, wider_mlp, fourier_clean, and fourier_physics on the exact
    same held-out 300 test users and frozen physical receiver noise floor.
  - Part B (Alternate core training control): trains FourierRadioMapNet with fresh
    1.5 m radial-RMS GPS jitter sampled every epoch (fourier_gps_aug), then compares
    it against fourier_clean and wider_mlp on 0, 1, 2, 5 m un-snapped (CV odo) and
    road-snapped correlated GNSS on road_500ms and speed_15m (3 seeds).

Saves results and plots directly in outputs/static/sf_sample_efficiency_seed1/.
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

from models.radio_map import RadioMapNet
from scripts.experiments import evaluate_mobility_sf_ideal as ideal
from scripts.experiments import evaluate_mobility_sf_noisy as noisy
from scripts.experiments.ablate_sf_radio_map import (
    FourierRadioMapNet,
    WiderRadioMapNet,
    evaluate_static,
    train_variant,
)
from scripts.experiments.check_sf_rigour_and_physics import (
    PhysicsFourierRadioMapNet,
    compute_physics_features,
)
from utils.metrics import SELoss, add_fading, cal_SE, cal_opt_SE
from utils.tracking import gnss_correlated_noise

STATIC = ROOT / "outputs/static/sf_r200_seed1_n1000"
OUT = ROOT / "outputs/static/sf_sample_efficiency_seed1"

N_TRAINS = [100, 250, 500, 1000]
GPS_AUG_STD_M = 1.5
LOC_STDS = [0.0, 1.0, 2.0, 5.0]
GPS_SEEDS = [1, 2, 3]
REPORT_TIMES = np.array([-0.4, -0.3, -0.2, -0.1, 0.0])


def train_gps_augmented(model, xy_tr, y_tr, xy_va, y_va, bounds, noise, gps_std_m=1.5, epochs=1000, batch_size=128, lr=1e-3, save_path=None):
    """Train FourierRadioMapNet with fresh radial-RMS GPS jitter sampled every mini-batch."""
    span = torch.as_tensor(bounds[1] - bounds[0], dtype=torch.float32)
    b0 = torch.as_tensor(bounds[0], dtype=torch.float32)
    axis_std_norm = (gps_std_m / np.sqrt(2.0)) / span

    x_tr_clean = torch.as_tensor((xy_tr - bounds[0]) / (bounds[1] - bounds[0]), dtype=torch.float32)
    y_tr_t = torch.as_tensor(y_tr, dtype=torch.complex64)
    x_va_clean = torch.as_tensor((xy_va - bounds[0]) / (bounds[1] - bounds[0]), dtype=torch.float32)
    y_va_t = torch.as_tensor(y_va, dtype=torch.complex64)

    criterion = SELoss(noise)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.1, patience=50, min_lr=1e-6)
    loader = DataLoader(TensorDataset(x_tr_clean, y_tr_t), batch_size=batch_size, shuffle=True)

    best_val = float("inf")
    best_ep = 0
    best_state = None
    t0 = perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        for bx, by in loader:
            jitter = torch.randn_like(bx) * axis_std_norm
            opt.zero_grad()
            loss = criterion(by, model(bx + jitter))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(y_va_t, model(x_va_clean)).item()
        sched.step(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    elapsed = perf_counter() - t0
    model.load_state_dict(best_state)
    if save_path is not None:
        torch.save(best_state, save_path)
    return model, best_ep, elapsed


def plot_results(sweep_res, aug_res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), constrained_layout=True)

    # Panel 1 & 2: Sample efficiency (Overall and NLoS)
    styles = [
        ("baseline", "Baseline RM (noisy)", "tab:gray", "s"),
        ("wider_mlp", "Wider MLP (clean)", "tab:orange", "^"),
        ("fourier_clean", "Fourier MLP (clean)", "tab:blue", "o"),
        ("fourier_physics", "Fourier + Physics (clean)", "tab:green", "d"),
    ]
    for ax, grp, title in [(axes[0], "overall", "Static Overall vs Training Size"), (axes[1], "NLoS", "Static NLoS vs Training Size")]:
        for mkey, lbl, col, mk in styles:
            y = [sweep_res[str(n)][mkey]["static"][grp]["rate_percent"] for n in N_TRAINS]
            ax.plot(N_TRAINS, y, marker=mk, lw=2, color=col, label=lbl)
        ax.set(xlabel="Number of training road positions", ylabel="RM / Perfect-CSI (%)", title=title, xticks=N_TRAINS)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="lower right")

    # Panel 3: Fresh GPS-noise-augmented Fourier RM vs fourier_clean & wider_mlp (road_500ms, un-snapped CV odo)
    ax = axes[2]
    for mkey, lbl, col, ls in [
        ("wider_mlp", "Wider MLP (clean)", "tab:orange", "--"),
        ("fourier_clean", "Fourier MLP (clean)", "tab:blue", "--"),
        ("fourier_gps_aug", "Fourier MLP (1.5 m GPS-aug)", "tab:red", "-"),
    ]:
        y_cv = [aug_res["road_500ms"][f"{int(s)}m"][mkey]["cv_odo"] for s in LOC_STDS]
        y_sn = [aug_res["road_500ms"][f"{int(s)}m"][mkey]["road_snapped"] for s in LOC_STDS]
        ax.plot(LOC_STDS, y_cv, marker="o", lw=2, color=col, ls=ls, label=f"{lbl} (CV odo)")
        if mkey == "fourier_gps_aug":
            ax.plot(LOC_STDS, y_sn, marker="^", lw=1.6, color=col, ls=":", label="Fourier GPS-aug (snapped)")
    ax.set(xlabel="Correlated GNSS radial RMS (m)", ylabel="RM / Perfect-CSI (%)", title="Road 500 ms: GPS-Noise-Augmented Training", ylim=(78, 90))
    ax.legend(fontsize=7.3, loc="lower left")
    ax.grid(alpha=0.25)

    fig.suptitle("Upgrade 5: SF Data Efficiency (100–1,000 points) & Fresh GPS-Noise-Augmented Fourier RM")
    fig.savefig(OUT / "sample_efficiency_and_noise_aug.png", dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    t0 = perf_counter()

    cal = json.loads((STATIC / "calibration.json").read_text())
    scale = cal["channel_scale_train_max_abs"]
    bounds = np.array(cal["location_bounds_train"])
    noise = cal["noise_power"]

    with np.load(STATIC / "positions.npz") as p:
        xy = p["xyz"][:, :2]
        split = p["split"]
        bs_xyz = p["bs_xyz"]
    tr_all = np.flatnonzero(split == "train")
    va = split == "validation"
    te = split == "test"

    raw = np.load(STATIC / "CSI_raw.npy")
    los = np.load(STATIC / "LoS.npy")
    channels = add_fading((raw / scale).astype(np.complex64), 0.1, seed=1)
    x_xy = ((xy - bounds[0]) / (bounds[1] - bounds[0])).astype(np.float32)
    phys = compute_physics_features(xy, bs_xyz)
    x_phys = np.concatenate([x_xy, phys], axis=-1).astype(np.float32)

    rng_obs = np.random.default_rng(2)
    noisy_obs = (
        channels
        + np.sqrt(noise / 2.0)
        * (rng_obs.standard_normal(channels.shape) + 1j * rng_obs.standard_normal(channels.shape))
    ).astype(np.complex64)

    # Nested random permutation of the 1,000 training indices
    tr_perm = np.random.default_rng(1).permutation(tr_all)

    # ------------------------------------------------------------------
    # Part A: Sample-size sweep (100, 250, 500, 1000)
    # ------------------------------------------------------------------
    print("=== Part A: Sample-size sweep (100 / 250 / 500 / 1000) ===", flush=True)
    sweep_res = {}
    for n_tr in N_TRAINS:
        sub = tr_perm[:n_tr]
        sweep_res[str(n_tr)] = {}
        specs = [
            ("baseline", lambda: RadioMapNet(12, 32), x_xy, noisy_obs),
            ("wider_mlp", lambda: WiderRadioMapNet(12, 32), x_xy, channels),
            ("fourier_clean", lambda: FourierRadioMapNet(12, 32), x_xy, channels),
            ("fourier_physics", lambda: PhysicsFourierRadioMapNet(12, 32), x_phys, channels),
        ]
        for key, factory, feats, y_obs in specs:
            torch.manual_seed(1)
            np.random.seed(1)
            model = factory()
            model, _, best_ep, tr_s = train_variant(
                model, feats[sub], y_obs[sub], feats[va], y_obs[va],
                noise=noise, balanced_loss=False, epochs=1000, batch_size=128, lr=1e-3,
            )
            res, _, _ = evaluate_static(model, feats[te], channels[te], los[te], noise)
            sweep_res[str(n_tr)][key] = dict(best_epoch=best_ep, train_s=round(tr_s, 2), static=res)
        r = sweep_res[str(n_tr)]
        print(
            f"  n={n_tr:4d} | Base={r['baseline']['static']['overall']['rate_percent']:5.2f}% (NLoS {r['baseline']['static']['NLoS']['rate_percent']:5.2f}%) | "
            f"Wider={r['wider_mlp']['static']['overall']['rate_percent']:5.2f}% (NLoS {r['wider_mlp']['static']['NLoS']['rate_percent']:5.2f}%) | "
            f"Fourier={r['fourier_clean']['static']['overall']['rate_percent']:5.2f}% (NLoS {r['fourier_clean']['static']['NLoS']['rate_percent']:5.2f}%) | "
            f"Physics={r['fourier_physics']['static']['overall']['rate_percent']:5.2f}% (NLoS {r['fourier_physics']['static']['NLoS']['rate_percent']:5.2f}%)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Part B: Fresh GPS-noise-augmented Fourier RM (1.5 m radial RMS)
    # ------------------------------------------------------------------
    print("\n=== Part B: Fresh 1.5 m GPS-noise-augmented Fourier RM ===", flush=True)
    torch.manual_seed(1)
    np.random.seed(1)
    aug_model = FourierRadioMapNet(12, 32)
    aug_model, aug_ep, aug_s = train_gps_augmented(
        aug_model, xy[tr_all], channels[tr_all], xy[va], channels[va],
        bounds, noise, gps_std_m=GPS_AUG_STD_M, epochs=1000, save_path=OUT / "fourier_gps_aug.pth",
    )
    aug_static, _, _ = evaluate_static(aug_model, x_xy[te], channels[te], los[te], noise)
    print(
        f"  Static (0 m): All={aug_static['overall']['rate_percent']:.2f}% | "
        f"LoS={aug_static['LoS']['rate_percent']:.2f}% | NLoS={aug_static['NLoS']['rate_percent']:.2f}% "
        f"[best_ep={aug_ep}, {aug_s:.1f}s]",
        flush=True,
    )

    loaded = noisy.load_models()
    cmp_models = {
        "wider_mlp": loaded["wider_mlp"][1],
        "fourier_clean": loaded["fourier_clean"][1],
        "fourier_gps_aug": aug_model,
    }
    routes, _ = ideal.replay()
    geoms = noisy.build_route_geoms(routes)
    cohorts = [
        noisy.prepare_road_speed_cohort(routes, geoms, scale),
        noisy.prepare_speed_sweep_cohort(routes, geoms, scale, 15.0, 1.0),
    ]

    aug_res = dict(static_0m=aug_static)
    for cohort in cohorts:
        cname = cohort["name"]
        n = len(cohort["los_end"])
        age = cohort["age_s"]
        opt_c = cal_opt_SE(cohort["target_h"], noise)
        opt_all = float(opt_c.mean())
        unit_dir = cohort["true_vel"] / np.maximum(cohort["true_speed"][:, None], 1e-12)
        aug_res[cname] = {}

        for loc_std in LOC_STDS:
            aug_res[cname][f"{int(loc_std)}m"] = {}
            cv_list, sn_list = [], []
            for seed in GPS_SEEDS:
                rng = np.random.default_rng([seed, 950, int(loc_std * 100), int(age * 1000)])
                errs = gnss_correlated_noise(REPORT_TIMES, n, loc_std, tau_s=5.0, jitter_std=0.2, rng=rng)
                rep = cohort["true_history"][-1] + errs[-1]
                v_hat = np.maximum(cohort["true_speed"] + (rng.normal(0.0, 0.2, size=n) if loc_std > 0 else 0.0), 0.0)
                cv_list.append(rep + (v_hat[:, None] * unit_dir) * age)
                sn = np.zeros((n, 2), dtype=float)
                for i in range(n):
                    sn[i] = noisy.local_project_and_advance(rep[i], geoms[cohort["route_ids"][i]], cohort["s0"][i], v_hat[i] * age)
                sn_list.append(sn)

            for mkey, net in cmp_models.items():
                cv_pcts = [float(100.0 * cal_SE(cohort["target_h"], noisy.infer_beams(net, xy_p, bounds), noise).mean() / opt_all) for xy_p in cv_list]
                sn_pcts = [float(100.0 * cal_SE(cohort["target_h"], noisy.infer_beams(net, xy_p, bounds), noise).mean() / opt_all) for xy_p in sn_list]
                aug_res[cname][f"{int(loc_std)}m"][mkey] = dict(
                    cv_odo=float(np.mean(cv_pcts)),
                    road_snapped=float(np.mean(sn_pcts)),
                )
        print(f"\n  {cname} (CV odo / Road-snapped at 2 m & 5 m GPS):")
        for mkey in cmp_models:
            r2 = aug_res[cname]["2m"][mkey]
            r5 = aug_res[cname]["5m"][mkey]
            print(f"    {mkey:16s} | 2m: CV={r2['cv_odo']:5.2f}% Snap={r2['road_snapped']:5.2f}% | 5m: CV={r5['cv_odo']:5.2f}% Snap={r5['road_snapped']:5.2f}%")

    payload = dict(
        purpose="Upgrade 5: SF training sample-size sweep (100-1000) & fresh 1.5 m GPS-noise-augmented Fourier RM",
        sample_efficiency=sweep_res,
        gps_augmented=aug_res,
        elapsed_s=round(perf_counter() - t0, 2),
    )
    (OUT / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    plot_results(sweep_res, aug_res)
    print(f"\nCompleted Upgrade 5 in {payload['elapsed_s']:.1f}s. Saved to {OUT}", flush=True)


if __name__ == "__main__":
    main()
