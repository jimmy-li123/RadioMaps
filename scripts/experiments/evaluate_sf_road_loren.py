"""Upgrade 2: Fair test of Road-Snapped Road-Aligned LOREN (D1) under along-road uncertainty.

Projects noisy GPS reports onto the known road first (removing cross-track error),
then compares Point Fourier RM, Isotropic LOREN, and Road-Aligned LOREN
(sigma_along = sqrt(sigma_gps^2 + (sigma_v * age)^2), sigma_across = 0.5 m)
across loc_std in {2, 5} m and speed error sigma_v in {0, 2, 5} m/s (3 seeds).
Zero new Sionna ray tracing.
"""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.experiments import evaluate_mobility_sf_ideal as ideal
from scripts.experiments import evaluate_mobility_sf_noisy as noisy
from scripts.experiments import evaluate_sf_baselines as base
from scripts.experiments import evaluate_sf_loren_and_trigger as lt
from utils.metrics import add_fading, cal_SE, cal_opt_SE
from utils.tracking import gnss_correlated_noise

STATIC = ROOT / "outputs/static/sf_r200_seed1_n1000"
OUT = ROOT / "outputs/mobility/sf_road_loren_seed1"

GPS_SEEDS = [1, 2, 3]
REPORT_TIMES = np.array([-0.4, -0.3, -0.2, -0.1, 0.0])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    t0 = perf_counter()

    cal = json.loads((STATIC / "calibration.json").read_text())
    scale = cal["channel_scale_train_max_abs"]
    bounds = np.array(cal["location_bounds_train"])
    noise = cal["noise_power"]

    with np.load(STATIC / "positions.npz") as p:
        xy_all = p["xyz"][:, :2]
        split = p["split"]
    tr = split == "train"
    xy_tr = xy_all[tr]
    h_tr = add_fading((np.load(STATIC / "CSI_raw.npy")[tr] / scale).astype(np.complex64), 0.1, seed=1)

    rm_fourier = noisy.load_models()["fourier_clean"][1]
    v_tr = noisy.infer_beams(rm_fourier, xy_tr, bounds)
    rate_mat = lt.precompute_training_rate_matrix(h_tr, v_tr, noise)

    routes, _ = ideal.replay()
    geoms = noisy.build_route_geoms(routes)
    cohorts = [
        noisy.prepare_road_speed_cohort(routes, geoms, scale),
        noisy.prepare_speed_sweep_cohort(routes, geoms, scale, 15.0, 1.0),
        noisy.prepare_speed_sweep_cohort(routes, geoms, scale, 30.0, 1.0),
    ]

    cases = [
        ("2m_v0", 2.0, 0.2),
        ("5m_v0", 5.0, 0.2),
        ("2m_v5", 2.0, 5.0),
        ("5m_v5", 5.0, 5.0),
    ]

    results = {}
    for cohort in cohorts:
        cname = cohort["name"]
        n = len(cohort["los_end"])
        age = cohort["age_s"]
        opt_c = cal_opt_SE(cohort["target_h"], noise)
        masks = noisy.subgroup_masks(cohort)
        results[cname] = {}

        for label, loc_std, v_std in cases:
            sigma_along = float(np.sqrt(loc_std ** 2 + (v_std * age) ** 2))
            se_pt, se_iso, se_road = [], [], []
            for seed in GPS_SEEDS:
                rng = np.random.default_rng([seed, 900, int(loc_std * 10), int(v_std * 10), int(age * 1000)])
                errs = gnss_correlated_noise(REPORT_TIMES, n, loc_std, tau_s=5.0, jitter_std=0.2, rng=rng)
                rep = cohort["true_history"][-1] + errs[-1]
                v_hat = np.maximum(cohort["true_speed"] + rng.normal(0.0, v_std, size=n), 0.0)

                snap_xy = np.zeros((n, 2), dtype=float)
                snap_tan = np.zeros((n, 2), dtype=float)
                for i in range(n):
                    g = geoms[cohort["route_ids"][i]]
                    p_now = noisy.local_project_and_advance(rep[i], g, cohort["s0"][i], v_hat[i] * age)
                    p_nxt = noisy.local_project_and_advance(rep[i], g, cohort["s0"][i], v_hat[i] * age + 0.5)
                    snap_xy[i] = p_now
                    dv = p_nxt - p_now
                    snap_tan[i] = dv / max(np.linalg.norm(dv), 1e-9)

                b_pt = noisy.infer_beams(rm_fourier, snap_xy, bounds)
                b_iso = lt.loren_select_beams(snap_xy, snap_tan, xy_tr, v_tr, rate_mat, sigma_m=sigma_along, road_aligned=False)
                b_road = lt.loren_select_beams(snap_xy, snap_tan, xy_tr, v_tr, rate_mat, sigma_m=sigma_along, road_aligned=True, across_m=0.5)

                se_pt.append(cal_SE(cohort["target_h"], b_pt, noise))
                se_iso.append(cal_SE(cohort["target_h"], b_iso, noise))
                se_road.append(cal_SE(cohort["target_h"], b_road, noise))

            results[cname][label] = base.summarise_rates(
                {"point_rm": np.stack(se_pt), "loren_iso": np.stack(se_iso), "loren_road": np.stack(se_road)},
                opt_c,
                masks,
            )

    (OUT / "results.json").write_text(json.dumps(dict(results=results, elapsed_s=round(perf_counter() - t0, 2)), indent=2) + "\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), constrained_layout=True)
    c_labels = ["2m GPS\n0.2 m/s", "5m GPS\n0.2 m/s", "2m GPS\n5 m/s", "5m GPS\n5 m/s"]
    x = np.arange(len(cases))
    w = 0.26
    for ax, (ck, title) in zip(axes, [("road_500ms", "Road 500 ms"), ("speed_15m", "15 m"), ("speed_30m", "30 m")]):
        for shift, mkey, lbl, col in [
            (-w, "point_rm", "Point Fourier RM (snapped)", "tab:gray"),
            (0.0, "loren_iso", "Isotropic LOREN (snapped)", "tab:orange"),
            (w, "loren_road", "Road-Aligned LOREN (D1)", "tab:blue"),
        ]:
            vals = [results[ck][c[0]][mkey]["all"]["rate_percent"] for c in cases]
            ax.bar(x + shift, vals, w, color=col, label=lbl)
        ax.set(xticks=x, xticklabels=c_labels, ylabel="RM / Perfect-CSI (%)", ylim=(75, 92), title=title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7.8, loc="lower left")
    fig.suptitle("Upgrade 2: Road-Snapped Point RM vs Isotropic LOREN vs Road-Aligned LOREN (D1, 3 seeds)")
    fig.savefig(OUT / "road_loren_comparison.png", dpi=160)
    plt.close(fig)

    print(f"Completed Upgrade 2 in {perf_counter() - t0:.1f}s.")
    for ck in ["road_500ms", "speed_15m", "speed_30m"]:
        print(f"\n=== {ck} (Road-Snapped, All users %) ===")
        for label, _, _ in cases:
            r = results[ck][label]
            print(
                f"  {label:6s} | Point RM={r['point_rm']['all']['rate_percent']:5.2f}% | "
                f"Iso LOREN={r['loren_iso']['all']['rate_percent']:5.2f}% | "
                f"Road LOREN={r['loren_road']['all']['rate_percent']:5.2f}%"
            )


if __name__ == "__main__":
    main()
