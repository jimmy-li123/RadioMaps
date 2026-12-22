"""Prediction from noisy position reports on Sydney, scored on snapped channels.

Each held-out user moves in a straight line with one seeded random heading.
It sends K timestamped reports ending at t=0, each with independent GPS noise.
Position estimators (stale report, true velocity, first/last difference,
least-squares line, constant-velocity Kalman filter) predict the position at
data time T. RM, GBM, CKM and the map-switched hybrid (GBM where the map says
LoS, else RM) choose beams for each prediction. Ground truth is the saved
channel of the dataset point nearest to the true later position (see
compare_doppler_vs_snapping.py); trials further than --max-snap-m are dropped.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from models.radio_map import RadioMapNet
from scripts.sydney.evaluate_static_baselines import geometry_beams, load_checkpoint, make_ckm_beams, predict_beams
from utils.data_helpers import load_loc_bounds, split_indices, subcarrier_frequency_offsets
from utils.metrics import cal_opt_SE, cal_SE, load_dataset, normalise_loc
from utils.tracking import difference_velocity, kalman_cv, least_squares_track, path_on_grid, predict_position


ESTIMATORS = ("stale", "true_velocity", "difference", "least_squares", "kalman")
BEAMS = ("RM", "GBM", "CKM", "hybrid")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-users", type=int, default=1024, help="Held-out test users to sample")
    parser.add_argument("--speeds", type=float, nargs="+", default=[5.0, 15.0, 30.0])
    parser.add_argument("--times-ms", type=float, nargs="+", default=[10, 100, 200, 500, 1000],
                        help="Data times after the last report")
    parser.add_argument("--loc-std", type=float, nargs="+", default=[0.0, 1.0, 2.0, 5.0],
                        help="Radial RMS GPS error per report (m)")
    parser.add_argument("--gps-seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--n-reports", type=int, default=5)
    parser.add_argument("--report-interval-ms", type=float, default=100.0)
    parser.add_argument("--accel-std", type=float, default=0.5, help="Kalman white-acceleration std (m/s^2)")
    parser.add_argument("--velocity-seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--max-gap-m", type=float, default=0.75,
                        help="Drop trials whose true path passes further than this from any dataset point")
    parser.add_argument("--max-snap-m", type=float, default=1.0)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.n_reports < 2:
        raise ValueError("--n-reports must be at least 2 to estimate velocity")

    # Same held-out sample and headings as the other mobility evaluators.
    locations, saved_csi, los, bs_location, aod = load_dataset("sydney", return_bsloc=True, return_aod=True)
    train_idx, _, _ = split_indices(len(locations), n_train=config.DEFAULT_N_TRAIN)
    with np.load(config.OUTPUTS_DIR / "splits/sydney_seed1_n1000.npz") as split:
        test_ids = split["test_idx"]
        if not np.array_equal(split["train_idx"], train_idx):
            raise AssertionError("Training users differ from the saved split")
    if not 0 < args.n_users <= len(test_ids):
        raise ValueError("--n-users must be positive and no larger than the held-out test set")
    user_ids = np.sort(np.random.default_rng(config.RANDOM_SEED).choice(test_ids, size=args.n_users, replace=False))
    n_users = len(user_ids)
    heading = np.random.default_rng(args.velocity_seed).uniform(0, 2 * np.pi, n_users)
    direction = np.stack((np.cos(heading), np.sin(heading)), axis=1)
    start = locations[user_ids]
    tree = cKDTree(locations)
    offsets = subcarrier_frequency_offsets("sydney")
    bounds = load_loc_bounds("sydney")

    baseline = json.loads((config.OUTPUTS_DIR / "static/evaluations/sydney_15khz_seed1_n1000_static.json").read_text())
    noise = float(baseline["conditions"]["noise_power"])
    rm = load_checkpoint(RadioMapNet, "RM")

    # Reports at t = -(K-1)*interval, ..., 0 along each user's true path.
    report_times = (np.arange(args.n_reports) - (args.n_reports - 1)) * args.report_interval_ms * 1e-3
    data_times_s = np.asarray(args.times_ms, dtype=float) * 1e-3

    def beams_for(position):
        _, map_index = tree.query(position)
        rm_beam = predict_beams(rm, normalise_loc(position, bounds).astype(np.float32))
        gbm_beam = geometry_beams(position, bs_location, offsets)
        return {
            "RM": rm_beam, "GBM": gbm_beam,
            "CKM": make_ckm_beams(position, locations[train_idx], aod[train_idx], offsets),
            "map_los": los[map_index] == 1,
        }

    rows = []
    for speed in args.speeds:
        velocity = speed * direction
        true_path = start[None] + velocity[None] * report_times[:, None, None]
        for data_time_s in data_times_s:
            true_later = start + velocity * data_time_s
            snap_m, snap_index = tree.query(true_later)
            # The whole true path, from the first report to T, must stay on open grid cells.
            valid = (snap_m <= args.max_snap_m) & path_on_grid(
                tree, start, velocity, report_times[0], data_time_s, args.max_gap_m)
            truth = saved_csi[snap_index]
            truth_los = los[snap_index] == 1
            optimum = cal_opt_SE(truth, noise)

            for loc_std in args.loc_std:
                for gps_seed in args.gps_seeds:
                    # Independent per-axis noise on every report; same draw for every speed/time.
                    rng = np.random.default_rng([gps_seed, int(round(loc_std * 1000))])
                    reports = true_path + rng.normal(0, loc_std / np.sqrt(2), true_path.shape)
                    estimates = {
                        "stale": (reports[-1], np.zeros_like(velocity)),
                        "true_velocity": (reports[-1], velocity),
                        "difference": difference_velocity(report_times, reports),
                        "least_squares": least_squares_track(report_times, reports),
                        "kalman": kalman_cv(report_times, reports, loc_std / np.sqrt(2), accel_std=args.accel_std)[:2],
                    }
                    for estimator in ESTIMATORS:
                        position_now, velocity_hat = estimates[estimator]
                        predicted = predict_position(position_now, velocity_hat, data_time_s)
                        beams = beams_for(predicted)
                        rates = {name: cal_SE(truth, beams[name], noise) for name in ("RM", "GBM", "CKM")}
                        rates["hybrid"] = np.where(beams["map_los"], rates["GBM"], rates["RM"])
                        position_error = np.linalg.norm(predicted - true_later, axis=1)
                        speed_error = np.linalg.norm(velocity_hat - velocity, axis=1)
                        for group, mask in (("all", valid), ("LoS", valid & truth_los), ("NLoS", valid & ~truth_los)):
                            row = {
                                "speed_m_s": speed, "data_time_ms": data_time_s * 1e3,
                                "displacement_m": speed * data_time_s, "loc_std_m": loc_std, "gps_seed": gps_seed,
                                "estimator": estimator, "group": group, "n": int(mask.sum()),
                                "valid_fraction": float(valid.mean()),
                                "mean_position_error_m": float(position_error[mask].mean()) if mask.any() else None,
                                "rms_velocity_error_m_s": float(np.sqrt(np.mean(speed_error[mask] ** 2))) if mask.any() else None,
                            }
                            for name in BEAMS:
                                row[f"{name}_percent_optimal"] = (
                                    float(100 * rates[name][mask].mean() / optimum[mask].mean()) if mask.any() else None)
                            rows.append(row)
            print(f"{speed:4g} m/s  T {data_time_s * 1e3:6g} ms ({speed * data_time_s:5.1f} m, valid {valid.mean():5.1%}) done")

    output_dir = config.OUTPUTS_DIR / "mobility" / "estimated_velocity"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / f"sydney_estimated_velocity_n{n_users}_k{args.n_reports}_dt{args.report_interval_ms:g}ms"
    conditions = {
        "study": "constant-velocity prediction from noisy reports; snapped ground-truth channels",
        "n_users": n_users, "user_sample_seed": config.RANDOM_SEED, "velocity_seed": args.velocity_seed,
        "velocity_model": "one uniform random 2D heading per user, constant over the trial",
        "speeds_m_s": list(args.speeds), "data_times_ms": list(args.times_ms),
        "loc_std_m": list(args.loc_std), "gps_seeds": list(args.gps_seeds),
        "gps_error_model": "independent per report; radial RMS, std/sqrt(2) per axis",
        "n_reports": args.n_reports, "report_interval_ms": args.report_interval_ms,
        "report_times_s": report_times.tolist(),
        "estimators": {
            "stale": "last report, no motion",
            "true_velocity": "last report + true velocity * T (oracle velocity)",
            "difference": "last report + (last - first) / elapsed * T",
            "least_squares": "straight-line fit through all reports",
            "kalman": f"constant-velocity Kalman, accel_std {args.accel_std} m/s^2, zero-velocity start",
        },
        "hybrid": "GBM where the dataset LoS flag of the nearest point to the prediction is LoS, else RM",
        "ckm": "inverse-distance average of the 3 nearest training users' ray-traced AoD",
        "ground_truth": "saved CSI of the nearest dataset point to the true later position",
        "max_snap_m": args.max_snap_m, "max_gap_m": args.max_gap_m,
        "path_filter": "true path from the first report to T sampled every 0.5 m; every sample within max_gap_m of a dataset point", "noise_power": noise, "fading_added": False,
        "position_normalisation": "frozen legacy bounds (outputs/splits/sydney_loc_bounds.json)",
    }
    stem.with_suffix(".json").write_text(json.dumps({"conditions": conditions, "rows": rows}, indent=2) + "\n")
    with stem.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {stem}.json and .csv")


if __name__ == "__main__":
    main()
