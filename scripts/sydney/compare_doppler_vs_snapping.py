"""Compare two Sydney channel models for a moving user, with no prediction.

Doppler: the user stays at its grid point; DeepMIMO rotates each fixed path's
phase. Snapping: the user's true later position p0 + v*T is matched to the
nearest dataset point and that point's saved channel is used. Both score the
same stale RM beam (t=0 report) and RP beam (slot-0 pilots, from Doppler CSI
because the user moves <3 cm by then). Trials whose nearest point is more than
--max-snap-m away are dropped from both models so the comparison stays paired.
"""

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "sydney-mpl-cache"))

import deepmimo as dm
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from data.dataset import load_mat
from models.radio_map import RadioMapNet
from models.reduced_pilot import ReducedPilotNet
from scripts.sydney.evaluate_static_baselines import load_checkpoint, predict_beams
from scripts.experiments.evaluate_rp_fixed_pilots_mobility import make_pilot_features
from utils.data_helpers import load_loc_bounds, pilot_cell_indices
from utils.metrics import add_error, cal_opt_SE, cal_SE, load_dataset, normalise_loc
from utils.tracking import path_on_grid


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-users", type=int, default=1024, help="Held-out test users to sample")
    parser.add_argument("--speeds", type=float, nargs="+", default=[5.0, 15.0, 30.0])
    parser.add_argument("--times-ms", type=float, nargs="+", default=[1, 10, 100, 200, 500, 1000],
                        help="Data times after the t=0 position report")
    parser.add_argument("--loc-std", type=float, default=0.0, help="Radial RMS GPS error of the t=0 report (m)")
    parser.add_argument("--gps-seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--velocity-seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--max-gap-m", type=float, default=0.75,
                        help="Drop trials whose true path passes further than this from any dataset point")
    parser.add_argument("--max-snap-m", type=float, default=1.0,
                        help="Drop trials whose nearest dataset point is further than this")
    return parser.parse_args()


def percent_optimal(rate, optimum):
    return float(100 * np.mean(rate) / np.mean(optimum))


def main():
    args = parse_args()
    eta = config.DEFAULT_ETA
    if eta != 50:
        raise ValueError("This comparison uses the saved 50% RP checkpoint")

    # Same held-out sample and headings as evaluate_mobility_paired.py.
    locations, saved_csi, los = load_dataset("sydney")
    with np.load(config.OUTPUTS_DIR / "splits/sydney_seed1_n1000.npz") as split:
        test_ids = split["test_idx"]
    if not 0 < args.n_users <= len(test_ids):
        raise ValueError("--n-users must be positive and no larger than the held-out test set")
    user_ids = np.sort(np.random.default_rng(config.RANDOM_SEED).choice(test_ids, size=args.n_users, replace=False))
    n_users = len(user_ids)
    heading = np.random.default_rng(args.velocity_seed).uniform(0, 2 * np.pi, n_users)
    direction = np.stack((np.cos(heading), np.sin(heading), np.zeros(n_users)), axis=1)
    tree = cKDTree(locations)

    raw_dir = config.RAW_DATA_DIR.resolve()
    power = load_mat(raw_dir / "power_t001_tx000_r000.mat")
    active_rows = np.flatnonzero(np.any(np.isfinite(power), axis=1))
    if len(active_rows) != len(locations):
        raise AssertionError("Raw receiver rows do not match processed Sydney users")
    raw_rows = active_rows[user_ids]
    dm.config.set("scenarios_folder", str(raw_dir.parent))
    dataset = dm.load(raw_dir.name, tx_sets={1: [0]}, rx_sets={0: raw_rows.tolist()}, max_paths=power.shape[1])
    if not np.allclose(dataset.rx_pos[:, :2], locations[user_ids]):
        raise AssertionError("DeepMIMO returned users in a different order")

    grid = json.loads((config.PROCESSED_DATA_DIR / "grid.json").read_text())
    if grid["n_subcarriers"] != config.NC or grid["subcarrier_spacing_hz"] != config.SUBCARRIER_SPACING_HZ:
        raise AssertionError("Processed Sydney frequency grid differs from config")
    params = dm.ChannelParameters(doppler=True)
    params.bs_antenna.shape = [config.NT, 1]
    params.bs_antenna.spacing = 0.5
    params.ue_antenna.shape = [1, 1]
    params.num_paths = power.shape[1]
    params.ofdm.subcarriers = config.NC
    params.ofdm.bandwidth = config.NC * config.SUBCARRIER_SPACING_HZ
    params.ofdm.selected_subcarriers = np.arange(config.NC)
    dataset.tx_vel = np.zeros(3)
    # Match the azimuth-only array and scaling used to train the saved models.
    dataset["aod_el"] = np.where(np.isfinite(dataset.aod_el), 90.0, np.nan)
    dataset.clear_cache_rotated_angles()
    scale = np.sqrt(config.NC) / grid["channel_normalization_max_abs"]

    # Clock: t=0 report, slot-0 pilots, then the requested data times.
    antenna, subcarrier, symbol, active = pilot_cell_indices(eta)
    pilot_symbols = np.unique(symbol[active])
    pilot_times_s = (pilot_symbols + 0.5) * config.SLOT_DURATION_S / config.NS
    data_times_s = np.asarray(args.times_ms, dtype=float) * 1e-3
    if pilot_times_s.max() >= data_times_s.min():
        raise AssertionError("Pilots must come before every data time")
    times_s = np.r_[0.0, pilot_times_s, data_times_s]
    pilot_time_indices = 1 + np.searchsorted(pilot_symbols, symbol)
    occupied_cells = np.unique(np.stack((subcarrier[active], symbol[active]), axis=1), axis=0)
    overhead = len(occupied_cells) / (config.NC * config.NS)

    baseline = json.loads((config.OUTPUTS_DIR / "static/evaluations/sydney_15khz_seed1_n1000_static.json").read_text())
    noise = float(baseline["conditions"]["noise_power"])
    rm = load_checkpoint(RadioMapNet, "RM")
    rp = load_checkpoint(ReducedPilotNet, "RP", eta=eta)

    # The stale RM beam comes from the t=0 report and never changes.
    report = add_error(locations, args.loc_std, seed=args.gps_seed)[user_ids]
    rm_beam = predict_beams(rm, normalise_loc(report, load_loc_bounds("sydney")).astype(np.float32))

    rows = []
    per_user = {key: [] for key in ("snap_index", "snap_m", "valid",
                                    "doppler_rm", "doppler_rp", "doppler_opt", "snap_rm", "snap_rp", "snap_opt")}
    for speed in args.speeds:
        dataset.rx_vel = speed * direction
        # DeepMIMO: (user, RX, TX, subcarrier, time). Repo: (user, subcarrier, RX, TX, time).
        channel = np.asarray(dataset.compute_channels(params, times=times_s)).transpose(0, 3, 1, 2, 4) * scale
        if channel.shape != (n_users, config.NC, 1, config.NT, len(times_s)):
            raise AssertionError(f"Unexpected moving CSI shape: {channel.shape}")
        relative_t0_error = np.linalg.norm(
            (channel[..., 0] - saved_csi[user_ids]).reshape(n_users, -1), axis=1
        ) / np.linalg.norm(saved_csi[user_ids].reshape(n_users, -1), axis=1)
        if np.max(relative_t0_error) > 1e-4:
            raise AssertionError(f"DeepMIMO t=0 channel differs from saved CSI: {relative_t0_error.max():.3g}")
        features = make_pilot_features(channel, (antenna, subcarrier, symbol, active), pilot_time_indices,
                                       noise, np.random.default_rng(config.RANDOM_SEED))
        rp_beam = predict_beams(rp, features)

        for index, data_time_s in enumerate(data_times_s):
            doppler_channel = channel[..., 1 + len(pilot_symbols) + index]
            true_later = locations[user_ids] + speed * data_time_s * direction[:, :2]
            snap_m, snap_index = tree.query(true_later)
            # Keep only paths that stay on open grid cells (no building crossings).
            valid = (snap_m <= args.max_snap_m) & path_on_grid(
                tree, locations[user_ids], speed * direction[:, :2], 0.0, data_time_s, args.max_gap_m)
            snap_channel = saved_csi[snap_index]

            rates = {
                "doppler_rm": cal_SE(doppler_channel, rm_beam, noise),
                "doppler_rp": cal_SE(doppler_channel, rp_beam, noise),
                "doppler_opt": cal_opt_SE(doppler_channel, noise),
                "snap_rm": cal_SE(snap_channel, rm_beam, noise),
                "snap_rp": cal_SE(snap_channel, rp_beam, noise),
                "snap_opt": cal_opt_SE(snap_channel, noise),
            }
            for name, rate in rates.items():
                if not np.all(np.isfinite(rate)):
                    raise AssertionError(f"Non-finite rate for {name}")
                per_user[name].append(rate)
            per_user["snap_index"].append(snap_index)
            per_user["snap_m"].append(snap_m)
            per_user["valid"].append(valid)

            # Both models are summarised on the same valid users.
            v = valid
            row = {
                "speed_m_s": float(speed), "data_time_ms": float(data_time_s * 1e3),
                "displacement_m": float(speed * data_time_s),
                "n_valid": int(v.sum()), "valid_fraction": float(v.mean()),
                "mean_snap_m": float(snap_m[v].mean()) if v.any() else None,
                "same_point_fraction": float(np.mean(snap_index[v] == user_ids[v])) if v.any() else None,
                "los_changed_fraction": float(np.mean(los[snap_index[v]] != los[user_ids[v]])) if v.any() else None,
            }
            if v.any():
                for model in ("doppler", "snap"):
                    row[f"{model}_rm_percent_optimal"] = percent_optimal(rates[f"{model}_rm"][v], rates[f"{model}_opt"][v])
                    row[f"{model}_rp_net_percent_optimal"] = percent_optimal(
                        rates[f"{model}_rp"][v] * (1 - overhead), rates[f"{model}_opt"][v])
            rows.append(row)
            if v.any():
                print(f"{speed:4g} m/s  T {data_time_s * 1e3:6g} ms ({speed * data_time_s:5.2f} m)  valid {v.mean():5.1%}: "
                      f"RM doppler {row['doppler_rm_percent_optimal']:.1f}% vs snap {row['snap_rm_percent_optimal']:.1f}%  |  "
                      f"RP net doppler {row['doppler_rp_net_percent_optimal']:.1f}% vs snap {row['snap_rp_net_percent_optimal']:.1f}%")

    output_dir = config.OUTPUTS_DIR / "mobility" / "channel_model_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / f"sydney_doppler_vs_snapping_n{n_users}"
    result = {
        "conditions": {
            "study": "stale RM and RP under fixed-path Doppler vs nearest-point snapping; no prediction",
            "n_users": n_users, "user_sample_seed": config.RANDOM_SEED, "velocity_seed": args.velocity_seed,
            "velocity_model": "one uniform random 2D heading per user, constant over the trial",
            "speeds_m_s": list(args.speeds), "data_times_ms": list(args.times_ms),
            "loc_std_m": args.loc_std, "gps_seed": args.gps_seed,
            "position_normalisation": "frozen legacy bounds (outputs/splits/sydney_loc_bounds.json)",
            "pilot_times_ms": (pilot_times_s * 1e3).tolist(), "pilot_overhead": overhead,
            "rp_pilots_from": "Doppler CSI at slot-0 pilot times for both models",
            "snap_candidates": "all filtered Sydney dataset points (train, validation and test)",
            "max_snap_m": args.max_snap_m, "max_gap_m": args.max_gap_m,
            "path_filter": "true path from t=0 to T sampled every 0.5 m; every sample within max_gap_m of a dataset point", "noise_power": noise, "fading_added": False,
            "snap_limitation": "snap offset is a ground-truth error (channel of a nearby point), not a navigation error",
        },
        "rows": rows,
    }
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    with stem.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Per-user arrays follow the row order: speed, then data time.
    np.savez_compressed(
        stem.with_suffix(".npz"), user_ids=user_ids, los=los[user_ids], heading_rad=heading,
        true_start_m=locations[user_ids], report_m=report,
        **{key: np.asarray(values) for key, values in per_user.items()},
    )
    print(f"Saved {len(rows)} rows to {stem}.json, .csv and .npz")


if __name__ == "__main__":
    main()
