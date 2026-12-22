"""Naive constant-velocity prediction on Sydney, scored on snapped channels.

Each held-out user moves in a straight line with one seeded random heading.
At time T the true later position p0 + v*T is snapped to the nearest dataset
point and that point's saved channel is the ground truth (see
compare_doppler_vs_snapping.py). Methods use either the stale t=0 report or
the naive prediction report + v*T with the true velocity:

- RM / GBM: beam for the stale or predicted position
- RP: beam from the slot-0 pilots (stale by construction)
- integration: RP beam + stale or predicted RM beam
- SVM: chooses RM or integration from the t=0 report, before the pilots

With zero GPS error the predicted position equals the true later position,
so RM_pred is also the true-position (oracle input) RM.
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
import joblib
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from data.dataset import load_mat
from models.integrate import IntegrationNet
from models.radio_map import RadioMapNet
from models.reduced_pilot import ReducedPilotNet
from scripts.sydney.evaluate_static_baselines import geometry_beams, load_checkpoint, predict_beams
from scripts.experiments.evaluate_rp_fixed_pilots_mobility import make_pilot_features
from utils.data_helpers import load_loc_bounds, pilot_cell_indices, subcarrier_frequency_offsets
from utils.metrics import add_error, cal_opt_SE, cal_SE, load_dataset, normalise_loc
from utils.tracking import path_on_grid


METHODS = ("RM_stale", "RM_pred", "GBM_stale", "GBM_pred", "RP_net",
           "integration_stale_net", "integration_pred_net", "SVM_stale_net", "SVM_pred_net")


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


def integrate(model, rp_beam, rm_beam):
    features = np.concatenate(
        (np.real(rp_beam), np.imag(rp_beam), np.real(rm_beam), np.imag(rm_beam)), axis=-1
    ).astype(np.float32)
    return predict_beams(model, features)


def main():
    args = parse_args()
    eta = config.DEFAULT_ETA
    if eta != 50:
        raise ValueError("This evaluator uses the saved 50% RP/integration checkpoints")

    # Same held-out sample and headings as the other mobility evaluators.
    locations, saved_csi, los, bs_location = load_dataset("sydney", return_bsloc=True)
    with np.load(config.OUTPUTS_DIR / "splits/sydney_seed1_n1000.npz") as split:
        test_ids = split["test_idx"]
    if not 0 < args.n_users <= len(test_ids):
        raise ValueError("--n-users must be positive and no larger than the held-out test set")
    user_ids = np.sort(np.random.default_rng(config.RANDOM_SEED).choice(test_ids, size=args.n_users, replace=False))
    n_users = len(user_ids)
    heading = np.random.default_rng(args.velocity_seed).uniform(0, 2 * np.pi, n_users)
    direction = np.stack((np.cos(heading), np.sin(heading), np.zeros(n_users)), axis=1)
    tree = cKDTree(locations)
    offsets = subcarrier_frequency_offsets("sydney")

    # DeepMIMO is only needed for the slot-0 pilot channels.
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

    antenna, subcarrier, symbol, active = pilot_cell_indices(eta)
    pilot_symbols = np.unique(symbol[active])
    pilot_times_s = (pilot_symbols + 0.5) * config.SLOT_DURATION_S / config.NS
    data_times_s = np.asarray(args.times_ms, dtype=float) * 1e-3
    if pilot_times_s.max() >= data_times_s.min():
        raise AssertionError("Pilots must come before every data time")
    pilot_time_indices = 1 + np.searchsorted(pilot_symbols, symbol)
    occupied_cells = np.unique(np.stack((subcarrier[active], symbol[active]), axis=1), axis=0)
    overhead = len(occupied_cells) / (config.NC * config.NS)

    baseline = json.loads((config.OUTPUTS_DIR / "static/evaluations/sydney_15khz_seed1_n1000_static.json").read_text())
    noise = float(baseline["conditions"]["noise_power"])
    rm = load_checkpoint(RadioMapNet, "RM")
    rp = load_checkpoint(ReducedPilotNet, "RP", eta=eta)
    integration = load_checkpoint(IntegrationNet, "INT", eta=eta)
    svm = joblib.load(config.SAVED_MODELS_DIR / "SVM_sydney_n1000.joblib")
    bounds = load_loc_bounds("sydney")

    # Everything stale comes from the t=0 report; the SVM decides here too.
    report = add_error(locations, args.loc_std, seed=args.gps_seed)[user_ids]
    stale_input = normalise_loc(report, bounds).astype(np.float32)
    choice = svm.predict(stale_input)
    if not np.all(np.isin(choice, (0, 1))):
        raise AssertionError("SVM returned labels other than RM=0 and integration=1")
    rm_stale = predict_beams(rm, stale_input)
    gbm_stale = geometry_beams(report, bs_location, offsets)

    rows = []
    per_user = {key: [] for key in METHODS + ("optimal", "snap_index", "snap_m", "valid")}
    for speed in args.speeds:
        dataset.rx_vel = speed * direction
        channel = np.asarray(
            dataset.compute_channels(params, times=np.r_[0.0, pilot_times_s])
        ).transpose(0, 3, 1, 2, 4) * scale
        relative_t0_error = np.linalg.norm(
            (channel[..., 0] - saved_csi[user_ids]).reshape(n_users, -1), axis=1
        ) / np.linalg.norm(saved_csi[user_ids].reshape(n_users, -1), axis=1)
        if np.max(relative_t0_error) > 1e-4:
            raise AssertionError(f"DeepMIMO t=0 channel differs from saved CSI: {relative_t0_error.max():.3g}")
        features = make_pilot_features(channel, (antenna, subcarrier, symbol, active), pilot_time_indices,
                                       noise, np.random.default_rng(config.RANDOM_SEED))
        rp_beam = predict_beams(rp, features)
        integration_stale = integrate(integration, rp_beam, rm_stale)

        for data_time_s in data_times_s:
            displacement = speed * data_time_s * direction[:, :2]
            snap_m, snap_index = tree.query(locations[user_ids] + displacement)
            # Keep only paths that stay on open grid cells (no building crossings).
            valid = (snap_m <= args.max_snap_m) & path_on_grid(
                tree, locations[user_ids], speed * direction[:, :2], 0.0, data_time_s, args.max_gap_m)
            truth = saved_csi[snap_index]

            # Naive prediction with the true velocity.
            predicted = report + displacement
            rm_pred = predict_beams(rm, normalise_loc(predicted, bounds).astype(np.float32))
            integration_pred = integrate(integration, rp_beam, rm_pred)

            optimum = cal_opt_SE(truth, noise)
            rates = {
                "RM_stale": cal_SE(truth, rm_stale, noise),
                "RM_pred": cal_SE(truth, rm_pred, noise),
                "GBM_stale": cal_SE(truth, gbm_stale, noise),
                "GBM_pred": cal_SE(truth, geometry_beams(predicted, bs_location, offsets), noise),
                "RP_net": cal_SE(truth, rp_beam, noise) * (1 - overhead),
                "integration_stale_net": cal_SE(truth, integration_stale, noise) * (1 - overhead),
                "integration_pred_net": cal_SE(truth, integration_pred, noise) * (1 - overhead),
            }
            # Pilots are charged only for users the SVM sends to integration.
            rates["SVM_stale_net"] = np.where(choice == 0, rates["RM_stale"], rates["integration_stale_net"])
            rates["SVM_pred_net"] = np.where(choice == 0, rates["RM_pred"], rates["integration_pred_net"])
            for name in METHODS:
                if not np.all(np.isfinite(rates[name])):
                    raise AssertionError(f"Non-finite rate for {name}")
                per_user[name].append(rates[name])
            per_user["optimal"].append(optimum)
            per_user["snap_index"].append(snap_index)
            per_user["snap_m"].append(snap_m)
            per_user["valid"].append(valid)

            row = {
                "speed_m_s": float(speed), "data_time_ms": float(data_time_s * 1e3),
                "displacement_m": float(speed * data_time_s), "valid_fraction": float(valid.mean()),
                "n_valid": int(valid.sum()), "svm_pilot_fraction": float(np.mean(choice[valid])),
            }
            for name in METHODS:
                row[f"{name}_percent_optimal"] = float(100 * rates[name][valid].mean() / optimum[valid].mean())
            rows.append(row)
            print(f"{speed:4g} m/s  T {data_time_s * 1e3:6g} ms ({speed * data_time_s:5.2f} m, valid {valid.mean():5.1%}): "
                  + "  ".join(f"{name} {row[name + '_percent_optimal']:.1f}" for name in
                              ("RM_stale", "RM_pred", "GBM_pred", "RP_net", "integration_pred_net", "SVM_pred_net")))

    output_dir = config.OUTPUTS_DIR / "mobility" / "naive_prediction"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / f"sydney_naive_prediction_n{n_users}_loc{args.loc_std:g}m"
    result = {
        "conditions": {
            "study": "naive constant-velocity prediction (report + true v * T), snapped ground-truth channels",
            "n_users": n_users, "user_sample_seed": config.RANDOM_SEED, "velocity_seed": args.velocity_seed,
            "velocity_model": "one uniform random 2D heading per user, constant over the trial",
            "velocity_given_to_predictor": "true velocity (no velocity error)",
            "speeds_m_s": list(args.speeds), "data_times_ms": list(args.times_ms),
            "loc_std_m": args.loc_std, "gps_seed": args.gps_seed,
            "position_normalisation": "frozen legacy bounds (outputs/splits/sydney_loc_bounds.json)",
            "pilot_times_ms": (pilot_times_s * 1e3).tolist(), "pilot_overhead": overhead,
            "rp_pilots_from": "DeepMIMO Doppler CSI at slot-0 pilot times",
            "svm_rule": "chooses from the t=0 report before the pilots; pilots charged only when integration is chosen",
            "ground_truth": "saved CSI of the nearest dataset point to the true later position",
            "max_snap_m": args.max_snap_m, "max_gap_m": args.max_gap_m,
            "path_filter": "true path from t=0 to T sampled every 0.5 m; every sample within max_gap_m of a dataset point", "noise_power": noise, "fading_added": False,
            "note": "with loc_std=0, RM_pred and GBM_pred use the exact true later position",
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
        true_start_m=locations[user_ids], report_m=report, svm_choice=choice,
        **{key: np.asarray(values) for key, values in per_user.items()},
    )
    print(f"Saved {len(rows)} rows to {stem}.json, .csv and .npz")


if __name__ == "__main__":
    main()
