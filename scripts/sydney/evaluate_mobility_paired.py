"""Score RM, RP, integration and SVM on the same moving Sydney users.

Each held-out user gets one seeded random heading and keeps that constant
velocity for the whole trial. Channels use DeepMIMO fixed-path Doppler around
the user's grid point; the ray geometry is not updated, so this tests Doppler
and pilot ageing, not a channel at a new position. No method predicts motion:
RM uses the t=0 position report, RP uses the slot-0 pilots, integration uses
both, and the saved SVM picks RM or integration from the report alone.

Pass several --loc-std values and/or --gps-seeds to sweep GPS error.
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from data.dataset import load_mat
from models.integrate import IntegrationNet
from models.radio_map import RadioMapNet
from models.reduced_pilot import ReducedPilotNet
from scripts.sydney.evaluate_static_baselines import load_checkpoint, predict_beams
from scripts.experiments.evaluate_rp_fixed_pilots_mobility import make_pilot_features
from utils.data_helpers import load_loc_bounds, pilot_cell_indices
from utils.metrics import add_error, cal_opt_SE, cal_SE, load_dataset, normalise_loc


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-users", type=int, default=1024, help="Held-out test users to sample")
    parser.add_argument("--speeds", type=float, nargs="+", default=config.SWEEP_UE_SPEEDS_M_S)
    parser.add_argument("--slot-offsets", type=int, nargs="+", default=config.SWEEP_DATA_SLOT_OFFSETS,
                        help="Data slots after slot 0; slot k data is at about (k + 0.9) ms")
    parser.add_argument("--loc-std", type=float, nargs="+", default=[config.DEFAULT_LOC_STD],
                        help="Radial RMS GPS error(s) in metres")
    parser.add_argument("--gps-seeds", type=int, nargs="+", default=[config.RANDOM_SEED])
    parser.add_argument("--velocity-seed", type=int, default=config.RANDOM_SEED,
                        help="Seed for each user's random constant heading")
    return parser.parse_args()


def summary(rate, optimum):
    return {
        "mean_se_bps_hz": float(np.mean(rate)),
        "percent_optimal": float(100 * np.mean(rate) / np.mean(optimum)),
        "p10_se_bps_hz": float(np.percentile(rate, 10)),
    }


def main():
    args = parse_args()
    eta = config.DEFAULT_ETA
    if eta != 50:
        raise ValueError("This evaluator uses the saved 50% RP/integration checkpoints")

    # Same held-out sample as the RM/RP previews.
    locations, saved_csi, los = load_dataset("sydney")
    with np.load(config.OUTPUTS_DIR / "splits/sydney_seed1_n1000.npz") as split:
        test_ids = split["test_idx"]
    if not 0 < args.n_users <= len(test_ids):
        raise ValueError("--n-users must be positive and no larger than the held-out test set")
    user_ids = np.sort(np.random.default_rng(config.RANDOM_SEED).choice(test_ids, size=args.n_users, replace=False))
    n_users = len(user_ids)

    # One random constant heading per user, fixed for every speed and time.
    heading = np.random.default_rng(args.velocity_seed).uniform(0, 2 * np.pi, n_users)
    direction = np.stack((np.cos(heading), np.sin(heading), np.zeros(n_users)), axis=1)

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

    # Shared clock: position report at t=0, slot-0 pilots, later data symbols.
    antenna, subcarrier, symbol, active = pilot_cell_indices(eta)
    pilot_symbols = np.unique(symbol[active])
    pilot_times_s = (pilot_symbols + 0.5) * config.SLOT_DURATION_S / config.NS
    slot_offsets = np.asarray(args.slot_offsets, dtype=int)
    data_times_s = config.SLOT_DURATION_S * (slot_offsets + (config.DATA_SYMBOL + 0.5) / config.NS)
    if pilot_times_s.max() >= data_times_s.min():
        raise AssertionError("Pilots must come before every data symbol")
    times_s = np.r_[0.0, pilot_times_s, data_times_s]
    pilot_time_indices = 1 + np.searchsorted(pilot_symbols, symbol)
    occupied_cells = np.unique(np.stack((subcarrier[active], symbol[active]), axis=1), axis=0)
    overhead = len(occupied_cells) / (config.NC * config.NS)

    baseline = json.loads((config.OUTPUTS_DIR / "static/evaluations/sydney_15khz_seed1_n1000_static.json").read_text())
    noise = float(baseline["conditions"]["noise_power"])
    rm = load_checkpoint(RadioMapNet, "RM")
    rp = load_checkpoint(ReducedPilotNet, "RP", eta=eta)
    integration = load_checkpoint(IntegrationNet, "INT", eta=eta)
    svm = joblib.load(config.SAVED_MODELS_DIR / "SVM_sydney_n1000.joblib")

    # RM and SVM only see the t=0 report, so they depend on GPS error, not speed.
    # Noise is drawn for all users so a user keeps the static evaluator's draw.
    bounds = load_loc_bounds("sydney")
    gps_runs = []
    for loc_std in args.loc_std:
        for gps_seed in args.gps_seeds:
            noisy = add_error(locations, loc_std, seed=gps_seed)[user_ids]
            rm_input = normalise_loc(noisy, bounds).astype(np.float32)
            choice = svm.predict(rm_input)
            if not np.all(np.isin(choice, (0, 1))):
                raise AssertionError("SVM returned labels other than RM=0 and integration=1")
            gps_runs.append({"loc_std": loc_std, "gps_seed": gps_seed, "noisy": noisy,
                             "rm_beam": predict_beams(rm, rm_input), "choice": choice})

    rows = []
    methods = ("RM", "RP_raw", "RP_net", "integration_raw", "integration_net", "SVM_net")
    per_user = {name: [] for name in methods + ("optimal",)}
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
        if speed == 0 and not np.allclose(channel, channel[..., :1]):
            raise AssertionError("Zero-velocity CSI changed between pilot or data symbols")

        # Paired pilot noise across speeds; RP sees only pilots before the data.
        features = make_pilot_features(channel, (antenna, subcarrier, symbol, active), pilot_time_indices,
                                       noise, np.random.default_rng(config.RANDOM_SEED))
        rp_beam = predict_beams(rp, features)

        for run in gps_runs:
            integration_input = np.concatenate(
                (np.real(rp_beam), np.imag(rp_beam), np.real(run["rm_beam"]), np.imag(run["rm_beam"])), axis=-1
            ).astype(np.float32)
            integration_beam = predict_beams(integration, integration_input)
            for index, (offset, data_time_s) in enumerate(zip(slot_offsets, data_times_s)):
                data_channel = channel[..., 1 + len(pilot_symbols) + index]
                optimum = cal_opt_SE(data_channel, noise)
                rates = {
                    "RM": cal_SE(data_channel, run["rm_beam"], noise),
                    "RP_raw": cal_SE(data_channel, rp_beam, noise),
                    "integration_raw": cal_SE(data_channel, integration_beam, noise),
                }
                rates["RP_net"] = rates["RP_raw"] * (1 - overhead)
                rates["integration_net"] = rates["integration_raw"] * (1 - overhead)
                # Pilots are charged only for users the SVM sends to integration.
                rates["SVM_net"] = np.where(run["choice"] == 0, rates["RM"], rates["integration_net"])
                for name in methods:
                    if not np.all(np.isfinite(rates[name])):
                        raise AssertionError(f"Non-finite rate for {name}")
                    per_user[name].append(rates[name])
                per_user["optimal"].append(optimum)
                row = {
                    "speed_m_s": float(speed), "loc_std_m": run["loc_std"], "gps_seed": run["gps_seed"],
                    "slot_offset": int(offset), "data_time_ms": float(data_time_s * 1e3),
                    "pilot_age_ms": float((data_time_s - pilot_times_s.max()) * 1e3),
                    "svm_pilot_fraction": float(np.mean(run["choice"])),
                    "optimal_mean_se_bps_hz": float(optimum.mean()),
                }
                for name in methods:
                    for key, value in summary(rates[name], optimum).items():
                        row[f"{name}_{key}"] = value
                rows.append(row)
                print(f"{speed:4g} m/s  GPS {run['loc_std']:g} m (seed {run['gps_seed']})  data {data_time_s * 1e3:5.2f} ms: "
                      + "  ".join(f"{name} {row[name + '_percent_optimal']:.1f}%" for name in ("RM", "RP_net", "integration_net", "SVM_net")))

    output_dir = config.OUTPUTS_DIR / "mobility" / "paired"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / f"sydney_paired_random_velocity_n{n_users}"
    result = {
        "conditions": {
            "study": "paired RM/RP/integration/SVM, random constant heading per user, no motion prediction",
            "n_users": n_users, "n_los": int(np.sum(los[user_ids] == 1)), "n_nlos": int(np.sum(los[user_ids] == 0)),
            "user_sample_seed": config.RANDOM_SEED, "velocity_seed": args.velocity_seed,
            "velocity_model": "one uniform random 2D heading per user, constant over the trial",
            "speeds_m_s": list(args.speeds), "loc_std_m": list(args.loc_std), "gps_seeds": list(args.gps_seeds),
            "gps_error_definition": "radial RMS; std/sqrt(2) per axis; report at t=0",
            "position_normalisation": "frozen legacy bounds (outputs/splits/sydney_loc_bounds.json)",
            "pilot_density_percent": eta, "pilot_times_ms": (pilot_times_s * 1e3).tolist(),
            "pilot_recovery": "ideal orthogonal-code separation of two antenna values per cell; no waveform receiver",
            "pilot_overhead": overhead, "data_symbol_zero_based": config.DATA_SYMBOL,
            "slot_offsets": slot_offsets.tolist(), "noise_power": noise,
            "fading_added": False, "ray_geometry_updated": False,
            "svm_rule": "location-only choice before pilots; pilots charged only when integration is chosen",
        },
        "rows": rows,
    }
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    with stem.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Per-user rates follow the row order: speed, then GPS run, then data time.
    np.savez_compressed(
        stem.with_suffix(".npz"), user_ids=user_ids, raw_receiver_rows=raw_rows, los=los[user_ids],
        heading_rad=heading, true_start_m=locations[user_ids],
        **{f"{name}_se": np.asarray(values) for name, values in per_user.items()},
    )
    print(f"Saved {len(rows)} rows to {stem}.json, .csv and .npz")


if __name__ == "__main__":
    main()
