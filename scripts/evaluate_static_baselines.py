"""Evaluate all six Sydney methods on the same static test users and channel.

Pass several --loc-std values and/or --gps-seeds to sweep GPS error. The
channel, fading and pilot noise stay fixed; only the GPS draw changes.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.spatial.distance import cdist

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from models.integrate import IntegrationNet
from models.radio_map import RadioMapNet
from models.reduced_pilot import ReducedPilotNet
from utils.data_helpers import (
    get_model_paths,
    load_loc_bounds,
    prepare_pilot_features,
    split_indices,
    subcarrier_frequency_offsets,
)
from utils.metrics import (
    add_error,
    add_fading,
    cal_opt_SE,
    cal_SE,
    load_dataset,
    normalise_loc,
    normalise_V,
)


def load_checkpoint(model_class, name, eta=None):
    path, _ = get_model_paths(name, "sydney", eta=eta, n_train=1000)
    if not path.exists():
        raise FileNotFoundError(f"Required n1000 checkpoint missing: {path}")
    model = model_class(config.NC, config.NT).to(config.DEVICE)
    model.load_state_dict(torch.load(path, map_location=config.DEVICE, weights_only=True))
    model.eval()
    return model


def predict_beams(model, features, batch_size=256):
    beams = []
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            batch = torch.as_tensor(features[start:start + batch_size], dtype=torch.float32, device=config.DEVICE)
            beams.append(model(batch).cpu().numpy())
    return normalise_V(np.concatenate(beams, axis=0))


def geometry_beams(noisy_test_locations, bs_location, offsets):
    angle = np.arctan2(
        noisy_test_locations[:, 1] - bs_location[0, 1],
        noisy_test_locations[:, 0] - bs_location[0, 0],
    )
    wavelength = config.C / (config.FC + offsets)[None, :, None, None]
    antenna = np.arange(config.NT)[None, None, :, None]
    phase = -2 * np.pi * antenna * config.ANTENNA_SPACING * np.sin(angle)[:, None, None, None] / wavelength
    return normalise_V(np.exp(1j * phase).astype(np.complex64))


def make_ckm_beams(noisy_test_locations, train_locations, train_aod, offsets):
    distance = cdist(noisy_test_locations, train_locations)
    nearest = np.argpartition(distance, kth=3, axis=1)[:, :3]
    nearest_distance = np.take_along_axis(distance, nearest, axis=1)
    weights = 1 / (nearest_distance + 1e-12)
    weights /= weights.sum(axis=1, keepdims=True)
    angles = np.deg2rad(train_aod[nearest])
    angle = np.arctan2(
        np.sum(weights * np.sin(angles), axis=1),
        np.sum(weights * np.cos(angles), axis=1),
    )
    wavelength = config.C / (config.FC + offsets)[None, :, None, None]
    antenna = np.arange(config.NT)[None, None, :, None]
    phase = -2 * np.pi * antenna * config.ANTENNA_SPACING * np.sin(angle)[:, None, None, None] / wavelength
    return normalise_V(np.exp(1j * phase).astype(np.complex64))


def summary(rate, optimum, los):
    result = {
        "mean_se_bps_hz": float(np.mean(rate)),
        "percent_optimal": float(100 * np.mean(rate) / np.mean(optimum)),
        "p10_se_bps_hz": float(np.percentile(rate, 10)),
    }
    for value, name in ((1, "los_percent_optimal"), (0, "nlos_percent_optimal")):
        mask = los == value
        result[name] = float(100 * np.mean(rate[mask]) / np.mean(optimum[mask])) if np.any(mask) else None
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loc-std", type=float, nargs="+", default=[config.DEFAULT_LOC_STD],
                        help="Radial RMS GPS error(s) in metres; several values run a sweep")
    parser.add_argument("--gps-seeds", type=int, nargs="+", default=[config.RANDOM_SEED],
                        help="GPS noise seed(s); every error level runs with every seed")
    return parser.parse_args()


def run_stem(loc_std, gps_seed):
    # The default run keeps the original file name as the reference result.
    if loc_std == config.DEFAULT_LOC_STD and gps_seed == config.RANDOM_SEED:
        return "sydney_15khz_seed1_n1000_static"
    return f"sydney_15khz_seed1_n1000_static_loc{loc_std:g}m_gps{gps_seed}"


def main():
    args = parse_args()
    dataset = "sydney"
    n_train = 1000
    eta = config.DEFAULT_ETA
    snr = config.DEFAULT_SNR
    fading_ratio = config.DEFAULT_FADING_RATIO
    if eta != 50:
        raise ValueError("This run requires the saved 50% pilot checkpoints")

    locations, csi, los, bs_location, aod = load_dataset(dataset, return_bsloc=True, return_aod=True)
    if bs_location is None or aod is None:
        raise ValueError("GBM and CKM require BS location and ray-traced AoD")
    train_idx, val_idx, test_idx = split_indices(len(locations), n_train=n_train)
    split_path = config.OUTPUTS_DIR / "splits" / "sydney_seed1_n1000.npz"
    with np.load(split_path) as saved:
        for name, current in (("train_idx", train_idx), ("val_idx", val_idx), ("test_idx", test_idx)):
            if not np.array_equal(saved[name], current):
                raise AssertionError(f"Current {name} differs from the saved Sydney split")
    if len(np.unique(np.concatenate((train_idx, val_idx, test_idx)))) != len(train_idx) + len(val_idx) + len(test_idx):
        raise AssertionError("Training, validation and test users overlap")

    offsets = subcarrier_frequency_offsets(dataset)
    if not np.allclose(np.diff(offsets), 15_000):
        raise AssertionError("Sydney grid is not spaced by 15 kHz")

    # One channel realization and pilot draw shared by every GPS error run.
    channel = add_fading(csi, fading_ratio)
    bounds = load_loc_bounds(dataset)
    pilot_features = prepare_pilot_features(channel, snr, eta)
    test_channel = channel[test_idx]
    test_los = los[test_idx]
    train_channel = channel[train_idx]
    power = np.linalg.norm(train_channel) ** 2 / np.prod(train_channel.shape)
    noise = power / (10 ** (snr / 10))
    overhead = (eta / 100) * 16 / (config.NC * config.NS)

    rm = load_checkpoint(RadioMapNet, "RM")
    rp = load_checkpoint(ReducedPilotNet, "RP", eta=eta)
    integration = load_checkpoint(IntegrationNet, "INT", eta=eta)
    svm_path = config.SAVED_MODELS_DIR / "SVM_sydney_n1000.joblib"
    if not svm_path.exists():
        raise FileNotFoundError(f"Required n1000 selector missing: {svm_path}")
    svm = joblib.load(svm_path)

    # RP uses pilots only, so it does not change with GPS error.
    rp_beams = predict_beams(rp, pilot_features[test_idx])
    del pilot_features
    optimum = cal_opt_SE(test_channel, noise)
    rp_raw = cal_SE(test_channel, rp_beams, noise)
    output_dir = config.OUTPUTS_DIR / "static" / "evaluations"
    output_dir.mkdir(parents=True, exist_ok=True)
    sweep_rows = []

    for loc_std in args.loc_std:
        for gps_seed in args.gps_seeds:
            print(f"\n=== GPS error {loc_std:g} m radial RMS, seed {gps_seed} ===")
            result, rates = evaluate_gps(
                loc_std, gps_seed, locations, bounds, test_idx, train_idx, val_idx, test_channel, test_los,
                optimum, noise, overhead, rm, integration, svm, rp_beams, rp_raw, bs_location, aod, offsets,
                dataset, snr, fading_ratio, eta,
            )
            stem = run_stem(loc_std, gps_seed)
            (output_dir / f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n")
            np.savez_compressed(
                output_dir / f"{stem}.npz",
                test_idx=test_idx,
                los=test_los,
                optimal_se=optimum,
                svm_choice=rates.pop("svm_choice"),
                gps_error_m=rates.pop("gps_error_m"),
                **{f"{name}_se": rate for name, rate in rates.items()},
            )
            print(f"Saved {output_dir / stem}.json and .npz")
            for name, item in result["methods"].items():
                sweep_rows.append({"loc_std_m": loc_std, "gps_seed": gps_seed, "method": name, **item})

    if len(sweep_rows) > len(result["methods"]):
        sweep_path = output_dir / "sydney_15khz_seed1_n1000_gps_sweep.csv"
        with sweep_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(sweep_rows[0]))
            writer.writeheader()
            writer.writerows(sweep_rows)
        print(f"\nSaved sweep table {sweep_path}")


def evaluate_gps(loc_std, gps_seed, locations, bounds, test_idx, train_idx, val_idx, test_channel, test_los,
                 optimum, noise, overhead, rm, integration, svm, rp_beams, rp_raw, bs_location, aod, offsets,
                 dataset, snr, fading_ratio, eta):
    noisy_locations = add_error(locations, loc_std, seed=gps_seed)
    rm_locations = normalise_loc(noisy_locations, bounds).astype(np.float32)
    rm_beams = predict_beams(rm, rm_locations[test_idx])
    integration_input = np.concatenate(
        (np.real(rp_beams), np.imag(rp_beams), np.real(rm_beams), np.imag(rm_beams)), axis=-1
    ).astype(np.float32)
    integration_beams = predict_beams(integration, integration_input)
    del integration_input

    gbm_beams = geometry_beams(noisy_locations[test_idx], bs_location, offsets)
    ckm_beams = make_ckm_beams(noisy_locations[test_idx], locations[train_idx], aod[train_idx], offsets)
    rates = {
        "RM": cal_SE(test_channel, rm_beams, noise),
        "RP_raw": rp_raw,
        "integration_raw": cal_SE(test_channel, integration_beams, noise),
        "GBM": cal_SE(test_channel, gbm_beams, noise),
        "CKM": cal_SE(test_channel, ckm_beams, noise),
    }
    rates["RP_net"] = rates["RP_raw"] * (1 - overhead)
    rates["integration_net"] = rates["integration_raw"] * (1 - overhead)
    choices = svm.predict(rm_locations[test_idx])
    if not np.all(np.isin(choices, (0, 1))):
        raise AssertionError("SVM returned labels other than RM=0 and integration=1")
    rates["SVM_net"] = np.where(choices == 0, rates["RM"], rates["integration_net"])
    rates["oracle_RM_integration"] = np.maximum(rates["RM"], rates["integration_net"])
    for name, rate in rates.items():
        if rate.shape != optimum.shape or not np.all(np.isfinite(rate)):
            raise AssertionError(f"Invalid per-user rates for {name}")

    result = {
        "conditions": {
            "dataset": dataset,
            "grid_spacing_hz": 15000,
            "seed": config.RANDOM_SEED,
            "gps_seed": gps_seed,
            "n_train": len(train_idx),
            "n_validation": len(val_idx),
            "n_test": len(test_idx),
            "snr_db": snr,
            "fading_ratio": fading_ratio,
            "gps_error_std_m": loc_std,
            "gps_error_definition": "radial RMS; std/sqrt(2) per axis",
            "measured_gps_rms_m": float(np.sqrt(np.mean(np.sum((noisy_locations[test_idx] - locations[test_idx]) ** 2, axis=1)))),
            "pilot_density_percent": eta,
            "assumed_pilot_overhead": overhead,
            "noise_power": float(noise),
            "optimal_mean_se_bps_hz": float(np.mean(optimum)),
            "svm_oracle_choice_accuracy": float(np.mean(choices == (rates["integration_net"] > rates["RM"]))),
        },
        "methods": {name: summary(rate, optimum, test_los) for name, rate in rates.items()},
    }
    print(f"Shared evaluation: {len(test_idx)} test users, noise={noise:.6g}, overhead={100 * overhead:.4f}%")
    print(f"Optimal mean SE: {np.mean(optimum):.3f} bps/Hz")
    for name, item in result["methods"].items():
        print(f"{name:24s} {item['mean_se_bps_hz']:.3f} bps/Hz  {item['percent_optimal']:.3f}% optimal")
    rates["svm_choice"] = choices
    rates["gps_error_m"] = noisy_locations[test_idx] - locations[test_idx]
    return result, rates


if __name__ == "__main__":
    main()
