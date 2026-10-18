"""Preview RM beam aging with a fixed old position and Sydney path Doppler.

This is a local fixed-path study, not a ray-traced trajectory or a replacement
for the common RM/RP/integration/SVM evaluator. No new position is estimated.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

# DeepMIMO imports Matplotlib; keep its cache in a writable location.
os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "sydney-mpl-cache")

import deepmimo as dm
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from data.dataset import load_mat
from models.radio_map import RadioMapNet
from utils.data_helpers import get_model_paths
from utils.metrics import add_error, cal_opt_SE, cal_SE, load_dataset, normalise_loc, normalise_V


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-users", type=int, default=256, help="Held-out test users to sample")
    args = parser.parse_args()

    locations, saved_csi, los = load_dataset("sydney")
    split_path = config.OUTPUTS_DIR / "splits/sydney_seed1_n1000.npz"
    with np.load(split_path) as split:
        test_ids = split["test_idx"]
    if not 0 < args.n_users <= len(test_ids):
        raise ValueError("--n-users must be positive and no larger than the held-out test set")
    rng = np.random.default_rng(config.RANDOM_SEED)
    user_ids = np.sort(rng.choice(test_ids, size=args.n_users, replace=False))

    # The checkpoint was trained with full-dataset, per-call normalization.
    # Keep exactly that legacy coordinate convention for this preview.
    noisy_locations = add_error(locations, config.DEFAULT_LOC_STD)
    rm_inputs = normalise_loc(noisy_locations).astype(np.float32)[user_ids]
    checkpoint, _ = get_model_paths("RM", "sydney", n_train=config.DEFAULT_N_TRAIN)
    model = RadioMapNet(config.NC, config.NT).to(config.DEVICE)
    model.load_state_dict(torch.load(checkpoint, map_location=config.DEVICE, weights_only=True))
    model.eval()
    with torch.no_grad():
        beam = model(torch.as_tensor(rm_inputs, dtype=torch.float32, device=config.DEVICE)).cpu().numpy()
    beam = normalise_V(beam)

    raw_dir = config.RAW_DATA_DIR.resolve()
    power = load_mat(raw_dir / "power_t001_tx000_r000.mat")
    active_rows = np.flatnonzero(np.any(np.isfinite(power), axis=1))
    if len(active_rows) != len(locations):
        raise AssertionError("Raw receiver rows do not match processed Sydney users")
    raw_rows = active_rows[user_ids]
    dm.config.set("scenarios_folder", str(raw_dir.parent))
    dataset = dm.load(
        raw_dir.name, tx_sets={1: [0]}, rx_sets={0: raw_rows.tolist()},
        max_paths=power.shape[1],
    )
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
    # Match the azimuth-only array and scaling used to train the saved RM.
    dataset["aod_el"] = np.where(np.isfinite(dataset.aod_el), 90.0, np.nan)
    dataset.clear_cache_rotated_angles()
    scale = np.sqrt(config.NC) / grid["channel_normalization_max_abs"]

    # RM only uses the report at t=0. These are later data times on the same
    # shared OFDM clock; no RP pilot timing enters the RM-only experiment.
    data_symbol = config.DATA_SYMBOL
    slot_offsets = np.asarray(config.SWEEP_DATA_SLOT_OFFSETS, dtype=int)
    data_times_s = config.SLOT_DURATION_S * (slot_offsets + (data_symbol + 0.5) / config.NS)
    times_s = np.r_[0.0, data_times_s]
    baseline = json.loads((config.OUTPUTS_DIR / "static/evaluations/sydney_15khz_seed1_n1000_static.json").read_text())
    noise = float(baseline["conditions"]["noise_power"])
    result_rows = []
    per_user_rm = []
    per_user_opt = []
    t0_max_relative_error = 0.0

    for speed in config.SWEEP_UE_SPEEDS_M_S:
        velocity = np.tile([speed, 0.0, 0.0], (len(user_ids), 1))
        dataset.rx_vel = velocity
        # DeepMIMO: (user, RX, TX, subcarrier, time). Repo: (user, subcarrier, RX, TX, time).
        channel = np.asarray(dataset.compute_channels(params, times=times_s)).transpose(0, 3, 1, 2, 4) * scale
        if channel.shape != (len(user_ids), config.NC, 1, config.NT, len(times_s)):
            raise AssertionError(f"Unexpected moving CSI shape: {channel.shape}")
        relative_error = np.linalg.norm(
            (channel[..., 0] - saved_csi[user_ids]).reshape(len(user_ids), -1), axis=1
        ) / np.linalg.norm(saved_csi[user_ids].reshape(len(user_ids), -1), axis=1)
        t0_max_relative_error = max(t0_max_relative_error, float(relative_error.max()))
        if np.any(relative_error > 1e-4):
            raise AssertionError(f"DeepMIMO t=0 channel mismatch at {speed} m/s: {relative_error.max():.3g}")
        if speed == 0 and not np.allclose(channel, channel[..., :1]):
            raise AssertionError("Zero-velocity channel changed across data times")

        for index, (slot_offset, time_s) in enumerate(zip(slot_offsets, data_times_s), start=1):
            data_channel = channel[..., index]
            rm_rate = cal_SE(data_channel, beam, noise)
            optimal_rate = cal_opt_SE(data_channel, noise)
            if not np.all(np.isfinite(rm_rate)) or not np.all(np.isfinite(optimal_rate)):
                raise AssertionError("Non-finite mobility rate")
            row = {
                "speed_m_s": float(speed),
                "slot_offset": int(slot_offset),
                "data_time_ms": float(time_s * 1e3),
                "position_report_age_ms": float(time_s * 1e3),
                "rm_mean_se_bps_hz": float(rm_rate.mean()),
                "optimal_mean_se_bps_hz": float(optimal_rate.mean()),
                "rm_percent_optimal": float(100 * rm_rate.mean() / optimal_rate.mean()),
            }
            result_rows.append(row)
            per_user_rm.append(rm_rate)
            per_user_opt.append(optimal_rate)
            print(f"{speed:4g} m/s  slot +{slot_offset}: RM {row['rm_mean_se_bps_hz']:.3f} bps/Hz, {row['rm_percent_optimal']:.2f}% of data-time optimum")

    output_dir = config.OUTPUTS_DIR / "mobility" / "rm_fixed_position"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"sydney_rm_fixed_position_mobility_n{len(user_ids)}"
    result = {
        "conditions": {
            "study": "naive RM with fixed old noisy position; local fixed-path Doppler",
            "n_test_users": len(user_ids),
            "n_los": int(np.sum(los[user_ids] == 1)),
            "n_nlos": int(np.sum(los[user_ids] == 0)),
            "seed": config.RANDOM_SEED,
            "gps_error_std_m": config.DEFAULT_LOC_STD,
            "velocity_direction": "+x in Sydney coordinates",
            "speeds_m_s": config.SWEEP_UE_SPEEDS_M_S,
            "slot_offsets": config.SWEEP_DATA_SLOT_OFFSETS,
            "data_symbol": data_symbol,
            "position_report_time_s": 0.0,
            "noise_power_from_static_common_evaluator": noise,
            "fading_added": False,
            "legacy_full_dataset_position_normalization": True,
            "max_t0_relative_channel_error": t0_max_relative_error,
        },
        "rows": result_rows,
    }
    (output_dir / f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(
        output_dir / f"{stem}.npz", user_ids=user_ids, raw_receiver_rows=raw_rows,
        los=los[user_ids], rm_se=np.asarray(per_user_rm), optimal_se=np.asarray(per_user_opt),
        noisy_report_m=noisy_locations[user_ids], true_start_m=locations[user_ids],
    )
    print(f"Saved {len(result_rows)} paired results to {output_dir / stem}.json")


if __name__ == "__main__":
    main()
