"""Score the saved RP model with ideal recovered, shared-cell Sydney pilots.

Two active antennas occupy each pilot cell as in Yang et al. Their channel
values are assumed ideally separated by orthogonal codes; the code waveform
is not simulated. Pilots occur only in slot 0 and the beam is then held.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "sydney-mpl-cache"))

import deepmimo as dm
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from data.dataset import load_mat
from models.reduced_pilot import ReducedPilotNet
from utils.data_helpers import get_model_paths, pilot_cell_indices
from utils.metrics import cal_opt_SE, cal_SE, load_dataset, normalise_V


def make_pilot_features(channel, active_pilot, pilot_time_indices, noise_power, noise):
    """Turn channel samples at their actual pilot times into saved-RP inputs."""
    antenna, subcarrier, _, active = active_pilot
    n_users = channel.shape[0]
    received = np.zeros((n_users, config.NT), dtype=np.complex64)
    selected = channel[:, subcarrier[active], 0, antenna[active], pilot_time_indices[active]]
    if selected.shape != (n_users, int(active.sum())):
        raise AssertionError(f"Unexpected selected-pilot shape: {selected.shape}")
    noise_std = np.sqrt(noise_power / 2)
    received[:, active] = selected + noise_std * (
        noise.standard_normal(selected.shape) + 1j * noise.standard_normal(selected.shape)
    )
    norm = np.linalg.norm(received, axis=1, keepdims=True)
    received /= np.maximum(norm, 1e-12)
    features = np.repeat(received[:, None, :], config.NC, axis=1)
    return np.stack((features.real, features.imag), axis=-1).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-users", type=int, default=1024)
    args = parser.parse_args()
    eta = config.DEFAULT_ETA
    if eta != 50:
        raise ValueError("The mobility preview currently uses the saved 50% RP checkpoint")

    rm_stem = config.OUTPUTS_DIR / "mobility" / "rm_fixed_position" / f"sydney_rm_fixed_position_mobility_n{args.n_users}"
    rm_report = json.loads(rm_stem.with_suffix(".json").read_text())
    with np.load(rm_stem.with_suffix(".npz")) as saved:
        user_ids = saved["user_ids"].copy()
        raw_rows = saved["raw_receiver_rows"].copy()
        rm_se = saved["rm_se"].copy()
        rm_opt = saved["optimal_se"].copy()
    if user_ids.shape != (args.n_users,):
        raise AssertionError("RM preview has a different number of users")
    locations, saved_csi, los = load_dataset("sydney")
    power = load_mat(config.RAW_DATA_DIR.resolve() / "power_t001_tx000_r000.mat")
    active_rows = np.flatnonzero(np.any(np.isfinite(power), axis=1))
    if not np.array_equal(active_rows[user_ids], raw_rows):
        raise AssertionError("RM preview raw receiver rows differ")

    antenna, subcarrier, symbol, active = pilot_cell_indices(eta)
    pilot_symbols = np.unique(symbol[active])
    pilot_times_s = (pilot_symbols + 0.5) * config.SLOT_DURATION_S / config.NS
    slot_offsets = np.asarray(config.SWEEP_DATA_SLOT_OFFSETS, dtype=int)
    data_times_s = config.SLOT_DURATION_S * (slot_offsets + (config.DATA_SYMBOL + 0.5) / config.NS)
    if not np.array_equal(pilot_symbols, [2, 11]) or pilot_times_s.max() >= data_times_s.min():
        raise AssertionError("The default RP pilots must be in Fig. 3 columns 3 and 12, before data")
    times_s = np.r_[0.0, pilot_times_s, data_times_s]
    pilot_time_indices = 1 + np.searchsorted(pilot_symbols, symbol)

    grid = json.loads((config.PROCESSED_DATA_DIR / "grid.json").read_text())
    if grid["n_subcarriers"] != config.NC or grid["subcarrier_spacing_hz"] != config.SUBCARRIER_SPACING_HZ:
        raise AssertionError("Processed Sydney frequency grid differs from config")
    dm.config.set("scenarios_folder", str(config.RAW_DATA_DIR.resolve().parent))
    dataset = dm.load(
        config.RAW_DATA_DIR.name, tx_sets={1: [0]}, rx_sets={0: raw_rows.tolist()},
        max_paths=power.shape[1],
    )
    if not np.allclose(dataset.rx_pos[:, :2], locations[user_ids]):
        raise AssertionError("DeepMIMO returned users in a different order")
    params = dm.ChannelParameters(doppler=True)
    params.bs_antenna.shape = [config.NT, 1]
    params.bs_antenna.spacing = 0.5
    params.ue_antenna.shape = [1, 1]
    params.num_paths = power.shape[1]
    params.ofdm.subcarriers = config.NC
    params.ofdm.bandwidth = config.NC * config.SUBCARRIER_SPACING_HZ
    params.ofdm.selected_subcarriers = np.arange(config.NC)
    dataset.tx_vel = np.zeros(3)
    dataset["aod_el"] = np.where(np.isfinite(dataset.aod_el), 90.0, np.nan)
    dataset.clear_cache_rotated_angles()
    scale = np.sqrt(config.NC) / grid["channel_normalization_max_abs"]

    checkpoint, _ = get_model_paths("RP", "sydney", eta=eta, n_train=config.DEFAULT_N_TRAIN)
    model = ReducedPilotNet(config.NC, config.NT).to(config.DEVICE)
    model.load_state_dict(torch.load(checkpoint, map_location=config.DEVICE, weights_only=True))
    model.eval()
    baseline = json.loads((config.OUTPUTS_DIR / "static/evaluations/sydney_15khz_seed1_n1000_static.json").read_text())
    noise_power = float(baseline["conditions"]["noise_power"])
    # Use paired noise across speeds so a speed difference does not also change
    # the pilot-noise draw. The model sees only the observed noisy pilot values.
    occupied_cells = np.unique(np.stack((subcarrier[active], symbol[active]), axis=1), axis=0)
    if len(occupied_cells) != 8 or int(active.sum()) != 16:
        raise AssertionError("Expected 16 active antenna values in 8 shared pilot cells")
    rho_paper = len(occupied_cells) / (config.NC * config.NS)
    rows, rp_raw_rows, optimal_rows = [], [], []
    for speed_index, speed in enumerate(config.SWEEP_UE_SPEEDS_M_S):
        dataset.rx_vel = np.tile([speed, 0.0, 0.0], (len(user_ids), 1))
        channel = np.asarray(dataset.compute_channels(params, times=times_s)).transpose(0, 3, 1, 2, 4) * scale
        if channel.shape != (len(user_ids), config.NC, 1, config.NT, len(times_s)):
            raise AssertionError(f"Unexpected moving CSI shape: {channel.shape}")
        if speed == 0 and not np.allclose(channel, channel[..., :1]):
            raise AssertionError("Zero-velocity CSI changed between pilot or data symbols")
        relative_t0_error = np.linalg.norm(
            (channel[..., 0] - saved_csi[user_ids]).reshape(len(user_ids), -1), axis=1
        ) / np.linalg.norm(saved_csi[user_ids].reshape(len(user_ids), -1), axis=1)
        if np.max(relative_t0_error) > 1e-4:
            raise AssertionError(f"DeepMIMO starting CSI differs from saved CSI: {relative_t0_error.max():.3g}")
        features = make_pilot_features(
            channel, (antenna, subcarrier, symbol, active), pilot_time_indices,
            noise_power, np.random.default_rng(config.RANDOM_SEED),
        )
        with torch.no_grad():
            beam = model(torch.as_tensor(features, dtype=torch.float32, device=config.DEVICE)).cpu().numpy()
        beam = normalise_V(beam)
        for offset_index, (offset, data_time_s) in enumerate(zip(slot_offsets, data_times_s)):
            data_channel = channel[..., 1 + len(pilot_symbols) + offset_index]
            rp_raw = cal_SE(data_channel, beam, noise_power)
            optimum = cal_opt_SE(data_channel, noise_power)
            row_index = speed_index * len(slot_offsets) + offset_index
            rm_row = rm_report["rows"][row_index]
            if rm_row["speed_m_s"] != speed or rm_row["slot_offset"] != offset or not np.isclose(rm_row["data_time_ms"], data_time_s * 1e3):
                raise AssertionError("RM and RP rows use different trials or data times")
            if not np.allclose(optimum, rm_opt[row_index], rtol=1e-5, atol=1e-6):
                raise AssertionError("RM and RP were not scored on the same channel")
            rows.append({
                "speed_m_s": float(speed), "slot_offset": int(offset),
                "data_time_ms": float(data_time_s * 1e3),
                "last_pilot_age_ms": float((data_time_s - pilot_times_s.max()) * 1e3),
                "rm_mean_se_bps_hz": float(rm_se[row_index].mean()),
                "rp_raw_mean_se_bps_hz": float(rp_raw.mean()),
                "rp_paper_penalty_mean_se_bps_hz": float(rp_raw.mean() * (1 - rho_paper)),
                "optimal_mean_se_bps_hz": float(optimum.mean()),
            })
            rp_raw_rows.append(rp_raw)
            optimal_rows.append(optimum)
            print(f"{speed:4g} m/s  slot +{offset}: RM {rm_se[row_index].mean():.3f}, RP raw {rp_raw.mean():.3f}, RP paper-net {rp_raw.mean() * (1-rho_paper):.3f} bps/Hz")

    output_dir = config.OUTPUTS_DIR / "mobility" / "rp_fixed_pilots"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / f"sydney_rp_fixed_pilots_mobility_n{len(user_ids)}"
    result = {
        "conditions": {
            "study": "static RP checkpoint with one noisy slot-0 pilot occasion and fixed beam",
            "n_users": len(user_ids), "seed": config.RANDOM_SEED,
            "speeds_m_s": config.SWEEP_UE_SPEEDS_M_S, "velocity_direction": "+x in Sydney coordinates",
            "pilot_density_percent": eta, "pilot_symbols_zero_based": pilot_symbols.tolist(),
            "pilot_times_ms": (pilot_times_s * 1e3).tolist(),
            "pilot_noise_power": noise_power, "pilot_observations": int(active.sum()),
            "occupied_pilot_cells": len(occupied_cells),
            "pilot_recovery": "ideal orthogonal-code separation of two antenna values per cell; no waveform receiver",
            "paper_shared_cell_penalty": rho_paper,
            "penalty_interpretation": "fixed per-slot overhead convention; pilots actually sent only in slot 0; not an amortized multi-slot throughput",
            "data_symbol_zero_based": config.DATA_SYMBOL, "slot_offsets": slot_offsets.tolist(),
            "fading_added": False, "ray_geometry_updated": False,
        },
        "rows": rows,
    }
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(
        stem.with_suffix(".npz"), user_ids=user_ids, raw_receiver_rows=raw_rows,
        los=los[user_ids], rp_raw_se=np.asarray(rp_raw_rows), rm_se=rm_se,
        optimal_se=np.asarray(optimal_rows), pilot_times_s=pilot_times_s,
    )
    print(f"Saved {len(rows)} paired RM/RP results to {stem}.json")


if __name__ == "__main__":
    main()
