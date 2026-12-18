"""Check Sydney t=0 CSI, path Doppler, and two users' fixed-ray beam aging."""

import json
import os
import sys
import tempfile
from pathlib import Path

# DeepMIMO imports Matplotlib; its cache must be writable in this workspace.
os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "sydney-mpl-cache")
os.environ["MPLBACKEND"] = "Agg"
os.environ["XDG_CACHE_HOME"] = str(Path(tempfile.gettempdir()) / "sydney-font-cache")

import deepmimo as dm
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config
from data.dataset import load_mat
from models.radio_map import RadioMapNet
from utils.data_helpers import get_model_paths, load_loc_bounds
from utils.metrics import add_error, load_dataset, normalise_loc, normalise_V


def beam_gain_ratio(channel, beam):
    """Mean per-subcarrier gain relative to the perfect-CSI matched beam."""
    received = np.abs(np.matmul(channel, beam).squeeze((-1, -2))) ** 2
    optimum = np.sum(np.abs(channel.squeeze(axis=1)) ** 2, axis=-1)
    return float(np.mean(received / np.maximum(optimum, 1e-30)))


def main():
    raw_dir = config.RAW_DATA_DIR.resolve()
    power = load_mat(raw_dir / "power_t001_tx000_r000.mat")
    # The raw grid includes empty receiver rows. CSI.npy contains only active rows.
    active_rows = np.flatnonzero(np.any(np.isfinite(power), axis=1))
    locations, reference_csi, los = load_dataset("sydney")
    if len(active_rows) != len(locations):
        raise ValueError("Raw and processed user counts differ; check the index mapping")

    with np.load(config.OUTPUTS_DIR / "splits/sydney_seed1_n1000.npz") as split:
        test_ids = split["test_idx"]
    # Pick the first test user of each type with at least two paths to inspect.
    # These IDs index processed CSI; active_rows converts them to raw file rows.
    users = np.array([
        next(int(i) for i in test_ids if los[i] == label and np.isfinite(power[active_rows[i]]).sum() >= 2)
        for label in (1, 0)
    ])
    raw_rows = active_rows[users]

    # Load just these two raw receivers, without downloading the scenario again.
    dm.config.set("scenarios_folder", str(raw_dir.parent))
    dataset = dm.load(raw_dir.name, tx_sets={1: [0]}, rx_sets={0: raw_rows.tolist()}, max_paths=power.shape[1])
    if not np.allclose(dataset.rx_pos[:, :2], locations[users]):
        raise ValueError("DeepMIMO loaded different users from the saved test split")

    # Use the same 12 subcarriers at 15 kHz spacing as the saved Sydney CSI.
    grid_info = json.loads((config.PROCESSED_DATA_DIR / "grid.json").read_text())
    n_subcarriers = int(grid_info["n_subcarriers"])
    spacing_hz = float(grid_info["subcarrier_spacing_hz"])
    params = dm.ChannelParameters(doppler=True)  # Ready for later motion tests.
    params.bs_antenna.shape = [config.NT, 1]
    params.bs_antenna.spacing = 0.5
    params.ue_antenna.shape = [1, 1]
    params.num_paths = power.shape[1]
    params.ofdm.subcarriers = n_subcarriers
    params.ofdm.bandwidth = n_subcarriers * spacing_hz
    params.ofdm.selected_subcarriers = np.arange(n_subcarriers)

    # At zero velocity and t=0, no Doppler phase should accumulate.
    dataset.rx_vel = np.zeros((2, 3))  # User velocities in m/s.
    dataset.tx_vel = np.zeros(3)       # The base station stays fixed.
    channel = dataset.compute_channels(params, times=0.0)
    # DeepMIMO returns (user, RX, TX, subcarrier); the repo uses (user, subcarrier, RX, TX).
    channel = channel.transpose(0, 3, 1, 2)
    if channel.shape != (2, n_subcarriers, 1, config.NT) or not np.isfinite(channel).all():
        raise ValueError(f"Invalid generated channel: {channel.shape}")

    # dataset.py used only AoD azimuth for the BS array. A 90-degree polar
    # angle makes DeepMIMO reproduce that legacy 2D array response.
    dataset["aod_el"] = np.where(np.isfinite(dataset.aod_el), 90.0, np.nan)
    dataset.clear_cache_rotated_angles()
    legacy_channel = dataset.compute_channels(params, times=0.0).transpose(0, 3, 1, 2)
    # DeepMIMO divides channel amplitude by sqrt(Nc); dataset.py divides by max_c.
    legacy_channel *= np.sqrt(n_subcarriers) / grid_info["channel_normalization_max_abs"]
    reference = reference_csi[users]
    relative_error = np.linalg.norm((legacy_channel - reference).reshape(2, -1), axis=1) / np.linalg.norm(reference.reshape(2, -1), axis=1)
    if np.any(relative_error > 1e-4):
        raise ValueError(f"Legacy t=0 channel does not match saved CSI: {relative_error}")

    # Doppler comes from each path's arrival direction, not a single shift of
    # the complete channel. Keep the BS and every scene object stationary.
    speed_m_s = 30.0
    if np.any(dataset.tx_vel) or any(np.any(obj.vel) for obj in dataset.scene.objects):
        raise AssertionError("This check assumes stationary BS and scene objects")
    dataset.rx_vel = np.tile([speed_m_s, 0.0, 0.0], (len(users), 1))
    positive_hz = np.asarray(dataset.doppler).copy()
    dataset.rx_vel = np.tile([-speed_m_s, 0.0, 0.0], (len(users), 1))
    negative_hz = np.asarray(dataset.doppler).copy()
    dataset.rx_vel = np.zeros((len(users), 3))
    stationary_hz = np.asarray(dataset.doppler).copy()

    # num_paths excludes padded entries, whose Doppler is conventionally zero.
    valid = np.arange(positive_hz.shape[1])[None, :] < dataset.num_paths[:, None]
    bound_hz = dataset.rt_params.frequency * speed_m_s / config.C
    if not np.any(np.abs(positive_hz[valid]) > 1e-6):
        raise AssertionError("Moving receivers produced no nonzero path Doppler")
    if not np.allclose(negative_hz[valid], -positive_hz[valid], atol=1e-8, rtol=1e-8):
        raise AssertionError("Path Doppler did not reverse with receiver velocity")
    if np.max(np.abs(positive_hz[valid])) > bound_hz * (1 + 1e-8):
        raise AssertionError("Receiver-only Doppler exceeds fc * speed / c")
    if not np.allclose(stationary_hz[valid], 0, atol=1e-10):
        raise AssertionError("Stationary receivers produced nonzero path Doppler")

    # Frozen bounds reproduce the saved RM checkpoint's input convention. The
    # fixed beam is chosen once from the old noisy position and never updated.
    noisy_locations = add_error(locations, config.DEFAULT_LOC_STD)
    rm_inputs = normalise_loc(noisy_locations, load_loc_bounds("sydney")).astype(np.float32)[users]
    checkpoint, _ = get_model_paths("RM", "sydney", n_train=config.DEFAULT_N_TRAIN)
    model = RadioMapNet(config.NC, config.NT).to(config.DEVICE)
    model.load_state_dict(torch.load(checkpoint, map_location=config.DEVICE, weights_only=True))
    model.eval()
    with torch.no_grad():
        beam = model(torch.as_tensor(rm_inputs, device=config.DEVICE)).cpu().numpy()
    beam = normalise_V(beam)

    times_s = np.array([0.0, 0.0005, 0.001, 0.002, 0.005])
    dataset.rx_vel = np.tile([speed_m_s, 0.0, 0.0], (len(users), 1))
    moving = np.asarray(dataset.compute_channels(params, times=times_s)).transpose(0, 3, 1, 2, 4)
    moving *= np.sqrt(n_subcarriers) / grid_info["channel_normalization_max_abs"]
    if not np.allclose(moving[..., 0], reference, atol=1e-5, rtol=1e-4):
        raise AssertionError("Moving-channel t=0 differs from saved CSI")
    correlation = np.empty((len(users), len(times_s)))
    gain_ratio = np.empty_like(correlation)
    for user_index in range(len(users)):
        h0 = moving[user_index, ..., 0].ravel()
        for time_index in range(len(times_s)):
            channel_at_time = moving[user_index, ..., time_index]
            ht = channel_at_time.ravel()
            correlation[user_index, time_index] = np.clip(
                abs(np.vdot(h0, ht)) / (np.linalg.norm(h0) * np.linalg.norm(ht)), 0.0, 1.0
            )
            gain_ratio[user_index, time_index] = beam_gain_ratio(channel_at_time, beam[user_index])

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for user_index, label in enumerate(("LoS", "NLoS")):
        axes[0].plot(times_s * 1e3, correlation[user_index], marker="o", label=label)
        axes[1].plot(times_s * 1e3, gain_ratio[user_index], marker="o", label=label)
    axes[0].set(title="CSI correlation with t=0", xlabel="Elapsed time (ms)", ylabel="Magnitude correlation", ylim=(0, 1.05))
    axes[1].set(title="Fixed RM beam gain / perfect-CSI gain", xlabel="Elapsed time (ms)", ylabel="Mean ratio", ylim=(0, 1.05))
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("Sydney fixed-ray Doppler: 30 m/s along +x; two held-out users")
    fig.tight_layout()

    # Keep both the full 3D channel and the version aligned to saved CSI.
    out = config.OUTPUTS_DIR / "checks/sydney_two_users_t0_v0.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    plot_path = out.parent / "sydney_two_users_doppler_sanity.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    np.savez_compressed(out, processed_user_ids=users, raw_receiver_rows=raw_rows,
                        los=los[users], time_s=0.0, velocity_m_s=np.zeros((2, 3)),
                        channel_unscaled=channel, legacy_channel_scaled=legacy_channel,
                        legacy_relative_error=relative_error)
    dynamic_out = out.parent / "sydney_two_users_doppler_sanity.npz"
    np.savez_compressed(dynamic_out, processed_user_ids=users, raw_receiver_rows=raw_rows,
                        los=los[users], speed_m_s=speed_m_s, doppler_positive_hz=positive_hz,
                        doppler_negative_hz=negative_hz, doppler_stationary_hz=stationary_hz,
                        valid_path_mask=valid, doppler_bound_hz=bound_hz,
                        moving_times_s=times_s, moving_csi_correlation=correlation,
                        moving_rm_gain_ratio=gain_ratio)
    print(f"LoS user {users[0]} -> raw row {raw_rows[0]}; NLoS user {users[1]} -> raw row {raw_rows[1]}")
    print(f"Legacy t=0 relative errors: LoS {relative_error[0]:.2e}, NLoS {relative_error[1]:.2e}")
    print(f"Saved zero-velocity channels {channel.shape} to {out}")
    print(f"Saved moving-user sanity arrays to {dynamic_out}")
    print(f"Max |path Doppler| at {speed_m_s:g} m/s: {np.max(np.abs(positive_hz[valid])):.2f} Hz (bound {bound_hz:.2f} Hz)")
    for user_index, label in enumerate(("LoS", "NLoS")):
        print(f"{label}: correlation at 5 ms {correlation[user_index, -1]:.3f}, fixed-RM gain ratio {gain_ratio[user_index, 0]:.3f} -> {gain_ratio[user_index, -1]:.3f}")
    print(f"Saved per-user plot to {plot_path}")


if __name__ == "__main__":
    main()
