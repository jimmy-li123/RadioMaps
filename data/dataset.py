"""
data/dataset.py

Purpose:
Generate the default 15 kHz Sydney channel grid from the raw ray paths.
The historical 833 kHz dataset and its model outputs are archived separately.
"""

import os
import sys
import json
from pathlib import Path
import scipy.io as sio
import numpy as np

# Ensure project root is in sys.path for direct script execution
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def load_mat(file_path):
    """Load the first non-metadata array from a .mat file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Missing file: {file_path}")
    mat = sio.loadmat(file_path)
    for key in mat:
        if not key.startswith('__'):
            return mat[key]
    raise ValueError(f"No valid data in {file_path}")


def process_dataset():
    # Directories from config
    raw_dir = config.RAW_DATA_DIR
    out_dir = config.PROCESSED_DATA_DIR

    os.makedirs(out_dir, exist_ok=True)

    # Physical parameters from config or params.json
    params_path = raw_dir / 'params.json'
    if params_path.exists():
        with open(params_path, 'r') as f:
            params = json.load(f)
        fc = params.get('rt_params', {}).get('raw_params', {}).get('waveform', {}).get('CarrierFrequency', config.FC)
        B = params.get('rt_params', {}).get('raw_params', {}).get('waveform', {}).get('bandwidth', config.B)
    else:
        fc = config.FC
        B = config.B

    Nc = config.NC
    Nt = config.NT
    Nr = config.NR
    c = config.C
    lambda_val = c / fc
    d = config.ANTENNA_SPACING

    spacing_hz = float(config.SUBCARRIER_SPACING_HZ)
    if spacing_hz <= 0 or Nc * spacing_hz > B:
        raise ValueError("The Sydney OFDM grid must fit within the raw ray-tracing bandwidth")
    print(f"System Configuration: fc = {fc / 1e9:.2f} GHz, raw bandwidth = {B / 1e6:.1f} MHz, subcarrier spacing = {spacing_hz / 1e3:g} kHz, Nt = {Nt}, Nr = {Nr}, Nc = {Nc}")

    # Load raw data files
    power_raw = load_mat(raw_dir / 'power_t001_tx000_r000.mat')
    phase_raw = load_mat(raw_dir / 'phase_t001_tx000_r000.mat')
    delay_raw = load_mat(raw_dir / 'delay_t001_tx000_r000.mat')
    aod_raw   = load_mat(raw_dir / 'aod_az_t001_tx000_r000.mat')
    rx_pos    = load_mat(raw_dir / 'rx_pos_t001_tx000_r000.mat')
    tx_pos    = load_mat(raw_dir / 'tx_pos_t001_tx000_r000.mat')

    try:
        inter_raw = load_mat(raw_dir / 'inter_t001_tx000_r000.mat')
    except (FileNotFoundError, ValueError):
        inter_raw = None

    # Filter out inactive receivers (where all paths are NaN)
    active_mask = np.any(~np.isnan(power_raw), axis=1)
    power_raw = power_raw[active_mask]
    phase_raw = phase_raw[active_mask]
    delay_raw = delay_raw[active_mask]
    aod_raw   = aod_raw[active_mask]
    rx_pos    = rx_pos[active_mask]
    if inter_raw is not None:
        inter_raw = inter_raw[active_mask]

    N_ue, L_max = power_raw.shape
    print(f"Active User Points: {N_ue}, Max Multipath per User: {L_max}")

    # Coordinates
    UEloc = rx_pos[:, :2]
    BSloc = tx_pos[:, :2]

    # Dominant path Angle-of-Departure (AoD)
    dominant_idx = np.nanargmax(power_raw, axis=1)
    AoD = aod_raw[np.arange(N_ue), dominant_idx]

    # Line-of-Sight (LoS) classification (0 interactions on dominant path = LoS)
    if inter_raw is not None and not np.all(np.isnan(inter_raw)):
        dominant_inter = inter_raw[np.arange(N_ue), dominant_idx]
        LoS = (dominant_inter == 0).astype(np.int64)
    else:
        LoS = np.ones(N_ue, dtype=np.int64)

    # Multi-carrier MIMO Channel Synthesis
    # Baseband subcarrier frequency offsets (phase_raw already contains carrier phase -2*pi*fc*tau)
    subcarrier_offsets = np.arange(Nc, dtype=np.float64) * spacing_hz
    antenna_indices = np.arange(Nt)

    # Valid path mask and conversion to linear power (dBm -> linear)
    valid_paths = ~np.isnan(power_raw)
    power_lin = np.zeros_like(power_raw)
    power_lin[valid_paths] = 10.0 ** (power_raw[valid_paths] / 10.0)

    phase_rad = np.zeros_like(phase_raw)
    phase_rad[valid_paths] = phase_raw[valid_paths] * (np.pi / 180.0)

    aod_rad = np.zeros_like(aod_raw)
    aod_rad[valid_paths] = aod_raw[valid_paths] * (np.pi / 180.0)

    delay_val = np.zeros_like(delay_raw)
    delay_val[valid_paths] = delay_raw[valid_paths]

    # Complex path gain alpha: sqrt(power) * exp(j * phase)
    alpha = np.where(valid_paths, np.sqrt(power_lin) * np.exp(1j * phase_rad), 0.0 + 0.0j)

    # Subcarrier delay matrix: exp(-j * 2 * pi * delta_f * tau) -> shape (N_ue, L_max, Nc)
    delay_phase = -2j * np.pi * np.einsum('f,ul->ulf', subcarrier_offsets, delay_val)
    delay_matrix = np.where(valid_paths[:, :, None], np.exp(delay_phase), 0.0 + 0.0j)

    # Base station array steering matrix: exp(-j * 2 * pi * m * d * sin(AoD) / lambda) -> shape (N_ue, L_max, Nt)
    steering_phase = 2j * np.pi * (d / lambda_val) * np.einsum('t,ul->ult', antenna_indices, np.sin(aod_rad))
    steering_matrix = np.where(valid_paths[:, :, None], np.exp(steering_phase), 0.0 + 0.0j)

    # Channel tensor per user: sum across L_max paths -> shape (N_ue, Nc, Nt)
    CSI_2d = np.einsum('ul,ulf,ult->uft', alpha, delay_matrix, steering_matrix)

    # Reshape to (N_ue, Nc, Nr, Nt) with Nr = 1
    CSI = CSI_2d[:, :, None, :]

    # Normalize CSI by max absolute value
    max_c = np.max(np.abs(CSI))
    if max_c > 0:
        CSI = CSI / max_c
    CSI = CSI.astype(np.complex64)

    # Save the channel and its grid definition together.
    np.save(out_dir / 'CSI.npy', CSI)
    np.save(out_dir / 'UEloc.npy', UEloc)
    np.save(out_dir / 'BSloc.npy', BSloc)
    np.save(out_dir / 'AoD.npy', AoD)
    np.save(out_dir / 'LoS.npy', LoS)
    grid_metadata = {
        'dataset': 'sydney',
        'carrier_frequency_hz': float(fc),
        'raw_bandwidth_hz': float(B),
        'subcarrier_spacing_hz': spacing_hz,
        'subcarrier_offsets_hz': subcarrier_offsets.tolist(),
        'n_subcarriers': int(Nc),
        'n_active_users': int(N_ue),
        'n_bs_antennas': int(Nt),
        'channel_normalization_max_abs': float(max_c),
        'source': 'data/raw ray paths; data/dataset.py',
    }
    (out_dir / 'grid.json').write_text(json.dumps(grid_metadata, indent=2) + '\n')

    print(f"\nProcessing Complete. Saved to: {out_dir}")
    print(f"  CSI.npy   : Shape {CSI.shape}, Dtype {CSI.dtype}")
    print(f"  UEloc.npy : Shape {UEloc.shape}")
    print(f"  BSloc.npy : Shape {BSloc.shape}, Value {BSloc}")
    print(f"  AoD.npy   : Shape {AoD.shape}")
    print(f"  LoS.npy   : Line-of-sight users = {np.sum(LoS)} / {N_ue} ({np.mean(LoS)*100:.1f}%)")


if __name__ == "__main__":
    process_dataset()
