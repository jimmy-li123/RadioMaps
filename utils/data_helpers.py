# Helper functions for training scripts

from pathlib import Path
import json
import numpy as np
import torch
from sklearn.model_selection import train_test_split

import config


def subcarrier_frequency_offsets(dataset_name=None):
    """Read a dataset's baseband frequency offsets from its grid metadata."""
    grid_path = config.get_dataset_dir(dataset_name) / "grid.json"
    if not grid_path.exists():
        # Older datasets did not save a grid; retain their original convention.
        return np.arange(config.NC) * (config.B / config.NC)
    offsets = np.asarray(json.loads(grid_path.read_text())["subcarrier_offsets_hz"], dtype=float)
    if offsets.shape != (config.NC,) or not np.all(np.isfinite(offsets)):
        raise ValueError(f"Invalid subcarrier offsets in {grid_path}")
    return offsets

# =====================================================================
# Data and Feature Processing
# =====================================================================

def split_indices(n_samples: int,
                  test_size: float = config.TEST_SIZE,
                  val_size: float = config.VAL_SIZE,
                  random_state: int = config.RANDOM_SEED,
                  n_train: int = config.DEFAULT_N_TRAIN):
    """
    Deterministically splits n_samples into train, validation, and test indices.
    Stage 1: Split into (1 - test_size) train_val and test_size test.
    Stage 2: Split train_val into (1 - val_size) train and val_size val.
    Stage 3 (optional): Subsample train_idx to n_train samples if specified.

    Returns:
        train_idx, val_idx, test_idx: 1D numpy integer index arrays.
    """
    all_indices = np.arange(n_samples)

    train_val_idx, test_idx = train_test_split(
        all_indices,
        test_size=test_size,
        random_state=random_state
    )

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_size,
        random_state=random_state
    )

    if n_train is not None:
        if isinstance(n_train, float) and 0.0 < n_train <= 1.0:
            num_train = int(len(train_idx) * n_train)
        else:
            num_train = int(n_train)

        if 0 < num_train < len(train_idx):
            rng = np.random.RandomState(random_state)
            train_idx = rng.choice(train_idx, size=num_train, replace=False)
            train_idx = np.sort(train_idx)

    return train_idx, val_idx, test_idx


def loc_bounds_path(dataset_name=None) -> Path:
    """Path of a dataset's frozen coordinate bounds (see scripts/save_loc_bounds.py)."""
    name = str(dataset_name or config.DEFAULT_DATASET).strip().lower()
    return config.OUTPUTS_DIR / "splits" / f"{name}_loc_bounds.json"


def load_loc_bounds(dataset_name=None) -> np.ndarray:
    """Load frozen [[x_min, y_min], [x_max, y_max]] bounds for normalise_loc()."""
    path = loc_bounds_path(dataset_name)
    if not path.exists():
        raise FileNotFoundError(f"No saved coordinate bounds at {path}; run scripts/save_loc_bounds.py")
    saved = json.loads(path.read_text())
    return np.array([saved["min_xy"], saved["max_xy"]], dtype=float)


def prepare_loc_features(UEloc: np.ndarray,
                         loc_std: float = config.DEFAULT_LOC_STD,
                         bounds: np.ndarray = None,
                         seed: int = config.RANDOM_SEED) -> np.ndarray:
    """
    Applies GPS positioning error and normalizes coordinates to [0, 1].
    Input:
        UEloc: (N, 2) raw user coordinates.
        loc_std: GPS noise standard deviation in meters.
        bounds: frozen normalisation bounds; None uses the noisy positions' min/max.
        seed: GPS noise draw.
    Returns:
        loc_norm: (N, 2) normalised noisy coordinates for RadioMapNet.
    """
    from utils.metrics import add_error, normalise_loc
    UEloc_error = add_error(UEloc, loc_std, seed=seed)
    return normalise_loc(UEloc_error, bounds).astype(np.float32)


def mask_pilots(CSI_pilot: np.ndarray, eta: int = config.DEFAULT_ETA) -> np.ndarray:
    """
    Applies spatial pilot masking across BS antennas according to reduction ratio eta.
    eta in {100, 75, 50, 25}.
    """
    masked = CSI_pilot.copy()
    if eta == 100:
        return masked
    elif eta == 75:
        masked[:, 3::4] = 0
    elif eta == 50:
        masked[:, 1::2] = 0
    elif eta == 25:
        masked[:, 1::2] = 0
        masked[:, 2::4] = 0
        masked[:, 3::4] = 0
    else:
        raise ValueError(f"Invalid pilot ratio eta={eta}. Must be in [100, 75, 50, 25].")
    return masked

def pilot_cell_indices(eta: int = config.DEFAULT_ETA):
    """Map two active antennas to each pilot resource cell.

    This is the paper's *ideal recovered-channel* abstraction: orthogonal-code
    transmission and recovery are not simulated. At eta=50%, every active
    antenna keeps its old subcarrier, so saved static model inputs are valid.
    """
    if config.NT != 32 or config.NC < 12 or config.NS < 12:
        raise ValueError("The Sydney pilot pattern requires 32 antennas, 12 subcarriers, and 12 symbols")
    if eta not in config.PILOT_SYMBOLS_BY_DENSITY:
        raise ValueError(f"Unsupported pilot density: {eta}")
    antenna = np.arange(config.NT)
    pilot_subcarriers = np.array([2, 3, 4, 5, 8, 9, 10, 11])
    subcarrier = pilot_subcarriers[antenna // 4].copy()
    symbol = np.zeros(config.NT, dtype=int)
    active = mask_pilots(
        np.ones((1, config.NT), dtype=np.complex64), eta
    )[0] != 0

    # First form pairs within each legacy subcarrier group. If a group has an
    # odd active count (eta=25/75), pair its leftover with the next leftover.
    # For eta=50/100 all pairs stay within one old subcarrier, so their static
    # feature values and the corresponding saved checkpoints remain unchanged.
    rounds = []
    leftovers = []
    for group in range(len(pilot_subcarriers)):
        members = antenna[active & (antenna // 4 == group)]
        for pair_number in range(len(members) // 2):
            while len(rounds) <= pair_number:
                rounds.append([])
            rounds[pair_number].append(tuple(members[2 * pair_number:2 * pair_number + 2]))
        if len(members) % 2:
            leftovers.append(int(members[-1]))
    pairs = [pair for one_round in rounds for pair in one_round]
    if len(leftovers) % 2:
        raise AssertionError("Active antennas cannot be paired")
    pairs.extend(zip(leftovers[::2], leftovers[1::2]))
    pilot_symbols = config.PILOT_SYMBOLS_BY_DENSITY[eta]
    if len(pairs) != 4 * len(pilot_symbols):
        raise AssertionError("Expected four shared resource cells per pilot symbol")
    for cell_index, pair in enumerate(pairs):
        cell_subcarrier = subcarrier[pair[0]]
        cell_symbol = pilot_symbols[cell_index // 4]
        subcarrier[list(pair)] = cell_subcarrier
        symbol[list(pair)] = cell_symbol

    cells = np.stack((subcarrier[active], symbol[active]), axis=1)
    _, counts = np.unique(cells, axis=0, return_counts=True)
    if len(counts) != len(pairs) or not np.all(counts == config.PILOT_ANTENNAS_PER_CELL):
        raise AssertionError("Every occupied pilot cell must contain exactly two active antennas")

    return antenna, subcarrier, symbol, active


def prepare_pilot_features(CSI_fading: np.ndarray,
                           snr: float = config.DEFAULT_SNR,
                           eta: int = config.DEFAULT_ETA,
                           Nc: int = config.NC,
                           Ns: int = config.NS,
                           Nt: int = config.NT,
                           return_raw_pilots: bool = False):
    """
    Samples the static channel at the selected pilot cells, applies pilot masking,
    normalizes by Frobenius norm, and formats real/imaginary channels for ReducedPilotNet.
    The channel is constant across symbols at this stage of the experiment.

    Input:
        CSI_fading: (N, Nc, 1, Nt) fading channel matrix.
        snr: Signal-to-noise ratio in dB.
        eta: Pilot reduction percentage (e.g. 50).
        Nc, Ns, Nt: Subcarriers, symbols per slot, transmit antennas.
        return_raw_pilots: If True, also returns the (N, Nt) masked pilot array.

    Returns:
        pilot_comp: (N, Nc, Nt, 2) float32 tensor for ReducedPilotNet input.
        (Optional) CSI_pilot: (N, Nt) complex masked pilot measurements if return_raw_pilots=True.
    """
    # Ideal orthogonal-code recovery returns one channel estimate per active
    # antenna even though every two active antennas share a resource cell.
    ant_idx, sub_idx, sym_idx, _ = pilot_cell_indices(eta)
    if Nt != config.NT or np.max(sub_idx) >= Nc or np.max(sym_idx) >= Ns:
        raise ValueError("Pilot coordinates exceed the configured OFDM grid")

    CSI_pilot = CSI_fading[:, sub_idx, 0, ant_idx]
    signal_power = np.mean(np.abs(CSI_fading) ** 2)
    noise_std = np.sqrt(signal_power / (10 ** (snr / 10)) / 2)
    rng = np.random.default_rng(config.RANDOM_SEED)
    CSI_pilot = CSI_pilot + noise_std * (
        rng.standard_normal(CSI_pilot.shape) + 1j * rng.standard_normal(CSI_pilot.shape)
    )
    CSI_pilot = mask_pilots(CSI_pilot, eta)

    # Frobenius normalisation per user
    norm = np.linalg.norm(CSI_pilot, axis=-1, keepdims=True)
    norm = np.where(norm == 0, 1e-12, norm)
    reduced_pilot = (CSI_pilot / norm)[:, None, :].repeat(Nc, axis=1)

    pilot_comp = np.concatenate([
        np.real(reduced_pilot[:, :, :, None]),
        np.imag(reduced_pilot[:, :, :, None]),
    ], axis=-1).astype(np.float32)

    if return_raw_pilots:
        return pilot_comp, CSI_pilot
    return pilot_comp


def prepare_integration_features(model_rm: torch.nn.Module,
                                 model_rp: torch.nn.Module,
                                 x_loc: np.ndarray,
                                 x_pilot: np.ndarray,
                                 device: str = config.DEVICE) -> np.ndarray:
    """
    Runs inference on pretrained Radio Map and Reduced Pilots models, normalizes
    their beamforming vectors, and concatenates real and imaginary channels
    to form the 4-channel input for IntegrationNet.

    Input:
        model_rm: Pretrained RadioMapNet.
        model_rp: Pretrained ReducedPilotNet.
        x_loc:    (N, 2) normalized GPS coordinates.
        x_pilot:  (N, Nc, Nt, 2) pilot measurement features.
        device:   Inference device ('cuda', 'mps', or 'cpu').

    Returns:
        x_int: (N, Nc, Nt, 4) float32 feature array for IntegrationNet.
    """
    from utils.metrics import normalise_V
    model_rm.eval()
    model_rp.eval()

    with torch.no_grad():
        t_loc = torch.as_tensor(x_loc, dtype=torch.float32).to(device)
        t_pilot = torch.as_tensor(x_pilot, dtype=torch.float32).to(device)

        v_rm = normalise_V(model_rm(t_loc).cpu().numpy())
        v_rp = normalise_V(model_rp(t_pilot).cpu().numpy())

    # v_rp and v_rm have shape (N, Nc, Nt, 1). Concatenate along last dimension:
    x_int = np.concatenate([
        np.real(v_rp),
        np.imag(v_rp),
        np.real(v_rm),
        np.imag(v_rm),
    ], axis=-1).astype(np.float32)

    return x_int

def generate_svm_labels(rm_se, int_net_se):
    """
    Computes ground-truth binary labels for SVM:
        y = 1 if int_net_se > rm_se (worth sending pilots)
        y = 0 otherwise (RM wins; save pilot overhead)
    """
    labels = (int_net_se > rm_se).astype(int)
    best_se = np.maximum(rm_se, int_net_se)
    return labels, best_se


# =====================================================================
# Model Checkpoint & Weight Management Helpers
# =====================================================================

def get_model_paths(model_name: str, dataset: str = "sydney", eta: int = None, n_train: int = config.DEFAULT_N_TRAIN):
    """
    Resolves checkpoint .pth and history .json paths.
    Supports legacy filenames (e.g. RM.pth for RM_sydney.pth, RP_50.pth for RP_sydney_50.pth).
    When n_train is provided (> 0), appends '_n{n_train}' to differentiate models trained on fewer samples.
    """
    config.SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    history_dir = config.OUTPUTS_DIR / "static" / "training"
    history_dir.mkdir(parents=True, exist_ok=True)

    tag = f"{model_name}_{dataset}"
    if eta is not None:
        tag += f"_{int(eta)}"
    if n_train is not None and n_train > 0:
        tag += f"_n{int(n_train)}"
    # At 25%/75%, pairing previously unpaired antennas changes some pilot
    # subcarriers. Never silently load checkpoints trained on the old features.
    if eta in (25, 75):
        tag += "_sharedcells"

    save_path = config.SAVED_MODELS_DIR / f"{tag}.pth"
    if (n_train is None or n_train <= 0) and not save_path.exists() and dataset == "sydney" and eta not in (25, 75):
        legacy_tag = f"{model_name}" if eta is None else f"{model_name}_{int(eta)}"
        legacy_path = config.SAVED_MODELS_DIR / f"{legacy_tag}.pth"
        if legacy_path.exists():
            save_path = legacy_path

    history_path = history_dir / f"{tag}_history.json"
    if (n_train is None or n_train <= 0) and not history_path.exists() and dataset == "sydney" and eta not in (25, 75):
        legacy_tag = f"{model_name}" if eta is None else f"{model_name}_{int(eta)}"
        legacy_hist = history_dir / f"{legacy_tag}_history.json"
        if legacy_hist.exists():
            history_path = legacy_hist

    return save_path, history_path


def load_weights_if_available(model: torch.nn.Module,
                              save_path: Path,
                              history_path: Path = None,
                              force_train: bool = False,
                              device: str = config.DEVICE) -> bool:
    """
    Checks if pre-trained weights exist. If available and not force_train:
      - Loads weights into model with map_location=device.
      - Reads and prints best validation SE from history if available.
      - Returns True (weights loaded, skip training).
    Otherwise:
      - Returns False (proceed with training).
    """
    model.to(device)
    if save_path.exists() and not force_train:
        rel_save = save_path.relative_to(config.BASE_DIR) if save_path.is_relative_to(config.BASE_DIR) else save_path
        print(f"Found pre-trained weights at: {rel_save} (use --force-train to retrain)...")
        model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
        if history_path and history_path.exists() and history_path.stat().st_size > 0:
            try:
                with open(history_path, "r") as f:
                    hist = json.load(f)
                    if "val_loss" in hist and len(hist["val_loss"]) > 0:
                        best_val = min(hist["val_loss"])
                        print(f"Loaded model best validation SE: {-best_val:.3f} bps/Hz")
            except Exception:
                pass
        return True
    return False


def load_pretrained_model(model_class,
                          model_name: str,
                          dataset: str = "sydney",
                          eta: int = None,
                          n_train: int = config.DEFAULT_N_TRAIN,
                          device: str = config.DEVICE,
                          Nc: int = config.NC,
                          Nt: int = config.NT) -> torch.nn.Module:
    """
    Loads and returns an evaluation-ready pretrained model instance.
    If n_train is specified but that specific checkpoint is not found,
    falls back to the full dataset checkpoint if available.
    """
    save_path, _ = get_model_paths(model_name, dataset, eta=eta, n_train=n_train)
    if not save_path.exists() and n_train is not None and n_train > 0:
        fallback_path, _ = get_model_paths(model_name, dataset, eta=eta, n_train=None)
        if fallback_path.exists():
            save_path = fallback_path

    if not save_path.exists():
        raise FileNotFoundError(
            f"Pretrained weights for {model_name} ({dataset}) not found at {save_path}. "
            f"Please run scripts/train_{model_name.lower()}.py first!"
        )
    model = model_class(Nc, Nt).to(device)
    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    model.eval()
    return model
