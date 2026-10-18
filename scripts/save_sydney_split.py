# Save the fixed 1,000-user Sydney split used for method comparisons

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from utils.data_helpers import split_indices
from utils.metrics import load_dataset


def main():
    # Use the same filtered user order as the training scripts.
    locations, _, _ = load_dataset("sydney")
    n_users = len(locations)
    n_train = 1000
    seed = config.RANDOM_SEED
    train_idx, val_idx, test_idx = split_indices(
        n_users,
        test_size=config.TEST_SIZE,
        val_size=config.VAL_SIZE,
        random_state=seed,
        n_train=n_train,
    )

    all_saved = np.concatenate((train_idx, val_idx, test_idx))
    if len(train_idx) != n_train:
        raise ValueError(f"Expected {n_train} training users, got {len(train_idx)}")
    if len(np.unique(all_saved)) != len(all_saved):
        raise ValueError("Train, validation, and test indices overlap")
    if np.any(all_saved < 0) or np.any(all_saved >= n_users):
        raise ValueError("A saved index is outside the dataset")

    output_dir = config.OUTPUTS_DIR / "splits"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"sydney_seed{seed}_n{n_train}"
    index_path = output_dir / f"{stem}.npz"
    metadata_path = output_dir / f"{stem}.json"

    np.savez(index_path, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)
    metadata = {
        "dataset": "sydney",
        "index_order": "load_dataset('sydney') with default blocked-user filtering",
        "n_users": n_users,
        "seed": seed,
        "test_size": config.TEST_SIZE,
        "val_size_of_non_test": config.VAL_SIZE,
        "n_train": len(train_idx),
        "n_validation": len(val_idx),
        "n_test": len(test_idx),
        "n_unused": n_users - len(all_saved),
        "index_file": index_path.name,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"Saved indices: {index_path}")
    print(f"Saved settings: {metadata_path}")
    print(f"Train: {len(train_idx)}, validation: {len(val_idx)}, test: {len(test_idx)}, unused: {metadata['n_unused']}")


if __name__ == "__main__":
    main()
