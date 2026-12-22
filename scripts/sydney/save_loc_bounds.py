# Freeze the coordinate bounds that the saved checkpoints were trained with

# Legacy training normalised each run's noisy positions (all users, 1 m GPS
# error, seed 1) by their own min/max. Saving those bounds once keeps existing
# checkpoints exact while letting GPS error and seeds change without moving
# the RM input scale.

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from utils.data_helpers import loc_bounds_path, prepare_loc_features
from utils.metrics import add_error, eliminate_block, load_dataset, normalise_loc


def main():
    parser = argparse.ArgumentParser(description="Save frozen coordinate bounds for normalise_loc()")
    parser.add_argument("--dataset", default=config.DEFAULT_DATASET)
    args = parser.parse_args()

    # Same filtered user order and legacy noise draw as the training scripts.
    locations, csi, _ = load_dataset(args.dataset)
    locations, _ = eliminate_block(locations, csi)
    loc_std = config.DEFAULT_LOC_STD
    seed = config.RANDOM_SEED
    noisy = add_error(locations, loc_std, seed=seed)
    bounds = np.stack((np.min(noisy, axis=0), np.max(noisy, axis=0)))

    # The frozen transform must reproduce the legacy features exactly.
    legacy = prepare_loc_features(locations, loc_std)
    if not np.array_equal(legacy, normalise_loc(noisy, bounds).astype(np.float32)):
        raise AssertionError("Frozen bounds do not reproduce the legacy RM inputs")

    path = loc_bounds_path(args.dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "dataset": args.dataset,
        "min_xy": bounds[0].tolist(),
        "max_xy": bounds[1].tolist(),
        "units": "dataset coordinates (metres)",
        "fitted_on": "all users after blocked-user filtering, with legacy GPS error",
        "loc_std_m": loc_std,
        "gps_seed": seed,
        "n_users": len(locations),
        "note": "Matches the existing checkpoints. A new dataset should fit bounds on clean training positions instead.",
    }
    path.write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"Saved bounds: {path}")
    print(f"x: {bounds[0, 0]:.3f} to {bounds[1, 0]:.3f}, y: {bounds[0, 1]:.3f} to {bounds[1, 1]:.3f}")
    # Clean positions can fall slightly outside [0, 1] because the bounds include noise.
    clean = normalise_loc(locations, bounds)
    print(f"Clean positions span {clean.min(axis=0)} to {clean.max(axis=0)}")


if __name__ == "__main__":
    main()
