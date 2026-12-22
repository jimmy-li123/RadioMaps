"""Split the saved naive-prediction results by LoS/NLoS and add a hybrid baseline.

Reads outputs/mobility/naive_prediction/*.npz (no reruns). LoS/NLoS is the
label of the snapped ground-truth point, i.e. where the user actually is at
time T. The hybrid uses GBM where the map says the *predicted* position is LoS
and RM elsewhere; the map label is the dataset LoS flag of the nearest point to
the predicted position, so it uses map knowledge but no channel measurement.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from utils.metrics import load_dataset


METHODS = ("RM_stale", "RM_pred", "GBM_pred", "hybrid_pred", "RP_net", "integration_pred_net", "SVM_pred_net")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-users", type=int, default=1024)
    parser.add_argument("--loc-std", type=float, nargs="+", default=[0.0, 1.0])
    args = parser.parse_args()

    locations, _, los = load_dataset("sydney")
    tree = cKDTree(locations)
    input_dir = config.OUTPUTS_DIR / "mobility" / "naive_prediction"
    rows = []
    for loc_std in args.loc_std:
        stem = input_dir / f"sydney_naive_prediction_n{args.n_users}_loc{loc_std:g}m"
        conditions = json.loads(stem.with_suffix(".json").read_text())["conditions"]
        saved = np.load(stem.with_suffix(".npz"))
        direction = np.stack((np.cos(saved["heading_rad"]), np.sin(saved["heading_rad"])), axis=1)
        trials = [(s, t) for s in conditions["speeds_m_s"] for t in conditions["data_times_ms"]]
        if len(trials) != saved["optimal"].shape[0]:
            raise AssertionError(f"{stem.name}: row count differs from its conditions")

        for row_index, (speed, time_ms) in enumerate(trials):
            valid = saved["valid"][row_index]
            truth_los = los[saved["snap_index"][row_index]] == 1
            # Map lookup at the predicted position, as an online system could do.
            predicted = saved["report_m"] + speed * time_ms * 1e-3 * direction
            _, map_index = tree.query(predicted)
            map_los = los[map_index] == 1
            rates = {name: saved[name][row_index] for name in METHODS if name != "hybrid_pred"}
            rates["hybrid_pred"] = np.where(map_los, saved["GBM_pred"][row_index], saved["RM_pred"][row_index])
            optimum = saved["optimal"][row_index]

            for group, mask in (("all", valid), ("LoS", valid & truth_los), ("NLoS", valid & ~truth_los)):
                row = {"loc_std_m": loc_std, "speed_m_s": speed, "data_time_ms": time_ms,
                       "displacement_m": speed * time_ms * 1e-3, "group": group, "n": int(mask.sum()),
                       "map_los_accuracy": float(np.mean(map_los[valid] == truth_los[valid]))}
                for name in METHODS:
                    row[f"{name}_percent_optimal"] = (
                        float(100 * rates[name][mask].mean() / optimum[mask].mean()) if mask.any() else None)
                rows.append(row)

    output_dir = config.OUTPUTS_DIR / "mobility" / "naive_prediction"
    out_path = output_dir / f"sydney_naive_prediction_n{args.n_users}_los_nlos.csv"
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Short console view: 30 m/s, 0 m GPS error.
    for row in rows:
        if row["speed_m_s"] == 30 and row["loc_std_m"] == args.loc_std[0]:
            values = "  ".join(f"{name} {row[name + '_percent_optimal']:.1f}" for name in METHODS
                               if row[name + "_percent_optimal"] is not None)
            print(f"{row['displacement_m']:5.1f} m  {row['group']:4s} (n={row['n']:4d}): {values}")
    print(f"Saved {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
