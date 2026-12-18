"""Lock Option A: freeze SF same-road dataset, calibration, checkpoints, and stratification counts.

Records SHA-256 hashes and exact subgroup counts (LoS/NLoS, turns, LoS transitions,
near-BS < 100 m vs far-BS >= 100 m) for the existing static SF dataset and both
saved moving-user cohorts, with zero new Sionna ray tracing.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

STATIC = ROOT / "outputs/static/sf_r200_seed1_n1000"
ABLATION = ROOT / "outputs/static/sf_rm_ablation_seed1"
IDEAL = ROOT / "outputs/mobility/sf_ideal_r200_seed1"
SPEED = ROOT / "outputs/mobility/sf_speed_sweep_seed1"
ROUTES = ROOT / "outputs/sionna/routes/sf_road_trajectories_r200_n300_seed0.npz"
OUT = ROOT / "outputs/mobility/sf_option_a_lock"

BS_XY = np.array([322.0, -257.0])
NEAR_BS_M = 100.0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def subgroup_counts(los_start, los_end, turn, start_xy):
    dist_bs = np.linalg.norm(start_xy - BS_XY, axis=-1)
    near = dist_bs < NEAR_BS_M
    return dict(
        all=int(len(los_end)),
        LoS=int(los_end.sum()),
        NLoS=int((~los_end).sum()),
        turn=int(turn.sum()),
        los_change=int((los_start != los_end).sum()),
        near_bs_lt100m=int(near.sum()),
        far_bs_ge100m=int((~near).sum()),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    calibration = json.loads((STATIC / "calibration.json").read_text())
    static_manifest = json.loads((STATIC / "manifest.json").read_text())
    ideal_manifest = json.loads((IDEAL / "manifest.json").read_text())
    speed_manifest = json.loads((SPEED / "manifest.json").read_text())

    # Road-speed cohort stratification
    with np.load(IDEAL / "positions.npz") as p, np.load(IDEAL / "channels.npz") as c:
        m = p["mapping"]
        start_xy = p["xyz"][m[:, 0], :2]
        los_start = c["los"][m[:, 0]]
        road_strat = {}
        for j, age in enumerate(p["ages_s"]):
            los_end = c["los"][m[:, j + 1]]
            road_strat[f"{int(round(age * 1000))}ms"] = subgroup_counts(
                los_start, los_end, p["turn"][:, j], start_xy
            )

    # Speed-sweep cohort stratification
    with np.load(SPEED / "positions.npz") as p, np.load(SPEED / "channels.npz") as c:
        m = p["mapping"]
        valid = p["valid"]
        speed_strat = {}
        for j, dist in enumerate(p["distances_m"]):
            keep = valid[:, j]
            start_xy = p["xyz"][m[keep, 0], :2]
            los_start = c["los"][m[keep, 0]]
            los_end = c["los"][m[keep, j + 1]]
            speed_strat[f"{dist:g}m"] = subgroup_counts(
                los_start, los_end, p["turn"][keep, j], start_xy
            )

    files_to_hash = {
        "static/positions.npz": STATIC / "positions.npz",
        "static/CSI_raw.npy": STATIC / "CSI_raw.npy",
        "static/LoS.npy": STATIC / "LoS.npy",
        "static/calibration.json": STATIC / "calibration.json",
        "static/manifest.json": STATIC / "manifest.json",
        "routes/sf_road_trajectories_r200_n300_seed0.npz": ROUTES,
        "ideal/positions.npz": IDEAL / "positions.npz",
        "ideal/channels.npz": IDEAL / "channels.npz",
        "ideal/manifest.json": IDEAL / "manifest.json",
        "speed/positions.npz": SPEED / "positions.npz",
        "speed/channels.npz": SPEED / "channels.npz",
        "speed/manifest.json": SPEED / "manifest.json",
        "checkpoints/baseline.pth": STATIC / "RM_best.pth",
        "checkpoints/wider_mlp.pth": ABLATION / "wider_mlp.pth",
        "checkpoints/fourier_clean.pth": ABLATION / "fourier_clean.pth",
    }
    hashes = {}
    for key, path in files_to_hash.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing required Option A artifact: {path}")
        hashes[key] = sha256(path)

    lock = dict(
        option="Option A — frozen SF same-road interpolation dataset and checkpoints",
        scene="san_francisco",
        bs_xyz_m=static_manifest["bs_xyz_m"],
        radius_m=static_manifest["radius_m"],
        near_bs_threshold_m=NEAR_BS_M,
        split_type="same-road interpolation (endpoints >= 1 m from training points on the same OSM street network; not held-out streets)",
        static_split=dict(
            n_train=static_manifest["n_train"],
            n_validation=static_manifest["n_validation"],
            n_test=static_manifest["n_test"],
            min_separation_m=static_manifest["min_position_separation_m"],
            seed=static_manifest["seed"],
        ),
        calibration=calibration,
        checkpoints=dict(
            baseline=dict(
                path=str((STATIC / "RM_best.pth").relative_to(ROOT)),
                architecture="RadioMapNet (2-16-128-768, ReLU)",
                training="Noisy observation CSI, standard SELoss (legacy Yang baseline)",
            ),
            wider_mlp=dict(
                path=str((ABLATION / "wider_mlp.pth").relative_to(ROOT)),
                architecture="WiderRadioMapNet (2-128-256-768, ReLU)",
                training="Clean observation CSI, standard SELoss",
            ),
            fourier_clean=dict(
                path=str((ABLATION / "fourier_clean.pth").relative_to(ROOT)),
                architecture="FourierRadioMapNet (6-octave axis-aligned Fourier + 26-256-256-768, ReLU)",
                training="Clean observation CSI, standard SELoss",
            ),
        ),
        cohorts=dict(
            road_speed=dict(
                source=str(IDEAL.relative_to(ROOT)),
                n_routes=ideal_manifest["n_routes"],
                n_starts=ideal_manifest["n_starts"],
                min_train_separation_m=ideal_manifest["min_train_separation_m"],
                stratification=road_strat,
            ),
            speed_sweep=dict(
                source=str(SPEED.relative_to(ROOT)),
                n_routes=speed_manifest["n_routes"],
                n_original_starts=speed_manifest["n_original_starts"],
                n_common_starts=speed_manifest["n_common_starts"],
                stratification=speed_strat,
            ),
        ),
        sha256=hashes,
    )

    out_path = OUT / "dataset_lock.json"
    out_path.write_text(json.dumps(lock, indent=2) + "\n")
    print(f"Wrote Option A dataset lock to {out_path}")
    print("Road-speed 500ms stratification:", json.dumps(road_strat["500ms"]))
    print("Speed-sweep 5m/15m/30m stratification:")
    for k in ["5m", "15m", "30m"]:
        print(f"  {k}: {json.dumps(speed_strat[k])}")


if __name__ == "__main__":
    main()
