"""Select 20 diagnostic route positions; no ray tracing or SNR calibration.

Four adjacent LoS-transition pairs, two turn pairs (one per LoS class),
and eight distance-stratified points. Labels are stored raster geometry,
not PathSolver outcomes. This intentionally balanced sample is not a split
or a representative sample for noise calibration.
"""
import argparse
import csv
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from matplotlib.path import Path as PolygonPath
from scripts.checks.compare_sionna_scenes import scene_xml, GROUND_NAMES
from scripts.checks.plot_munich_topdown import read_ply

SOURCE = ROOT / "outputs/sionna/routes/sf_road_trajectories_r200_n300_seed0.npz"
STEM = ROOT / "outputs/sionna/probe/sf_route_probe_positions_r200_n20"


def terrain_mask(xy):
    # Test real terrain polygons: the shared raster extrapolates ground outside the mesh.
    terrain = np.zeros(len(xy), dtype=bool)
    point_tree = cKDTree(xy)
    scene = scene_xml("san_francisco")
    for item in ET.parse(scene).findall(".//shape/string[@name='filename']"):
        mesh = scene.parent / item.attrib["value"]
        if not any(word in mesh.stem.lower() for word in GROUND_NAMES):
            continue
        vertices, faces = read_ply(mesh)
        for face in faces:
            polygon = vertices[list(face), :2]
            lower, upper = polygon.min(axis=0), polygon.max(axis=0)
            centre = (lower + upper) / 2
            candidates = np.asarray(point_tree.query_ball_point(centre, np.linalg.norm(upper - lower) / 2 + 1e-6), dtype=int)
            candidates = candidates[~terrain[candidates]]
            if len(candidates):
                terrain[candidates] |= PolygonPath(polygon).contains_points(xy[candidates], radius=1e-7)
    return terrain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--radius-m", type=float, default=200.0)
    parser.add_argument("--output-stem", type=Path, default=STEM)
    args = parser.parse_args()
    source, stem = args.source.resolve(), args.output_stem.resolve()
    if args.radius_m <= 0:
        parser.error("--radius-m must be positive")
    with np.load(source) as saved:
        d = {k: saved[k] for k in saved.files}
    xy, los, traj = d["xy"], d["los"], d["traj"]
    radius = np.linalg.norm(xy - d["bs_xyz"][:2], axis=1)
    terrain = terrain_mask(xy)
    valid = (terrain & ~d["on_building"] & np.isfinite(xy).all(axis=1)
             & np.isfinite(d["z"]) & (radius <= args.radius_m))
    same = traj[1:] == traj[:-1]
    adjacent_valid = same & valid[:-1] & valid[1:]
    switches = np.flatnonzero(adjacent_valid & (los[1:] != los[:-1]))
    heading_change = np.abs((np.diff(d["heading"]) + 180) % 360 - 180)
    turns = np.flatnonzero(adjacent_valid & (heading_change > 30)
                          & (los[1:] == los[:-1]))
    selected, reasons, pair_ids, event_centres = [], [], [], []
    used_routes = set()

    def pair(candidates, name):
        candidates = [int(i) for i in candidates if int(traj[i]) not in used_routes
                      and i not in selected and i + 1 not in selected]
        if not candidates:
            raise ValueError(f"No unused route for {name}")
        centres = (xy[candidates] + xy[np.asarray(candidates) + 1]) / 2
        if event_centres:
            score = np.linalg.norm(centres[:, None] - np.asarray(event_centres)[None], axis=2).min(axis=1)
        else:
            score = np.linalg.norm(centres - d["bs_xyz"][:2], axis=1)
        i = candidates[int(np.argmax(score))]
        event_centres.append((xy[i] + xy[i + 1]) / 2)
        used_routes.add(int(traj[i]))
        for j, side in ((i, "before"), (i + 1, "after")):
            selected.append(j)
            reasons.append(f"{name}_{side}")
            pair_ids.append(len(event_centres) - 1)

    for repeat in range(2):
        pair(switches[los[switches]], f"los_to_nlos_{repeat}")
        pair(switches[~los[switches]], f"nlos_to_los_{repeat}")
    for state in (True, False):
        pair(turns[los[turns] == state], "turn_los" if state else "turn_nlos")
    for state in (True, False):
        pool = np.flatnonzero(valid & (los == state))
        bounds = np.quantile(radius[pool], np.linspace(0, 1, 5))
        for band in range(4):
            candidates = pool[(radius[pool] >= bounds[band]) & (radius[pool] <= bounds[band + 1])]
            candidates = np.asarray([i for i in candidates if i not in selected], dtype=int)
            if not len(candidates):
                raise ValueError("Empty distance stratum")
            distance = np.linalg.norm(xy[candidates, None] - xy[np.asarray(selected)][None], axis=2).min(axis=1)
            i = int(candidates[np.argmax(distance)])
            selected.append(i)
            reasons.append(f"distance_quartile_{band + 1}_{'los' if state else 'nlos'}")
            pair_ids.append(-1)
    idx = np.asarray(selected)
    assert len(idx) == len(np.unique(idx)) == 20
    assert valid[idx].all() and los[idx].sum() == 10
    assert len(np.unique(xy[idx], axis=0)) == 20
    rows = []
    for k, i in enumerate(idx):
        rows.append(dict(probe_id=k, source_index=int(i), reason=reasons[k], pair_id=pair_ids[k],
                         trajectory=int(traj[i]), time_s=float(d["t"][i]),
                         x_m=float(xy[i, 0]), y_m=float(xy[i, 1]), z_m=float(d["z"][i]),
                         horizontal_distance_m=float(radius[i]), distance_3d_m=float(d["dist_bs"][i]),
                         geometric_los=bool(los[i]), near_turn=bool(d["near_turn"][i]),
                         on_building=bool(d["on_building"][i]),
                         way_name=str(d["ways_name"][d["way"][i]])))
    summary = dict(source=str(source.relative_to(ROOT)), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   radius_m=args.radius_m, bs_xyz_m=d["bs_xyz"].tolist(), n_positions=20, n_los=10, n_nlos=10,
                   n_source_samples_outside_terrain=int((~terrain).sum()),
                   n_trajectories=int(len(np.unique(traj[idx]))),
                   horizontal_distance_range_m=[float(radius[idx].min()), float(radius[idx].max())],
                   note="Diagnostic selection only. Selected points lie on terrain polygons. Stored raster geometry labels; no ray tracing or noise calibration. "
                        "Adjacent event pairs are 0.1 s apart at original route speeds. Distance quartiles are per LoS class.",
                   positions=rows)
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    with stem.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(stem.with_suffix(".npz"), source_index=idx, reason=np.asarray(reasons),
                        pair_id=np.asarray(pair_ids), bs_xyz=d["bs_xyz"],
                        **{k: d[k][idx] for k in ("xy", "z", "traj", "t", "s", "los", "heading", "speed", "way", "near_turn", "on_building", "dist_bs")})
    fig, ax = plt.subplots(figsize=(9, 9), constrained_layout=True)
    ax.scatter(*xy[::10].T, s=1, color="0.8", label="Existing route samples")
    for state, color, label in ((True, "tab:blue", "LoS"), (False, "tab:orange", "NLoS")):
        points = idx[los[idx] == state]
        ax.scatter(*xy[points].T, s=45, c=color, label=label)
    for k in range(0, 12, 2):
        ax.plot(*xy[idx[k:k + 2]].T, c="black", lw=1)
    for k, i in enumerate(idx):
        ax.annotate(str(k), xy[i], xytext=(4, 5 if k % 2 == 0 else -12), textcoords="offset points", fontsize=8)
    ax.scatter(*d["bs_xyz"][:2], marker="*", s=180, color="red", label="BS")
    ax.add_patch(plt.Circle(d["bs_xyz"][:2], args.radius_m, fill=False, linestyle="--", color="0.5"))
    ax.set(xlabel="Scene x (m)", ylabel="Scene y (m)", title="SF route probe: 20 positions (geometry labels)", aspect="equal")
    ax.legend()
    fig.savefig(stem.with_suffix(".png"), dpi=160)
    plt.close(fig)
    print(json.dumps({k: v for k, v in summary.items() if k != "positions"}, indent=2))
    for row in rows:
        print(f"{row['probe_id']:2d} {row['reason']:28s} route={row['trajectory']:3d} r={row['horizontal_distance_m']:6.1f} m")


if __name__ == "__main__":
    main()
