"""Check whether the exported Sydney mesh agrees with saved direct radio paths.

A ray labelled line of sight in the original Wireless InSite data should not
cross a building in a faithful Sionna scene. This check uses the *exported*
OBJ, so it also catches mistakes made while converting the raw scene files.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[2]


def read_obj(path):
    vertices, faces = [], []
    with path.open() as source:
        for line in source:
            if line.startswith("v "):
                vertices.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                ids = [int(x.split("/")[0]) - 1 for x in line.split()[1:]]
                if len(ids) != 3:
                    raise ValueError("Expected a triangulated OBJ")
                faces.append(ids)
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("OBJ has no 3D vertices or triangle faces")
    return vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]


def first_segment_hit(start, end, triangles):
    """Return the nearest interior triangle hit along a BS-to-UE segment."""
    a, b, c = triangles
    direction = end - start
    edge1, edge2 = b - a, c - a
    h = np.cross(direction, edge2)
    det = np.einsum("ij,ij->i", edge1, h)
    possible = np.abs(det) > 1e-10
    inv_det = np.divide(1.0, det, out=np.zeros_like(det), where=possible)
    s = start - a
    u = inv_det * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, edge1)
    v = inv_det * np.einsum("j,ij->i", direction, q)
    t = inv_det * np.einsum("ij,ij->i", edge2, q)
    hit = possible & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7)
    # Exclude only the immediate BS/UE endpoints, where a surface may touch
    # an antenna without obstructing the path between them.
    hit &= (t > 1e-4) & (t < 1 - 1e-4)
    return (start + direction * np.min(t[hit])).tolist() if np.any(hit) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, default=ROOT / "outputs/sionna/scene/sydney_raw.obj")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/sionna/scene/geometry_los_audit.json")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")

    raw = args.raw_dir
    triangles = read_obj(args.mesh)
    power = loadmat(raw / "power_t001_tx000_r000.mat")["power"]
    interactions = loadmat(raw / "inter_t001_tx000_r000.mat")["inter"]
    receivers = loadmat(raw / "rx_pos_t001_tx000_r000.mat")["rx_pos"]
    transmitter = loadmat(raw / "tx_pos_t001_tx000_r000.mat")["tx_pos"][0].astype(np.float64)
    direct_rows = np.flatnonzero(np.any(np.isfinite(power) & (interactions == 0), axis=1))
    if len(direct_rows) == 0:
        raise ValueError("No raw line-of-sight paths were found")
    selected = direct_rows[np.linspace(0, len(direct_rows) - 1, min(args.samples, len(direct_rows)), dtype=int)]
    contradictions = []
    for row in selected:
        hit = first_segment_hit(transmitter, receivers[row].astype(np.float64), triangles)
        if hit is not None:
            contradictions.append({"raw_receiver_row": int(row),
                                   "receiver_m": receivers[row].tolist(), "mesh_hit_m": hit})
    report = {
        "mesh": str(args.mesh), "raw_dir": str(raw),
        "n_direct_paths_available": int(len(direct_rows)),
        "n_direct_paths_checked": int(len(selected)),
        "n_direct_paths_blocked_by_mesh": len(contradictions),
        "blocked_fraction": len(contradictions) / len(selected),
        "examples": contradictions[:10],
        "interpretation": "Blocked direct paths show the exported mesh does not faithfully reproduce the saved Wireless InSite propagation scene.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(contradictions)}/{len(selected)} saved direct paths intersect the exported mesh")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
