"""Export DeepMIMO Sydney's raw scene geometry for a Sionna RT feasibility test.

This converts existing Cartesian metre coordinates, without moving or scaling
them. The raw face material indices all refer to material 0; the matching
radio parameters are copied to geometry.json for the Sionna probe.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import config


def mat_array(path):
    values = [v for k, v in loadmat(path).items() if not k.startswith("__")]
    if len(values) != 1:
        raise ValueError(f"Expected one data array in {path}")
    return np.asarray(values[0])


def triangles_for_face(face, vertices):
    """Fan-triangulate a planar convex polygon; reject faces that need more work."""
    ids = list(map(int, face))
    if len(ids) < 3:
        return []  # The raw terrain also contains line segments.
    if ids[0] == ids[-1]:
        ids.pop()
    if len(ids) < 3 or len(set(ids)) != len(ids):
        raise ValueError(f"Degenerate face indices: {face}")
    points = vertices[ids].astype(np.float64)
    normal = np.sum(np.cross(points, np.roll(points, -1, axis=0)), axis=0)
    if np.linalg.norm(normal) < 1e-7:
        raise ValueError(f"Zero-area face: {face}")
    unit_normal = normal / np.linalg.norm(normal)
    if np.max(np.abs((points - points[0]) @ unit_normal)) > 1e-4:
        raise ValueError(f"Non-planar face needs a different triangulator: {face}")
    projected = np.delete(points, np.argmax(np.abs(normal)), axis=1)
    edges = np.roll(projected, -1, axis=0) - projected
    turns = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    if np.any(turns > 1e-7) and np.any(turns < -1e-7):
        raise ValueError(f"Concave face needs a constrained triangulator: {face}")
    return [(ids[0], ids[i], ids[i + 1]) for i in range(1, len(ids) - 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=config.OUTPUTS_DIR / "sionna/scene")
    args = parser.parse_args()
    raw = config.RAW_DATA_DIR
    vertices = mat_array(raw / "vertices.mat")
    objects = json.loads((raw / "objects.json").read_text())
    params = json.loads((raw / "params.json").read_text())
    tx = mat_array(raw / "tx_pos_t001_tx000_r000.mat")[0].tolist()
    receivers = mat_array(raw / "rx_pos_t001_tx000_r000.mat")
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.all(np.isfinite(vertices)):
        raise ValueError("Expected finite 3D Sydney vertices")
    if len(objects) == 0 or len(receivers) == 0:
        raise ValueError("Missing scene objects or receiver coordinates")

    seen_faces = set()
    mesh_lines = ["# Sydney raw scene, unscaled Cartesian metres", "# Generated for Sionna RT feasibility only"]
    mesh_lines += [f"v {x:.8f} {y:.8f} {z:.8f}" for x, y, z in vertices]
    n_triangles = n_faces = n_lines = n_duplicates = 0
    material_ids = set()
    roof_polygons = []
    for obj in objects:
        mesh_lines.append(f"g {obj['label']}_{obj['id']}")
        for face, material_id in zip(obj["face_vertex_idxs"], obj["face_material_idxs"], strict=True):
            if len(face) < 3:
                n_lines += 1
                continue
            if min(face) < 0 or max(face) >= len(vertices):
                raise ValueError(f"Face index outside vertex array in object {obj['id']}")
            key = tuple(sorted(face))
            if key in seen_faces:
                n_duplicates += 1
                continue
            seen_faces.add(key)
            material_ids.add(int(material_id))
            triangles = triangles_for_face(face, vertices)
            points = vertices[face]
            if obj["label"] == "buildings" and np.ptp(points[:, 2]) < 1e-3 and np.mean(points[:, 2]) > 1.5:
                roof_polygons.append(points[:, :2])
            mesh_lines += ["f " + " ".join(str(i + 1) for i in tri) for tri in triangles]
            n_faces += 1
            n_triangles += len(triangles)
    if material_ids != {0}:
        raise ValueError(f"Expected one raw face material (0), found {material_ids}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mesh = args.out_dir / "sydney_raw.obj"
    mesh.write_text("\n".join(mesh_lines) + "\n")
    metadata = {
        "purpose": "Sionna RT geometry feasibility; not validated against Wireless InSite CSI",
        "coordinate_units": "metres, raw DeepMIMO Cartesian coordinates; no transform",
        "n_objects": len(objects), "n_vertices": len(vertices), "n_polygon_faces": n_faces,
        "n_triangles": n_triangles, "skipped_line_faces": n_lines,
        "skipped_duplicate_faces": n_duplicates,
        "bounds_min_m": vertices.min(axis=0).tolist(),
        "bounds_max_m": vertices.max(axis=0).tolist(),
        "bs_position_m": tx,
        "receiver_bounds_min_m": receivers.min(axis=0).tolist(),
        "receiver_bounds_max_m": receivers.max(axis=0).tolist(),
        "n_raw_receiver_rows": len(receivers),
        "raw_material_0": params["materials"]["material_0"],
        "carrier_frequency_hz": params["rt_params"]["frequency"],
        "warning": "Matching geometry/material numbers does not match Sionna's propagation model to Wireless InSite.",
    }
    (args.out_dir / "geometry.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # A quick visual check that buildings, receiver samples and the BS share
    # the same x/y frame. This does not validate roads or radio propagation.
    cache = args.out_dir / ".cache"
    cache.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.add_collection(PolyCollection(roof_polygons, facecolors="#aaaeb5", edgecolors="#455260", linewidths=0.35))
    ax.scatter(receivers[::max(1, len(receivers) // 3000), 0],
               receivers[::max(1, len(receivers) // 3000), 1],
               s=2, c="#4084aa", alpha=0.3, label="receiver samples")
    ax.scatter([tx[0]], [tx[1]], s=110, marker="*", c="#d34b37", label="BS")
    ax.set(xlabel="Sydney x (m)", ylabel="Sydney y (m)", title="Raw scene geometry and receiver locations")
    ax.set_aspect("equal")
    ax.autoscale()
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(args.out_dir / "geometry_preview.png", dpi=180)
    plt.close(fig)
    print(f"Wrote {mesh}: {n_triangles} triangles from {n_faces} polygon faces")
    print(f"Skipped {n_lines} line faces and {n_duplicates} duplicate polygon faces")


if __name__ == "__main__":
    main()
