"""Align OSM roads to the Sionna San Francisco scene and draw the overlay.

Same method as overlay_munich_osm_roads.py: a rotation + translation fitted to
the landmarks in sf_landmarks.json (GPS vs mesh), then refined by a grid search
so that surface-street samples sit on open ground (mean depth into buildings
minimised). Each landmark's error under the refined fit is reported as a check.
Buildings are measured above the local terrain (compare_sionna_scenes.py), so
the hills do not count as buildings. Writes sf_osm_roads_overlay.png/.json
(the JSON holds the transform for later scripts) and a zoom crop.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.checks.compare_sionna_scenes import BUILDING_MIN_M, rasterise_by_mesh, scene_xml
from scripts.checks.overlay_munich_osm_roads import (fit_transform, gps_to_east_north, is_surface_street,
                                                     line_coordinates, resample)

SCENE_DIR = ROOT / "outputs/sionna/scene"


def refine(street_en, rotation, translation, building, origin):
    """Grid-search rotation and shift so street samples avoid buildings (as overlay_munich_osm_roads.refine_transform)."""
    depth = np.minimum(distance_transform_edt(building), 10)
    centre = street_en.mean(axis=0)
    base_angle = np.arctan2(rotation[0, 1], rotation[0, 0])
    anchor = centre @ rotation + translation

    def apply(angle, shift):
        c, s = np.cos(angle), np.sin(angle)
        r = np.array([[c, s], [-s, c]])
        return r, anchor + shift - centre @ r

    def cost(angle, shift):
        r, t = apply(angle, shift)
        ix, iy = np.floor(street_en @ r + t - origin).astype(int).T
        inside = (ix >= 0) & (iy >= 0) & (ix < depth.shape[1]) & (iy < depth.shape[0])
        return depth[iy[inside], ix[inside]].mean(), (~building)[iy[inside], ix[inside]].mean()

    best = (np.inf, 0.0, base_angle, np.zeros(2))
    for angle_step, shift_step, half in ((1.0, 4.0, (12, 40)), (0.25, 1.0, (1, 4))):
        angle0, shift0 = best[2], best[3]
        for angle in angle0 + np.radians(np.arange(-half[0], half[0] + 1e-9, angle_step)):
            for dx in np.arange(-half[1], half[1] + 1e-9, shift_step):
                for dy in np.arange(-half[1], half[1] + 1e-9, shift_step):
                    mean_depth, on_open = cost(angle, shift0 + [dx, dy])
                    if mean_depth < best[0]:
                        best = (mean_depth, on_open, angle, shift0 + [dx, dy])
    r, t = apply(best[2], best[3])
    start = cost(base_angle, np.zeros(2))
    return r, t, {"mean_depth_into_buildings_m": float(best[0]), "street_samples_on_open_ground": float(best[1]),
                  "landmark_fit_score": {"mean_depth_into_buildings_m": float(start[0]),
                                         "street_samples_on_open_ground": float(start[1])},
                  "rotation_deg": float(np.degrees(best[2])), "shift_from_landmark_fit_m": best[3].tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roads", type=Path, default=SCENE_DIR / "sf_osm_roads.geojson")
    parser.add_argument("--landmarks", type=Path, default=SCENE_DIR / "sf_landmarks.json")
    parser.add_argument("--zoom", type=float, nargs=4, default=[150, 500, -420, -80], metavar=("X0", "X1", "Y0", "Y1"))
    args = parser.parse_args()

    landmarks = json.loads(args.landmarks.read_text())["landmarks"]
    origin_gps, rotation, translation, rms = fit_transform(landmarks)
    print(f"landmark fit: rotation {np.degrees(np.arctan2(rotation[0, 1], rotation[0, 0])):.2f} deg, RMS {rms:.1f} m")

    heights, origin, _ = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)
    building = heights > BUILDING_MIN_M
    features = json.loads(args.roads.read_text())["features"]
    ways = [(feature.get("properties", {}), gps_to_east_north(np.asarray(coords, dtype=float)[:, :2], origin_gps))
            for feature in features for coords in line_coordinates(feature.get("geometry") or {}) if len(coords) >= 2]
    street_en = np.concatenate([resample(en, 2.0) for props, en in ways if is_surface_street(props)])
    rotation, translation, score = refine(street_en, rotation, translation, building, origin)
    print(f"refined: rotation {score['rotation_deg']:.2f} deg, shift {np.round(score['shift_from_landmark_fit_m'], 1)} m, "
          f"street samples on open ground {score['landmark_fit_score']['street_samples_on_open_ground']:.1%} -> "
          f"{score['street_samples_on_open_ground']:.1%}")

    landmark_errors = []
    for point in landmarks:
        xy = gps_to_east_north([point["lon"], point["lat"]], origin_gps) @ rotation + translation
        error = float(np.hypot(*(xy - [point["x"], point["y"]])))
        landmark_errors.append({"name": point["name"], "mesh_xy": [point["x"], point["y"]],
                                "osm_xy": xy.round(1).tolist(), "error_m": round(error, 1)})
        print(f"  {point['name'][:50]:50s} error {error:5.1f} m")

    extent = (origin[0], origin[0] + heights.shape[1], origin[1], origin[1] + heights.shape[0])
    for suffix, view, size in (("", None, (14, 11)), ("_zoom", args.zoom, (10, 10))):
        fig, ax = plt.subplots(figsize=size, constrained_layout=True)
        ax.imshow(np.where(building, 1.0, np.nan), extent=extent, origin="lower", cmap="Greys", vmin=0, vmax=2.5,
                  interpolation="nearest")
        for props, en in ways:
            xy = en @ rotation + translation
            street = is_surface_street(props)
            ax.plot(*xy.T, color="#d62728" if street else "#1f77b4", lw=1.4 if street else 0.6, alpha=0.9 if street else 0.6)
        for row in landmark_errors:
            ax.scatter(*row["mesh_xy"], marker="o", s=60, facecolors="none", edgecolors="black", zorder=5)
            ax.scatter(*row["osm_xy"], marker="x", s=50, c="magenta", zorder=6)
        ax.set_aspect("equal")
        ax.set_xlim(*(view[:2] if view else extent[:2]))
        ax.set_ylim(*(view[2:] if view else extent[2:]))
        ax.set_title(f"OSM roads on Sionna San Francisco (red = surface streets, blue = other ways; o mesh landmark, x OSM)\n"
                     f"rotation {score['rotation_deg']:.2f}°, {score['street_samples_on_open_ground']:.1%} of street samples "
                     f"on open ground", fontsize=10)
        fig.savefig(SCENE_DIR / f"sf_osm_roads_overlay{suffix}.png", dpi=130)
        plt.close(fig)

    summary = {"origin_lat_lon": list(origin_gps), "rotation_east_north_to_scene": rotation.tolist(),
               "translation_scene_m": translation.tolist(), "landmark_rms_m": rms, "refinement": score,
               "landmarks": landmark_errors, "n_ways": len(ways)}
    (SCENE_DIR / "sf_osm_roads_overlay.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {SCENE_DIR / 'sf_osm_roads_overlay.png'}, _zoom.png and .json")


if __name__ == "__main__":
    main()
