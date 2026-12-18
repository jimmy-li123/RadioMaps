"""Compare Sionna's bundled city scenes: layout, building heights and street widths.

For each scene the meshes are rasterised at 1 m. Ground meshes are found by
name (Munich/Florence "ground", Etoile "Plane", San Francisco "Terrain", which
is hilly), and building height is measured above the local ground, so terrain
is not mistaken for buildings. "City" is the building mask closed over 60 m
(so the bare ground plane around the city is excluded), and each open city
cell gets its distance to the nearest building. Street width is estimated on the medial axis of the open ground
(cells whose clearance is a local maximum): width = 2 x clearance there.
Narrow gaps between buildings (courtyards, slivers) dominate the raw median,
so the headline "street width" is the median over medial-axis cells at least
6 m wide; squares and plazas still inflate the upper tail. Geometry only.
"""

import argparse
import importlib.util
import json
import xml.etree.ElementTree as ET
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from PIL import Image, ImageDraw
from scipy.ndimage import binary_fill_holes, distance_transform_edt, maximum_filter, minimum_filter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.checks.plot_munich_topdown import read_ply

OUT_DIR = ROOT / "outputs/sionna/scene"
GROUND_NAMES = ("ground", "plane", "terrain")
BUILDING_MIN_M = 2.0     # above local ground


def rasterise_by_mesh(scene, return_ground=False):
    """Building height above local ground (1 m raster); ground meshes identified by file name.

    With return_ground, also returns the ground elevation raster (for hilly scenes)."""
    tree = ET.parse(scene)
    ground_faces, building_faces = [], []
    for item in tree.findall(".//shape/string[@name='filename']"):
        path = scene.parent / item.attrib["value"]
        is_ground = any(word in path.stem.lower() for word in GROUND_NAMES)
        vertices, faces = read_ply(path)
        for face in faces:
            points = vertices[list(face)]
            xy = points[:, :2]
            area = abs(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - xy[:, 1] * np.roll(xy[:, 0], -1))) / 2
            if area >= 1e-3:
                z = float(points[:, 2].mean() if is_ground else points[:, 2].max())
                (ground_faces if is_ground else building_faces).append((xy, z))
    if not ground_faces:
        raise SystemExit(f"No ground mesh found in {scene}")
    all_xy = np.concatenate([xy for xy, _ in building_faces])
    origin = np.floor(all_xy.min(axis=0)) - 40
    size = (np.ceil((all_xy.max(axis=0) - origin)) + 40).astype(int)

    def draw(faces):
        image = Image.new("F", tuple(size), np.nan)
        pen = ImageDraw.Draw(image)
        for xy, z in sorted(faces, key=lambda item: item[1]):      # higher surfaces last
            pen.polygon([tuple(p) for p in xy - origin], fill=z)
        return np.asarray(image)

    ground_z, top_z = draw(ground_faces), draw(building_faces)
    # Fill ground holes (often cut out under buildings) with the nearest ground value.
    missing = np.isnan(ground_z)
    if missing.any():
        _, (iy, ix) = distance_transform_edt(missing, return_indices=True)
        ground_z = ground_z[iy, ix]
    height = np.where(np.isnan(top_z), 0.0, np.maximum(top_z - ground_z, 0.0))
    return (height, origin, ground_z) if return_ground else (height, origin)


def scene_xml(name):
    spec = importlib.util.find_spec("sionna")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("Sionna is not installed")
    return Path(next(iter(spec.submodule_search_locations))) / f"rt/scenes/{name}/{name}.xml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", default=["munich", "etoile", "florence", "san_francisco"])
    args = parser.parse_args()

    rows, rasters = [], []
    for name in args.scenes:
        heights, origin = rasterise_by_mesh(scene_xml(name))
        building = heights > BUILDING_MIN_M
        city = binary_fill_holes(minimum_filter(maximum_filter(building, size=61), size=61))
        open_city = city & ~building
        clearance = distance_transform_edt(~building)
        ridge = open_city & (clearance >= 1.0) & (clearance >= maximum_filter(clearance, size=3))
        width = 2 * clearance[ridge]
        roofs = heights[building]
        row = {
            "scene": name, "extent_m": [int(heights.shape[1]), int(heights.shape[0])],
            "city_area_km2": float(city.sum() / 1e6), "building_cover": float(building[city].mean()),
            "roof_m_median": float(np.median(roofs)), "roof_m_p90": float(np.percentile(roofs, 90)),
            "street_width_m_median": float(np.median(width)), "street_width_m_p25": float(np.percentile(width, 25)),
            "street_width_m_p75": float(np.percentile(width, 75)),
            "share_ridge_width_ge_20m": float(np.mean(width >= 20)),
            "street_width_m_median_ge6": float(np.median(width[width >= 6])),
            "street_width_m_p75_ge6": float(np.percentile(width[width >= 6], 75)),
        }
        rows.append(row)
        rasters.append((name, heights, building, open_city, clearance, origin))
        print(f"{name:14s} {row['extent_m'][0]}x{row['extent_m'][1]} m, city {row['city_area_km2']:.2f} km2, "
              f"buildings cover {row['building_cover']:.0%}, roofs median {row['roof_m_median']:.1f} m "
              f"(p90 {row['roof_m_p90']:.1f}), streets (gaps ≥ 6 m) median {row['street_width_m_median_ge6']:.1f} m, "
              f"p75 {row['street_width_m_p75_ge6']:.1f} m; all gaps median {row['street_width_m_median']:.1f} m, "
              f"≥20 m wide {row['share_ridge_width_ge_20m']:.0%}")

    # One panel per scene at the same metres-per-inch scale, plus width histograms.
    span = max(max(r[1].shape) for r in rasters)
    fig = plt.figure(figsize=(6 * len(rasters), 12), constrained_layout=True)
    grid = fig.add_gridspec(2, len(rasters), height_ratios=[1.6, 1])
    colours = ListedColormap(["#ffffff", "#d9e6d3", "#9fc59a", "#b9b2a6"])
    for k, (name, heights, building, open_city, clearance, origin) in enumerate(rasters):
        ax = fig.add_subplot(grid[0, k])
        base = np.zeros(heights.shape, np.int8)
        base[open_city] = 1
        base[open_city & (clearance >= 5)] = 2       # ≥ 10 m wide
        base[building] = 3
        extent = (origin[0], origin[0] + heights.shape[1], origin[1], origin[1] + heights.shape[0])
        ax.imshow(base, extent=extent, origin="lower", cmap=colours, vmin=0, vmax=3, interpolation="nearest")
        cx, cy = origin + np.array(heights.shape[::-1]) / 2
        ax.set_xlim(cx - span / 2, cx + span / 2)
        ax.set_ylim(cy - span / 2, cy + span / 2)
        ax.set_aspect("equal")
        r = rows[k]
        ax.set_title(f"{name}: street width median {r['street_width_m_median_ge6']:.0f} m (gaps ≥ 6 m), "
                     f"roofs {r['roof_m_median']:.0f} m\n"
                     f"buildings cover {r['building_cover']:.0%} of {r['city_area_km2']:.2f} km²", fontsize=10)
        ax.tick_params(labelsize=7)
        hx = fig.add_subplot(grid[1, k])
        ridge = open_city & (clearance >= 1.0) & (clearance >= maximum_filter(clearance, size=3))
        hx.hist(np.minimum(2 * clearance[ridge], 60), bins=np.arange(0, 61, 2), color="#4c72b0")
        hx.axvline(r["street_width_m_median_ge6"], color="black", lw=1)
        hx.axvline(6, color="grey", lw=0.8, ls=":")
        hx.set_xlabel("open-space width on the medial axis (m, capped at 60)")
        hx.set_ylabel("medial-axis cells")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colours(i)) for i in (3, 2, 1)],
               labels=["building", "open, ≥ 10 m wide", "open, < 10 m wide"], loc="upper right", fontsize=9)
    fig.suptitle("Sionna bundled city scenes at the same scale (geometry only)")
    fig.savefig(OUT_DIR / "sionna_scene_comparison.png", dpi=110)
    plt.close(fig)
    (OUT_DIR / "sionna_scene_comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Saved {OUT_DIR / 'sionna_scene_comparison.png'} and .json")


if __name__ == "__main__":
    main()
