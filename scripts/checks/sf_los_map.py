"""Street LoS / NLoS map in Sionna San Francisco for one or more specified BS sites.

Streets are the OSM surface streets aligned by sf_osm_roads.py (samples every
--spacing-m on open ground inside the meshed city). LoS is geometric and
terrain-aware (los_ring_maps.los_with_terrain): UE 1.5 m above local ground,
blocked by terrain or buildings above the BS-UE line. No trees, vehicles or
materials. Give sites in scene metres or GPS; height is above local ground:

    arch -arm64 .venv/bin/python scripts/checks/sf_los_map.py --bs 332 -227 25
    arch -arm64 .venv/bin/python scripts/checks/sf_los_map.py --bs-latlon 37.7990 -122.4085 30

Several --bs / --bs-latlon give one panel each, same scale.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_fill_holes, maximum_filter, minimum_filter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.checks.compare_sionna_scenes import BUILDING_MIN_M, rasterise_by_mesh, scene_xml
from scripts.checks.los_ring_maps import los_with_terrain
from scripts.checks.munich_overlay import to_index
from scripts.checks.overlay_munich_osm_roads import gps_to_east_north, is_surface_street, line_coordinates, resample

SCENE_DIR = ROOT / "outputs/sionna/scene"


def sf_street_samples(roads_path, transform_path, spacing_m):
    """OSM surface-street samples (scene m) on open ground inside the city, plus rasters and the GPS->scene map."""
    fit = json.loads(transform_path.read_text())
    origin_gps = tuple(fit["origin_lat_lon"])
    rotation = np.asarray(fit["rotation_east_north_to_scene"])
    translation = np.asarray(fit["translation_scene_m"])

    def to_local(lon_lat):
        return gps_to_east_north(np.asarray(lon_lat, dtype=float), origin_gps) @ rotation + translation

    heights, origin, ground = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)
    building = heights > BUILDING_MIN_M
    city = binary_fill_holes(minimum_filter(maximum_filter(building, size=61), size=61))
    samples = np.concatenate([
        resample(to_local(np.asarray(coords, dtype=float)[:, :2]), spacing_m)
        for feature in json.loads(roads_path.read_text())["features"] if is_surface_street(feature.get("properties", {}))
        for coords in line_coordinates(feature.get("geometry") or {}) if len(coords) >= 2])
    ix, iy = to_index(samples, origin).T
    inside = (ix >= 0) & (iy >= 0) & (ix < heights.shape[1]) & (iy < heights.shape[0])
    samples, ix, iy = samples[inside], ix[inside], iy[inside]
    keep = ~building[iy, ix] & city[iy, ix]
    return samples[keep], heights, ground, origin, to_local


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bs", type=float, nargs=3, action="append", default=[], metavar=("X", "Y", "H"),
                        help="Site in scene metres, H above local ground")
    parser.add_argument("--bs-latlon", type=float, nargs=3, action="append", default=[], metavar=("LAT", "LON", "H"),
                        help="Site in GPS, H above local ground")
    parser.add_argument("--rings-m", type=float, nargs="+", default=[200.0, 250.0])
    parser.add_argument("--spacing-m", type=float, default=5.0)
    parser.add_argument("--full", action="store_true", help="Show the whole scene instead of zooming to the rings")
    parser.add_argument("--output", type=Path, default=None, help="Default: outputs/sionna/scene/sf_los_<sites>.png")
    parser.add_argument("--roads", type=Path, default=SCENE_DIR / "sf_osm_roads.geojson")
    parser.add_argument("--transform", type=Path, default=SCENE_DIR / "sf_osm_roads_overlay.json")
    args = parser.parse_args()

    samples, heights, ground, origin, to_local = sf_street_samples(args.roads, args.transform, args.spacing_m)
    surface = ground + heights
    sites = [(np.array([x, y]), h, f"({x:g}, {y:g})") for x, y, h in args.bs]
    sites += [(to_local([[lon, lat]])[0], h, f"({lat:.5f}, {lon:.5f})") for lat, lon, h in args.bs_latlon]
    if not sites:
        raise SystemExit("Give at least one --bs or --bs-latlon")
    rings = sorted(args.rings_m)
    outer = rings[-1]
    building = heights > BUILDING_MIN_M
    extent = (origin[0], origin[0] + heights.shape[1], origin[1], origin[1] + heights.shape[0])

    rows = []
    fig, axes = plt.subplots(1, len(sites), figsize=(8 * len(sites), 8.4), constrained_layout=True, squeeze=False)
    for ax, (xy, agl, label) in zip(axes[0], sites):
        cx, cy = to_index(xy, origin)
        if not (0 <= cx < heights.shape[1] and 0 <= cy < heights.shape[0]):
            raise SystemExit(f"BS {label} is outside the scene")
        roof = float(heights[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2].max())
        if agl < roof + 1:
            raise SystemExit(f"BS {label} at {agl:g} m is not above the {roof:.1f} m building under it")
        bs = np.r_[xy, ground[cy, cx] + agl]
        los = los_with_terrain(bs, samples, surface, ground, origin)
        distance = np.linalg.norm(samples - xy, axis=1)
        row = {"site": label, "bs_xyz_m": bs.round(1).tolist(), "height_above_ground_m": agl, "roof_under_bs_m": round(roof, 1)}
        lines = []
        for r in rings:
            near = distance <= r
            row[f"within_{r:g}m"] = {"n": int(near.sum()), "los_share": float(los[near].mean()) if near.any() else None}
            lines.append(f"≤ {r:g} m: {los[near].mean():.0%} LoS (n={int(near.sum())})" if near.any() else f"≤ {r:g} m: no streets")
        row["all_streets"] = {"n": int(len(los)), "los_share": float(los.mean())}
        rows.append(row)
        print(f"BS {label} -> scene ({xy[0]:.0f}, {xy[1]:.0f}), {agl:g} m above ground (roof {roof:.1f} m): " + "; ".join(lines))

        ax.imshow(np.where(building, 1.0, np.nan), extent=extent, origin="lower", cmap="Greys", vmin=0, vmax=2.5,
                  interpolation="nearest")
        show = np.ones(len(samples), bool) if args.full else distance <= outer + 60
        ax.scatter(*samples[show & ~los].T, s=4, c="#ff7f0e", lw=0, label="street: NLoS")
        ax.scatter(*samples[show & los].T, s=4, c="#1f77b4", lw=0, label="street: LoS")
        ax.scatter(*xy, marker="^", s=180, c="red", edgecolors="black", zorder=5)
        for r, ls in zip(rings, (":", "--", "-.", "-")):
            ax.add_patch(plt.Circle(xy, r, fill=False, ls=ls, lw=1.2, color="black", label=f"{r:g} m"))
        if args.full:
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
        else:
            ax.set_xlim(xy[0] - outer - 50, xy[0] + outer + 50)
            ax.set_ylim(xy[1] - outer - 50, xy[1] + outer + 50)
        ax.set_aspect("equal")
        ax.set_title(f"BS {label} = scene ({xy[0]:.0f}, {xy[1]:.0f}), {agl:g} m above ground\n" + ";  ".join(lines), fontsize=10)
        ax.legend(loc="lower left", fontsize=8, markerscale=3)
        ax.tick_params(labelsize=7)
    fig.suptitle("Sionna San Francisco: geometric LoS to OSM surface streets (UE 1.5 m above ground; terrain-aware)")
    stem = args.output.with_suffix("") if args.output else SCENE_DIR / ("sf_los_" + "__".join(
        f"{r['bs_xyz_m'][0]:g}_{r['bs_xyz_m'][1]:g}_h{r['height_above_ground_m']:g}" for r in rows))
    fig.savefig(f"{stem}.png", dpi=130)
    plt.close(fig)
    Path(f"{stem}.json").write_text(json.dumps({"rings_m": rings, "street_spacing_m": args.spacing_m, "sites": rows}, indent=2) + "\n")
    print(f"Saved {stem}.png and .json")


if __name__ == "__main__":
    main()
