"""Score OSM mobile-phone mast sites as BS candidates for the Sionna Munich scene.

Each OSM mast/antenna inside the scene that is tagged as a phone or
communication site becomes a candidate. Its height is the mesh roof under it
plus a mast height; --mast-heights sweeps several (the OSM height tag, 3-4 m
where present, is recorded but a short mast on a set-back roof sees almost no
street, so taller masts are tried too). Sites whose surroundings are not
meshed (the scene is a rough circle; outside it there are no buildings, so LoS
is meaningless) are skipped, and so are street samples there. Every surface street
sample (OSM streets, every --spacing-m, on open ground) is then checked for
geometric LoS to the candidate, as in munich_overlay.py: a 3D straight line
against roof heights, no trees, vehicles or materials.

Needs munich_overlay_roads_overlay.json from
``overlay_munich_osm_roads.py --refine`` for the GPS -> local transform.
Writes a map per candidate and a summary JSON in outputs/sionna/scene/.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.checks.munich_overlay import GROUND_MAX_M, UE_HEIGHT_M, munich_xml, rasterise, to_index
from scripts.checks.overlay_munich_osm_roads import gps_to_east_north, is_surface_street, line_coordinates, resample

SCENE_DIR = ROOT / "outputs/sionna/scene"
MIN_BUILDING_SHARE = 0.15     # of cells within 60 m; below this the site is outside the meshed city


def is_phone_site(properties):
    return (properties.get("communication:mobile_phone") == "yes" or properties.get("antenna:type") == "mobile_phone"
            or properties.get("tower:type") == "communication")


def los_fraction_map(bs_xyz, ue_xy, heights, origin, step_m=1.0, chunk=512):
    """Geometric LoS from one BS to many UE points (vectorised version of munich_overlay.geometric_los)."""
    out = np.zeros(len(ue_xy), dtype=bool)
    for start in range(0, len(ue_xy), chunk):
        ue = np.c_[ue_xy[start:start + chunk], np.full(min(chunk, len(ue_xy) - start), UE_HEIGHT_M)]
        n_steps = max(2, int(np.linalg.norm(ue[:, :2] - bs_xyz[:2], axis=1).max() / step_m))
        t = np.linspace(0, 1, n_steps)[1:-1]
        line = bs_xyz[None, None] + t[None, :, None] * (ue - bs_xyz)[:, None]     # (points, steps, 3)
        ix, iy = to_index(line[..., :2], origin).transpose(2, 0, 1)
        inside = (ix >= 0) & (iy >= 0) & (ix < heights.shape[1]) & (iy < heights.shape[0])
        roof = np.zeros(ix.shape)
        roof[inside] = heights[iy[inside], ix[inside]]
        out[start:start + len(ue)] = np.all(roof <= line[..., 2], axis=1)
    return out


def street_samples(roads_path, transform_path, spacing_m):
    """Surface-street samples (local m) on open ground inside the meshed city, plus the mesh rasters."""
    fit = json.loads(transform_path.read_text())
    if not fit.get("refinement"):
        raise SystemExit("Run overlay_munich_osm_roads.py with --refine first")
    origin_gps = tuple(fit["origin_lat_lon"])
    rotation = np.asarray(fit["rotation_east_north_to_scene"])
    translation = np.asarray(fit["translation_scene_m"])

    def to_local(lon_lat):
        return gps_to_east_north(np.asarray(lon_lat, dtype=float), origin_gps) @ rotation + translation

    heights, ground, origin = rasterise(munich_xml())
    open_ground = ground & (heights <= GROUND_MAX_M)
    samples = np.concatenate([
        resample(to_local(np.asarray(coords, dtype=float)[:, :2]), spacing_m)
        for feature in json.loads(roads_path.read_text())["features"] if is_surface_street(feature.get("properties", {}))
        for coords in line_coordinates(feature.get("geometry") or {}) if len(coords) >= 2])
    ix, iy = to_index(samples, origin).T
    inside = (ix >= 0) & (iy >= 0) & (ix < heights.shape[1]) & (iy < heights.shape[0])
    samples, ix, iy = samples[inside], ix[inside], iy[inside]
    # Keep samples on open ground inside the meshed city; beyond its edge there are no buildings to block anything.
    samples = samples[open_ground[iy, ix] & city_mask(heights)[iy, ix]]
    return samples, heights, ground, origin, to_local


def city_mask(heights):
    """Cells with at least MIN_BUILDING_SHARE buildings in the surrounding ~120 m square."""
    return uniform_filter((heights > GROUND_MAX_M).astype(float), size=121) >= MIN_BUILDING_SHARE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roads", type=Path, default=SCENE_DIR / "munich_osm_roads.geojson")
    parser.add_argument("--masts", type=Path, default=SCENE_DIR / "munich_osm_masts.geojson")
    parser.add_argument("--transform", type=Path, default=SCENE_DIR / "munich_osm_roads_overlay.json")
    parser.add_argument("--spacing-m", type=float, default=5.0, help="Street sample spacing")
    parser.add_argument("--radius-m", type=float, default=300.0, help="Also report LoS share within this distance")
    parser.add_argument("--mast-heights", type=float, nargs="+", default=[3.0, 6.0, 10.0],
                        help="Mast heights above the roof to try (m)")
    parser.add_argument("--extra-bs", type=float, nargs=3, action="append", default=[[-48.0, -91.0, 25.0]],
                        metavar=("X", "Y", "H"), help="Hand-picked BS (local m, absolute height) scored alongside; "
                                                       "default includes the Marienplatz pick")
    args = parser.parse_args()

    samples, heights, ground, origin, to_local = street_samples(args.roads, args.transform, args.spacing_m)
    gy, gx = np.mgrid[-60:61, -60:61]
    disc = gx ** 2 + gy ** 2 <= 60 ** 2

    candidates = []
    for feature in json.loads(args.masts.read_text())["features"]:
        props, geometry = feature.get("properties", {}), feature.get("geometry") or {}
        if geometry.get("type") != "Point" or not is_phone_site(props):
            continue
        xy = to_local([geometry["coordinates"][:2]])[0]
        cx, cy = to_index(xy, origin)
        if not (60 <= cx < heights.shape[1] - 60 and 60 <= cy < heights.shape[0] - 60):
            continue
        share = float((heights[cy - 60:cy + 61, cx - 60:cx + 61] > GROUND_MAX_M)[disc].mean())
        if share < MIN_BUILDING_SHARE:
            print(f"skip {props.get('@id')} at ({xy[0]:.0f}, {xy[1]:.0f}): outside meshed city ({share:.0%} buildings within 60 m)")
            continue
        roof = float(heights[max(cy - 2, 0):cy + 3, max(cx - 2, 0):cx + 3].max())   # OSM nodes sit within a few m of the roof edge
        for mast in args.mast_heights:
            candidates.append({"osm_id": props.get("@id"), "xy_m": xy.round(1).tolist(), "roof_m": round(roof, 1),
                               "osm_height_tag": props.get("height"), "building_share_60m": round(share, 2),
                               "mast_m": mast, "bs_height_m": round(roof + mast, 1), "tags": props})

    for x, y, h in args.extra_bs:
        candidates.append({"osm_id": f"manual ({x:g}, {y:g})", "xy_m": [x, y], "roof_m": 0.0, "osm_height_tag": None,
                           "mast_m": h, "bs_height_m": h, "tags": {}})
    rows = []
    for k, cand in enumerate(candidates):
        bs = np.r_[cand["xy_m"], cand["bs_height_m"]]
        los = los_fraction_map(bs, samples, heights, origin)
        near = np.linalg.norm(samples - bs[:2], axis=1) <= args.radius_m
        cand.update({"id": k, "los": los, "los_share_all": float(los.mean()),
                     f"los_share_within_{args.radius_m:g}m": float(los[near].mean()) if near.any() else None,
                     f"n_street_samples_within_{args.radius_m:g}m": int(near.sum())})
        rows.append(cand)
        print(f"[{k}] {cand['osm_id']:>16s} at ({cand['xy_m'][0]:7.1f}, {cand['xy_m'][1]:7.1f})  roof {cand['roof_m']:4.1f} m + mast "
              f"{cand['mast_m']:g} m  LoS: all {los.mean():5.1%}, within {args.radius_m:g} m {los[near].mean() if near.any() else float('nan'):5.1%}")

    extent = (origin[0], origin[0] + heights.shape[1], origin[1], origin[1] + heights.shape[0])
    n_cols = len(args.mast_heights)
    n_rows = int(np.ceil(len(rows) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.5 * n_cols, 5.5 * n_rows), constrained_layout=True, squeeze=False)
    for ax in axes.ravel()[len(rows):]:
        ax.axis("off")
    for ax, cand in zip(axes.ravel(), rows):
        ax.imshow(np.where(heights > GROUND_MAX_M, 1.0, np.nan), extent=extent, origin="lower", cmap="Greys", vmin=0, vmax=2.5,
                  interpolation="nearest")
        ax.scatter(*samples[~cand["los"]].T, s=1.5, c="#ff7f0e", lw=0, label="street: NLoS")
        ax.scatter(*samples[cand["los"]].T, s=1.5, c="#1f77b4", lw=0, label="street: LoS")
        ax.scatter(*cand["xy_m"], marker="^", s=140, c="red", edgecolors="black", zorder=5)
        ax.add_patch(plt.Circle(cand["xy_m"], args.radius_m, fill=False, ls="--", lw=0.8, color="black"))
        near = cand[f"los_share_within_{args.radius_m:g}m"]
        ax.set_title(f"[{cand['id']}] {cand['osm_id']}: h = {cand['bs_height_m']:g} m (roof {cand['roof_m']:g} + {cand['mast_m']:g})\n"
                     f"LoS: {cand['los_share_all']:.0%} of streets, {near:.0%} within {args.radius_m:g} m", fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.tick_params(labelsize=7)
    axes.ravel()[0].legend(loc="lower left", fontsize=7, markerscale=6)
    fig.suptitle("OSM phone-mast sites as BS candidates: geometric LoS to surface streets (UE 1.5 m; buildings grey)")
    fig.savefig(SCENE_DIR / "munich_bs_candidates.png", dpi=130)
    plt.close(fig)

    summary = {"street_spacing_m": args.spacing_m, "n_street_samples": int(len(samples)), "radius_m": args.radius_m,
               "mast_heights_m": list(args.mast_heights), "min_building_share_60m": MIN_BUILDING_SHARE, "ue_height_m": UE_HEIGHT_M,
               "candidates": [{k: v for k, v in c.items() if k != "los"} for c in rows]}
    (SCENE_DIR / "munich_bs_candidates.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{len(samples)} street samples; saved munich_bs_candidates.png and .json in {SCENE_DIR}")


if __name__ == "__main__":
    main()
