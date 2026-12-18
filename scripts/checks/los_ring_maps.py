"""Street LoS / NLoS maps with distance rings: Munich BS #2 and a San Francisco site.

Munich: OSM surface-street samples (as munich_bs_search.py) seen from search
pick #2 at 25 m. San Francisco has no road meshes or OSM alignment, so streets
are approximated by the medial axis of the open ground (gaps >= --min-width-m),
thinned to one sample per --spacing-m block, keeping only samples with a straight
free run of --min-run-m through them (drops backyards inside blocks). Its terrain is hilly, so the BS is
--bs-agl-m above local ground, UEs are 1.5 m above local ground, and LoS is
checked against terrain + buildings. The SF site is the best of a coarse grid
search (street LoS share within the outer ring), unless --sf-bs is given.
Geometry only: no trees, vehicles or materials.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, maximum_filter, minimum_filter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.checks.compare_sionna_scenes import BUILDING_MIN_M, rasterise_by_mesh, scene_xml
from scripts.checks.munich_bs_candidates import los_fraction_map, street_samples
from scripts.checks.munich_overlay import GROUND_MAX_M, UE_HEIGHT_M, to_index

SCENE_DIR = ROOT / "outputs/sionna/scene"


def los_with_terrain(bs_xyz, ue_xy, surface, ground, origin, step_m=1.5, chunk=512):
    """Geometric LoS over terrain: UE 1.5 m above local ground, blocked where terrain/roof is above the line."""
    out = np.zeros(len(ue_xy), dtype=bool)
    for start in range(0, len(ue_xy), chunk):
        xy = ue_xy[start:start + chunk]
        ix, iy = to_index(xy, origin).T
        ue = np.c_[xy, ground[iy, ix] + UE_HEIGHT_M]
        n_steps = max(2, int(np.linalg.norm(ue[:, :2] - bs_xyz[:2], axis=1).max() / step_m))
        t = np.linspace(0, 1, n_steps)[1:-1]
        line = bs_xyz[None, None] + t[None, :, None] * (ue - bs_xyz)[:, None]
        lx, ly = to_index(line[..., :2], origin).transpose(2, 0, 1)
        inside = (lx >= 0) & (ly >= 0) & (lx < surface.shape[1]) & (ly < surface.shape[0])
        top = np.full(lx.shape, -np.inf)
        top[inside] = surface[ly[inside], lx[inside]]
        out[start:start + len(xy)] = np.all(top <= line[..., 2], axis=1)
    return out


def sf_scene(min_width_m, spacing_m, run_m):
    heights, origin, ground = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)
    building = heights > BUILDING_MIN_M
    city = binary_fill_holes(minimum_filter(maximum_filter(building, size=61), size=61))
    clearance = distance_transform_edt(~building)
    ridge = city & ~building & (clearance >= min_width_m / 2) & (clearance >= maximum_filter(clearance, size=3))
    iy, ix = np.nonzero(ridge)
    xy = np.c_[ix, iy] + origin + 0.5
    _, keep = np.unique(np.floor(xy / spacing_m).astype(int), axis=0, return_index=True)
    xy = xy[np.sort(keep)]
    # Backyards inside blocks are also wide open gaps; a street has a long straight free run through it.
    angles = np.arange(0, np.pi, np.pi / 8)
    steps = np.arange(1, run_m / 2 + 1)
    longest = np.zeros(len(xy))
    for a in angles:
        total = 0
        for sign in (1, -1):
            pts = xy[:, None] + sign * steps[None, :, None] * np.array([np.cos(a), np.sin(a)])
            px, py = to_index(pts, origin).transpose(2, 0, 1)
            inside = (px >= 0) & (py >= 0) & (px < heights.shape[1]) & (py < heights.shape[0])
            blocked = ~inside
            blocked[inside] = building[py[inside], px[inside]]
            total = total + np.where(blocked.any(axis=1), blocked.argmax(axis=1), len(steps))
        longest = np.maximum(longest, total)
    return xy[longest >= run_m], heights, ground, origin, city


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--munich-bs", type=float, nargs=3, default=[229.0, 156.0, 25.0], metavar=("X", "Y", "Z"))
    parser.add_argument("--sf-bs", type=float, nargs=2, default=None, metavar=("X", "Y"), help="Skip the SF search")
    parser.add_argument("--bs-agl-m", type=float, default=25.0, help="SF BS height above local ground")
    parser.add_argument("--rings-m", type=float, nargs="+", default=[200.0, 250.0])
    parser.add_argument("--spacing-m", type=float, default=5.0)
    parser.add_argument("--min-width-m", type=float, default=6.0, help="SF: narrowest open gap counted as a street")
    parser.add_argument("--min-run-m", type=float, default=80.0,
                        help="SF: a street sample needs this long a straight free line through it (drops backyards)")
    parser.add_argument("--grid-m", type=float, default=40.0)
    args = parser.parse_args()
    rings = sorted(args.rings_m)
    outer = rings[-1]

    # Munich: OSM streets, BS #2.
    m_samples, m_heights, _, m_origin, _ = street_samples(SCENE_DIR / "munich_osm_roads.geojson",
                                                          SCENE_DIR / "munich_osm_roads_overlay.json", args.spacing_m)
    m_bs = np.asarray(args.munich_bs, dtype=float)
    m_los = los_fraction_map(m_bs, m_samples, m_heights, m_origin, step_m=1.0)

    # San Francisco: medial-axis streets over terrain.
    s_samples, s_heights, s_ground, s_origin, s_city = sf_scene(args.min_width_m, args.spacing_m, args.min_run_m)
    surface = s_ground + s_heights

    def sf_bs(xy):
        cx, cy = to_index(xy, s_origin)
        return np.r_[xy, s_ground[cy, cx] + args.bs_agl_m]

    def roof_at(xy):
        cx, cy = to_index(xy, s_origin)
        return float(s_heights[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2].max())

    search = None
    if args.sf_bs is None:
        rng = np.random.default_rng(0)
        angle, radius = rng.uniform(0, 2 * np.pi, 400), outer * np.sqrt(rng.uniform(0, 1, 400))
        disc = np.stack((radius * np.cos(angle), radius * np.sin(angle)), axis=1)
        scores = {}
        x0, y0 = s_origin
        for y in np.arange(y0 + 40, y0 + s_heights.shape[0] - 40, args.grid_m):
            for x in np.arange(x0 + 40, x0 + s_heights.shape[1] - 40, args.grid_m):
                xy = np.array([x, y])
                cx, cy = to_index(xy, s_origin)
                if not s_city[cy, cx] or roof_at(xy) > args.bs_agl_m - 3:
                    continue
                px, py = to_index(xy + disc, s_origin).T
                ok = (px >= 0) & (py >= 0) & (px < s_heights.shape[1]) & (py < s_heights.shape[0])
                if not ok.all() or s_city[py, px].mean() < 0.8:
                    continue
                near = np.linalg.norm(s_samples - xy, axis=1) <= outer
                scores[(x, y)] = float(los_with_terrain(sf_bs(xy), s_samples[near], surface, s_ground, s_origin).mean())
        values = np.array(list(scores.values()))
        best = max(scores, key=scores.get)
        search = {"n_sites": len(scores), "best_xy_m": [float(best[0]), float(best[1])],
                  "best_los_share": scores[best], "median_site_los_share": float(np.median(values)),
                  "p90_site_los_share": float(np.percentile(values, 90))}
        print(f"SF search: {len(scores)} sites, LoS within {outer:g} m best {scores[best]:.1%} at {best}, "
              f"median site {np.median(values):.1%}, p90 {np.percentile(values, 90):.1%}")
        s_xy = np.array(best)
    else:
        s_xy = np.asarray(args.sf_bs, dtype=float)
    s_bs = sf_bs(s_xy)
    s_los = los_with_terrain(s_bs, s_samples, surface, s_ground, s_origin)

    summary = {"rings_m": rings, "street_spacing_m": args.spacing_m, "ue_height_agl_m": UE_HEIGHT_M, "sites": {}}
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), constrained_layout=True)
    panels = (("munich", "Munich, BS #2", m_bs, m_bs[2], m_samples, m_los, m_heights > GROUND_MAX_M, m_origin,
               "OSM surface streets"),
              ("san_francisco", "San Francisco, best grid site", s_bs, args.bs_agl_m, s_samples, s_los,
               s_heights > BUILDING_MIN_M, s_origin, f"open-ground medial axis (gaps ≥ {args.min_width_m:g} m, straight run ≥ {args.min_run_m:g} m)"))
    for ax, (key, name, bs, agl, samples, los, building, origin, source) in zip(axes, panels):
        distance = np.linalg.norm(samples - bs[:2], axis=1)
        row = {"bs_xyz_m": bs.round(1).tolist(), "bs_height_above_ground_m": float(agl), "street_source": source}
        lines = []
        for r in rings:
            near = distance <= r
            row[f"within_{r:g}m"] = {"n": int(near.sum()), "los_share": float(los[near].mean())}
            lines.append(f"≤ {r:g} m: {los[near].mean():.0%} LoS (n={int(near.sum())})")
        summary["sites"][key] = row
        print(f"{name} at ({bs[0]:.0f}, {bs[1]:.0f}, {bs[2]:.1f}): " + "; ".join(lines))
        extent = (origin[0], origin[0] + building.shape[1], origin[1], origin[1] + building.shape[0])
        ax.imshow(np.where(building, 1.0, np.nan), extent=extent, origin="lower", cmap="Greys", vmin=0, vmax=2.5,
                  interpolation="nearest")
        show = distance <= outer + 60
        ax.scatter(*samples[show & ~los].T, s=4, c="#ff7f0e", lw=0, label="street: NLoS")
        ax.scatter(*samples[show & los].T, s=4, c="#1f77b4", lw=0, label="street: LoS")
        ax.scatter(*bs[:2], marker="^", s=180, c="red", edgecolors="black", zorder=5)
        for r, ls in zip(rings, (":", "--", "-.", "-")):
            ax.add_patch(plt.Circle(bs[:2], r, fill=False, ls=ls, lw=1.2, color="black", label=f"{r:g} m"))
        ax.set_xlim(bs[0] - outer - 50, bs[0] + outer + 50)
        ax.set_ylim(bs[1] - outer - 50, bs[1] + outer + 50)
        ax.set_aspect("equal")
        ax.set_title(f"{name} ({bs[0]:.0f}, {bs[1]:.0f}), {agl:g} m above ground\n" + ";  ".join(lines)
                     + f"\nstreets: {source}", fontsize=10)
        ax.legend(loc="lower left", fontsize=8, markerscale=3)
        ax.tick_params(labelsize=7)
    if search:
        summary["sf_search"] = search
    fig.suptitle("Geometric street LoS (UE 1.5 m above ground; buildings grey; same scale)")
    stem = SCENE_DIR / "los_ring_maps"
    fig.savefig(f"{stem}.png", dpi=130)
    plt.close(fig)
    Path(f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {stem}.png and .json")


if __name__ == "__main__":
    main()
