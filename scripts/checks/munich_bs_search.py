"""Search for a fabricated BS site in Sionna Munich that maximises street LoS.

The BS has a fixed absolute height (default 25 m, the 3GPP UMa value) and may
sit on open ground or on a roof at least --clearance-m below it. Every grid
point inside the meshed city whose --radius-m disc is mostly meshed city is
scored by the share of surface-street samples within that radius with
geometric LoS (see munich_bs_candidates.py). A coarse grid is refined around
the best sites. Geometry only: no trees, vehicles or materials.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.checks.munich_bs_candidates import city_mask, los_fraction_map, street_samples
from scripts.checks.munich_overlay import GROUND_MAX_M, to_index

SCENE_DIR = ROOT / "outputs/sionna/scene"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roads", type=Path, default=SCENE_DIR / "munich_osm_roads.geojson")
    parser.add_argument("--transform", type=Path, default=SCENE_DIR / "munich_osm_roads_overlay.json")
    parser.add_argument("--height-m", type=float, default=25.0, help="Absolute BS height")
    parser.add_argument("--clearance-m", type=float, default=3.0, help="Minimum height above the roof under the BS")
    parser.add_argument("--radius-m", type=float, default=300.0)
    parser.add_argument("--min-city-share", type=float, default=0.8,
                        help="Share of the radius disc that must be meshed city (keeps sites off the scene edge)")
    parser.add_argument("--grid-m", type=float, default=40.0)
    parser.add_argument("--refine-top", type=int, default=8)
    parser.add_argument("--spacing-m", type=float, default=5.0, help="Street sample spacing")
    parser.add_argument("--roof-only", action="store_true", help="Only sites on a roof (not open ground)")
    parser.add_argument("--around", type=float, nargs=3, default=None, metavar=("X", "Y", "R"),
                        help="Only search within R m of (X, Y), e.g. to move a ground site onto a nearby roof")
    parser.add_argument("--reference", type=float, nargs=2, default=[-48.0, -91.0], help="Reference site (default: Marienplatz)")
    args = parser.parse_args()

    samples, heights, _, origin, _ = street_samples(args.roads, args.transform, args.spacing_m)
    city = city_mask(heights)
    rng = np.random.default_rng(0)
    angle, radius = rng.uniform(0, 2 * np.pi, 400), args.radius_m * np.sqrt(rng.uniform(0, 1, 400))
    disc_probe = np.stack((radius * np.cos(angle), radius * np.sin(angle)), axis=1)

    def roof_at(xy):
        cx, cy = to_index(xy, origin)
        return float(heights[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2].max())

    def eligible(xy):
        cx, cy = to_index(xy, origin)
        if not (0 <= cx < heights.shape[1] and 0 <= cy < heights.shape[0]) or not city[cy, cx]:
            return False
        if roof_at(xy) > args.height_m - args.clearance_m:
            return False
        if args.roof_only and roof_at(xy) <= GROUND_MAX_M:
            return False
        if args.around and np.hypot(*(xy - args.around[:2])) > args.around[2]:
            return False
        px, py = to_index(xy + disc_probe, origin).T
        ok = (px >= 0) & (py >= 0) & (px < heights.shape[1]) & (py < heights.shape[0])
        return ok.all() and city[py, px].mean() >= args.min_city_share

    def score(xy):
        near = np.linalg.norm(samples - xy, axis=1) <= args.radius_m
        los = los_fraction_map(np.r_[xy, args.height_m], samples[near], heights, origin, step_m=1.5)
        return float(los.mean()), int(near.sum())

    x0, y0 = origin
    xs = np.arange(x0, x0 + heights.shape[1], args.grid_m)
    ys = np.arange(y0, y0 + heights.shape[0], args.grid_m)
    coarse = {}
    grid = np.full((len(ys), len(xs)), np.nan)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            xy = np.array([x, y])
            if eligible(xy):
                grid[j, i] = coarse[(x, y)] = score(xy)[0]
    print(f"coarse: {len(coarse)} eligible sites on a {args.grid_m:g} m grid; best {max(coarse.values()):.1%}")

    results = dict(coarse)
    for (x, y), _ in sorted(coarse.items(), key=lambda item: -item[1])[:args.refine_top]:
        for dx in np.arange(-30, 31, 10):
            for dy in np.arange(-30, 31, 10):
                xy = np.array([x + dx, y + dy])
                if (xy[0], xy[1]) not in results and eligible(xy):
                    results[(xy[0], xy[1])] = score(xy)[0]

    # Best sites at least 100 m apart, so the list shows distinct options.
    picks = []
    for (x, y), value in sorted(results.items(), key=lambda item: -item[1]):
        if all(np.hypot(x - p["xy_m"][0], y - p["xy_m"][1]) >= 100 for p in picks):
            xy = np.array([x, y])
            share, n = score(xy)
            picks.append({"rank": len(picks) + 1, "xy_m": [round(float(x), 1), round(float(y), 1)], "roof_m": round(roof_at(xy), 1),
                          "on_roof": roof_at(xy) > GROUND_MAX_M, "bs_height_m": args.height_m,
                          f"los_share_within_{args.radius_m:g}m": share, f"n_street_samples_within_{args.radius_m:g}m": n})
        if len(picks) == 5:
            break
    reference = np.asarray(args.reference)
    ref_share, ref_n = score(reference)
    for p in picks:
        print(f"#{p['rank']} ({p['xy_m'][0]:7.1f}, {p['xy_m'][1]:7.1f})  roof {p['roof_m']:4.1f} m  "
              f"LoS within {args.radius_m:g} m {p[f'los_share_within_{args.radius_m:g}m']:5.1%}")
    print(f"reference ({reference[0]:g}, {reference[1]:g}): {ref_share:5.1%}")

    # Figure: score heat map + LoS maps of the top 3 and the reference.
    extent = (x0, x0 + heights.shape[1], y0, y0 + heights.shape[0])
    building = np.where(heights > GROUND_MAX_M, 1.0, np.nan)
    shown = [(f"#{p['rank']}", np.array(p["xy_m"])) for p in picks[:3]] + [(f"reference", reference)]
    fig, axes = plt.subplots(1, 1 + len(shown), figsize=(6 * (1 + len(shown)), 5.6), constrained_layout=True)
    ax = axes[0]
    ax.imshow(building, extent=extent, origin="lower", cmap="Greys", vmin=0, vmax=2.5, interpolation="nearest")
    im = ax.imshow(grid * 100, extent=(xs[0] - args.grid_m / 2, xs[-1] + args.grid_m / 2, ys[0] - args.grid_m / 2,
                                       ys[-1] + args.grid_m / 2), origin="lower", cmap="viridis", alpha=0.75)
    fig.colorbar(im, ax=ax, shrink=0.7, label=f"street LoS within {args.radius_m:g} m (%)")
    for name, xy in shown:
        ax.scatter(*xy, marker="^", s=90, c="red", edgecolors="black", zorder=5)
        ax.annotate(name.split()[0], xy, xytext=(5, 5), textcoords="offset points", fontsize=8, color="darkred")
    ax.set_title(f"{args.height_m:g} m BS on a {args.grid_m:g} m grid\n(blank = ineligible: tall roof or near scene edge)",
                 fontsize=10)
    for ax, (name, xy) in zip(axes[1:], shown):
        near = np.linalg.norm(samples - xy, axis=1) <= args.radius_m
        los = los_fraction_map(np.r_[xy, args.height_m], samples, heights, origin, step_m=1.5)
        ax.imshow(building, extent=extent, origin="lower", cmap="Greys", vmin=0, vmax=2.5, interpolation="nearest")
        ax.scatter(*samples[~los].T, s=1.5, c="#ff7f0e", lw=0, label="street: NLoS")
        ax.scatter(*samples[los].T, s=1.5, c="#1f77b4", lw=0, label="street: LoS")
        ax.scatter(*xy, marker="^", s=140, c="red", edgecolors="black", zorder=5)
        ax.add_patch(plt.Circle(xy, args.radius_m, fill=False, ls="--", lw=0.8, color="black"))
        ax.set_title(f"{name} ({xy[0]:.0f}, {xy[1]:.0f}), roof {roof_at(xy):.0f} m\n"
                     f"LoS within {args.radius_m:g} m: {los[near].mean():.0%}", fontsize=10)
    axes[1].legend(loc="lower left", fontsize=7, markerscale=6)
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.tick_params(labelsize=7)
    stem = SCENE_DIR / (f"munich_bs_search_h{args.height_m:g}" + ("_roof" if args.roof_only else "")
                        + (f"_around{args.around[0]:g}_{args.around[1]:g}" if args.around else ""))
    fig.savefig(f"{stem}.png", dpi=120)
    plt.close(fig)
    summary = {"height_m": args.height_m, "roof_only": args.roof_only, "around": args.around, "clearance_m": args.clearance_m, "radius_m": args.radius_m,
               "min_city_share": args.min_city_share, "grid_m": args.grid_m, "n_eligible_coarse": len(coarse),
               "n_scored": len(results), "street_spacing_m": args.spacing_m, "picks": picks,
               "reference": {"xy_m": reference.tolist(), f"los_share_within_{args.radius_m:g}m": ref_share,
                             f"n_street_samples_within_{args.radius_m:g}m": ref_n}}
    Path(f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {stem}.png and .json")


if __name__ == "__main__":
    main()
