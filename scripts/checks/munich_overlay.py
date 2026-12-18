"""Overlay a candidate BS and UE route on the packaged Sionna Munich scene.

Rasterises the Munich meshes at 1 m: building roof heights, open ground
("likely road/square": ground with no building above it) and each open cell's
clearance to the nearest building. The BS and routes come from a small JSON
layout file. Every probe point is checked for being on open ground, its
clearance, and geometric LoS to the BS (3D straight line against roof
heights). This is a geometry check only: no trees, vehicles or materials, and
open ground is not a verified road network.

Run from the repository root; writes PNGs and a JSON report next to the layout.
"""

import argparse
import importlib.util
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.checks.plot_munich_topdown import read_ply

SCENE_DIR = ROOT / "outputs/sionna/scene"
DEFAULT_LAYOUT = SCENE_DIR / "munich_probe_layout.json"
CELL_M = 1.0
GROUND_MAX_M = 0.5     # mesh surfaces at or below this height count as ground
UE_HEIGHT_M = 1.5


def munich_xml():
    spec = importlib.util.find_spec("sionna")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("Sionna is not installed")
    return Path(next(iter(spec.submodule_search_locations))) / "rt/scenes/munich/munich.xml"


def rasterise(scene):
    """Return roof-height raster, ground mask and the raster origin (x_min, y_min)."""
    tree = ET.parse(scene)
    paths = [scene.parent / item.attrib["value"] for item in tree.findall(".//shape/string[@name='filename']")]
    polygons = []
    for path in paths:
        vertices, faces = read_ply(path)
        for face in faces:
            points = vertices[list(face)]
            xy = points[:, :2]
            area = abs(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - xy[:, 1] * np.roll(xy[:, 0], -1))) / 2
            if area >= 1e-3:          # vertical walls vanish from above
                polygons.append((xy, float(points[:, 2].max())))
    all_xy = np.concatenate([xy for xy, _ in polygons])
    origin = np.floor(all_xy.min(axis=0)) - 5
    size = (np.ceil((all_xy.max(axis=0) - origin) / CELL_M) + 5).astype(int)
    heights = Image.new("F", tuple(size), 0.0)
    ground = Image.new("1", tuple(size), 0)
    draw_h, draw_g = ImageDraw.Draw(heights), ImageDraw.Draw(ground)
    # Higher surfaces last so a roof overwrites anything below it.
    for xy, top in sorted(polygons, key=lambda item: item[1]):
        pixels = [tuple(p) for p in (xy - origin) / CELL_M]
        if top <= GROUND_MAX_M:
            draw_g.polygon(pixels, fill=1)
        else:
            draw_h.polygon(pixels, fill=top)
    # PIL rows are y; keep row index = y so raster[iy, ix] matches (x, y).
    return np.asarray(heights), np.asarray(ground, dtype=bool), origin


def to_index(xy, origin):
    return np.floor((np.asarray(xy) - origin) / CELL_M).astype(int)


def sample_route(points, spacing_m):
    """Evenly spaced points along a polyline, including both ends."""
    points = np.asarray(points, dtype=float)
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    distance = np.r_[0, np.cumsum(seg)]
    targets = np.arange(0, distance[-1] + 1e-9, spacing_m)
    return np.stack([np.interp(targets, distance, points[:, k]) for k in range(2)], axis=1), targets


def geometric_los(bs_xyz, ue_xy, heights, origin, step_m=0.5):
    """True if the straight BS-UE line clears every roof along the way."""
    ue = np.r_[ue_xy, UE_HEIGHT_M]
    length = np.linalg.norm(ue[:2] - bs_xyz[:2])
    t = np.linspace(0, 1, max(2, int(length / step_m)))[1:-1]
    line = bs_xyz[None] + t[:, None] * (ue - bs_xyz)[None]
    ix, iy = to_index(line[:, :2], origin).T
    inside = (ix >= 0) & (iy >= 0) & (ix < heights.shape[1]) & (iy < heights.shape[0])
    roof = np.zeros(len(t))
    roof[inside] = heights[iy[inside], ix[inside]]
    return bool(np.all(roof <= line[:, 2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT)
    parser.add_argument("--scene", type=Path, default=None, help="Path to munich.xml (default: Sionna's bundled copy)")
    args = parser.parse_args()
    layout = json.loads(args.layout.read_text())
    heights, ground, origin = rasterise((args.scene or munich_xml()).resolve())
    open_ground = ground & (heights <= GROUND_MAX_M)
    clearance = distance_transform_edt(open_ground) * CELL_M

    bs_xy = np.asarray(layout["bs_xy_m"], dtype=float)
    bs_cell = to_index(bs_xy, origin)
    roof_at_bs = float(heights[bs_cell[1], bs_cell[0]])
    bs_xyz = np.r_[bs_xy, layout["bs_height_m"]]
    if layout["bs_height_m"] <= roof_at_bs:
        raise SystemExit(f"BS height {layout['bs_height_m']} m is inside a {roof_at_bs:.1f} m building")

    report = {"layout": str(args.layout), "bs_xyz_m": bs_xyz.tolist(), "roof_under_bs_m": roof_at_bs, "routes": []}
    probes_all = []
    for route in layout["routes"]:
        probes, along = sample_route(route["points_xy_m"], layout["probe_spacing_m"])
        ix, iy = to_index(probes, origin).T
        on_open = open_ground[iy, ix]
        rows = []
        for k, (xy, s) in enumerate(zip(probes, along)):
            rows.append({
                "index": k, "along_m": float(s), "xy_m": [float(xy[0]), float(xy[1])],
                "on_open_ground": bool(on_open[k]), "clearance_m": float(clearance[iy[k], ix[k]]),
                "geometric_los": geometric_los(bs_xyz, xy, heights, origin),
                "distance_to_bs_m": float(np.linalg.norm(xy - bs_xy)),
            })
        report["routes"].append({"name": route["name"], "n_probes": len(rows),
                                 "n_los": sum(r["geometric_los"] for r in rows),
                                 "n_off_open_ground": sum(not r["on_open_ground"] for r in rows), "probes": rows})
        probes_all.append((route["name"], probes, rows))

    # Map: building heights, open ground shaded by clearance, BS and routes.
    extent = (origin[0], origin[0] + heights.shape[1] * CELL_M, origin[1], origin[1] + heights.shape[0] * CELL_M)
    base = np.zeros(heights.shape, dtype=np.int8)                      # 0 = outside scene
    base[open_ground] = 1                                              # open, narrow (< 3 m clearance)
    base[open_ground & (clearance >= 3)] = 2                           # open, likely road/square
    base[heights > GROUND_MAX_M] = 3                                   # building
    colours = ListedColormap(["#ffffff", "#d9e6d3", "#9fc59a", "#b9b2a6"])

    def draw(ax, view=None):
        ax.imshow(base, extent=extent, origin="lower", cmap=colours, vmin=0, vmax=3, interpolation="nearest")
        ax.scatter(*bs_xy, marker="^", s=160, c="red", edgecolors="black", zorder=6)
        for name, probes, rows in probes_all:
            ax.plot(*probes.T, "-", color="#1f4e9c", lw=1.2, zorder=4)
            los = np.array([r["geometric_los"] for r in rows])
            bad = ~np.array([r["on_open_ground"] for r in rows])
            ax.scatter(*probes[los].T, s=26, c="#1f77b4", edgecolors="white", lw=0.5, zorder=5)
            ax.scatter(*probes[~los].T, s=26, c="#ff7f0e", edgecolors="white", lw=0.5, zorder=5)
            if bad.any():
                ax.scatter(*probes[bad].T, s=60, marker="x", c="black", zorder=7)
            ax.annotate(name, probes[0], xytext=(5, 5), textcoords="offset points", fontsize=8, color="#1f4e9c")
        if view:
            ax.set_xlim(view[0], view[1])
            ax.set_ylim(view[2], view[3])
        ax.set_aspect("equal")
        ax.set_xlabel("Sionna local x (m)")
        ax.set_ylabel("Sionna local y (m)")

    handles = [
        Patch(color=colours(3), label="building (any height)"),
        Patch(color=colours(2), label="open ground, ≥ 3 m from buildings (likely road/square)"),
        Patch(color=colours(1), label="open ground, < 3 m from buildings"),
        Line2D([], [], marker="^", ls="", markerfacecolor="red", markeredgecolor="black", markersize=10,
               label=f"BS ({layout['bs_height_m']:g} m high)"),
        Line2D([], [], marker="o", ls="", color="#1f77b4", label="probe: geometric LoS"),
        Line2D([], [], marker="o", ls="", color="#ff7f0e", label="probe: geometric NLoS"),
        Line2D([], [], marker="x", ls="", color="black", label="probe not on open ground"),
    ]
    stem = args.layout.with_suffix("")
    fig, ax = plt.subplots(figsize=(14, 11), constrained_layout=True)
    draw(ax)
    ax.legend(handles=handles, loc="lower left", fontsize=8)
    ax.set_title("Sionna Munich: open ground, BS and probe route (geometry only; not a verified road network)")
    fig.savefig(f"{stem}_full.png", dpi=150)
    plt.close(fig)

    all_xy = np.concatenate([p for _, p, _ in probes_all] + [bs_xy[None]])
    pad = 40
    view = (all_xy[:, 0].min() - pad, all_xy[:, 0].max() + pad, all_xy[:, 1].min() - pad, all_xy[:, 1].max() + pad)
    fig, ax = plt.subplots(figsize=(12, 10), constrained_layout=True)
    draw(ax, view)
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    for name, probes, rows in probes_all:
        for r in rows[:: max(1, len(rows) // 10)]:
            ax.annotate(str(r["index"]), r["xy_m"], xytext=(3, -9), textcoords="offset points", fontsize=7)
    ax.set_title("Zoom: BS and probe routes (numbers = probe index)")
    fig.savefig(f"{stem}_zoom.png", dpi=150)
    plt.close(fig)

    Path(f"{stem}_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"BS {bs_xyz.tolist()} (roof below: {roof_at_bs:.1f} m)")
    for r in report["routes"]:
        print(f"{r['name']}: {r['n_probes']} probes, {r['n_los']} geometric LoS, {r['n_off_open_ground']} off open ground")
    print(f"Saved {stem}_full.png, {stem}_zoom.png and {stem}_report.json")


if __name__ == "__main__":
    main()
