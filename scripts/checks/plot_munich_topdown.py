"""Plot the packaged Sionna Munich mesh in its local metre coordinates.

Run from the repository root with ``python scripts/checks/plot_munich_topdown.py``.
This is a geometry projection, not a GPS map or a verified road network.
"""

import argparse
import importlib.util
import json
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "outputs/sionna/scene/munich_topdown_coordinates.png"
DEFAULT_LAYOUT = ROOT / "outputs/sionna/scene/munich_probe_layout.json"


def read_ply(path):
    """Read the vertex positions and polygon indices in Sionna's bundled PLYs."""
    with path.open("rb") as stream:
        header = []
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"Incomplete PLY header: {path}")
            header.append(line.decode("ascii").strip())
            if header[-1] == "end_header":
                break
        if "format binary_little_endian 1.0" not in header:
            raise ValueError(f"Unsupported PLY format: {path}")
        n_vertices = int(next(line.split()[-1] for line in header if line.startswith("element vertex ")))
        n_faces = int(next(line.split()[-1] for line in header if line.startswith("element face ")))
        vertex_start = header.index(next(line for line in header if line.startswith("element vertex ")))
        vertex_end = header.index(next(line for line in header if line.startswith("element face ")))
        vertex_fields = header[vertex_start + 1 : vertex_end]
        if vertex_fields[:3] != ["property float x", "property float y", "property float z"] or any(
            not field.startswith("property float ") for field in vertex_fields
        ):
            raise ValueError(f"Unsupported PLY vertex layout: {path}")
        if header[vertex_end + 1 : -1] != ["property list uchar int vertex_indices"]:
            raise ValueError(f"Unsupported PLY face layout: {path}")
        stride = 4 * len(vertex_fields)
        vertices = np.frombuffer(stream.read(n_vertices * stride), dtype="<f4").reshape(-1, len(vertex_fields))[:, :3].copy()
        faces = []
        for _ in range(n_faces):
            count_raw = stream.read(1)
            if len(count_raw) != 1:
                raise ValueError(f"Incomplete PLY face data: {path}")
            count = count_raw[0]
            data = stream.read(4 * count)
            if len(data) != 4 * count:
                raise ValueError(f"Incomplete PLY face data: {path}")
            faces.append(struct.unpack(f"<{count}i", data))
    return vertices, faces


def draw_layout(ax, layout_path):
    """Mark the BS and UE routes from a munich_overlay.py layout file."""
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    report_path = layout_path.with_name(layout_path.stem + "_report.json")
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else None
    bs = layout["bs_xy_m"]
    ax.scatter(*bs, marker="^", s=260, c="red", edgecolors="black", linewidths=1.2, zorder=6,
               label=f"BS ({layout['bs_height_m']:g} m high)")
    ax.annotate(f"BS ({bs[0]:g}, {bs[1]:g})", bs, xytext=(10, -14), textcoords="offset points",
                fontsize=10, weight="bold", color="darkred", zorder=7)
    for k, route in enumerate(layout["routes"]):
        points = np.asarray(route["points_xy_m"])
        ax.plot(*points.T, "-", color="#1f4e9c", lw=2.2, zorder=4)
        if report:
            probes = report["routes"][k]["probes"]
            xy = np.array([p["xy_m"] for p in probes])
            los = np.array([p["geometric_los"] for p in probes])
            ax.scatter(*xy[los].T, s=22, c="#1f77b4", edgecolors="white", linewidths=0.5, zorder=5,
                       label="probe: geometric LoS" if k == 0 else None)
            ax.scatter(*xy[~los].T, s=22, c="#ff7f0e", edgecolors="white", linewidths=0.5, zorder=5,
                       label="probe: geometric NLoS" if k == 0 else None)
        ax.annotate(route["name"], points[-1], xytext=(6, 6), textcoords="offset points",
                    fontsize=10, color="#1f4e9c", weight="bold", zorder=7,
                    bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 1})
    ax.legend(loc="upper right", fontsize=9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=None, help="Path to Munich's munich.xml")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT,
                        help="BS/route layout to mark (probe LoS colours come from <layout>_report.json if present)")
    parser.add_argument("--no-layout", action="store_true", help="Plot the bare mesh only")
    args = parser.parse_args()

    if args.scene is None:
        spec = importlib.util.find_spec("sionna")
        if spec is None or not spec.submodule_search_locations:
            parser.error("Sionna is not installed; pass --scene /path/to/munich.xml")
        args.scene = Path(next(iter(spec.submodule_search_locations))) / "rt/scenes/munich/munich.xml"
    scene = args.scene.resolve()
    tree = ET.parse(scene)
    mesh_paths = [scene.parent / item.attrib["value"] for item in tree.findall(".//shape/string[@name='filename']")]
    if not mesh_paths:
        raise ValueError(f"No mesh references in {scene}")

    polygons = []
    heights = []
    bounds = np.array([[np.inf, np.inf], [-np.inf, -np.inf]])
    for path in mesh_paths:
        vertices, faces = read_ply(path)
        bounds[0] = np.minimum(bounds[0], vertices[:, :2].min(axis=0))
        bounds[1] = np.maximum(bounds[1], vertices[:, :2].max(axis=0))
        for face in faces:
            points = vertices[list(face)]
            # Vertical walls collapse to lines from a bird's-eye view.
            xy = points[:, :2]
            area = abs(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - xy[:, 1] * np.roll(xy[:, 0], -1))) / 2
            if area < 1e-3:
                continue
            polygons.append(xy)
            heights.append(float(points[:, 2].mean()))

    # Draw higher surfaces last so roofs cover the footprint below them.
    order = np.argsort(heights)
    polygons = [polygons[i] for i in order]
    heights = np.asarray(heights)[order]
    fig, ax = plt.subplots(figsize=(15, 12), dpi=200, constrained_layout=True)
    norm = Normalize(vmin=0, vmax=max(30, float(np.percentile(heights, 99))))
    colors = plt.colormaps["YlOrBr"](norm(np.maximum(heights, 0)))
    colors[heights < 0.5] = (0.91, 0.92, 0.91, 1.0)
    ax.add_collection(PolyCollection(polygons, facecolors=colors, edgecolors="none", rasterized=True))
    if not args.no_layout and args.layout.exists():
        draw_layout(ax, args.layout)
    ax.set_xlim(bounds[0, 0], bounds[1, 0])
    ax.set_ylim(bounds[0, 1], bounds[1, 1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(np.arange(np.ceil(bounds[0, 0] / 100) * 100, bounds[1, 0] + 1, 100))
    ax.set_yticks(np.arange(np.ceil(bounds[0, 1] / 100) * 100, bounds[1, 1] + 1, 100))
    ax.grid(color="steelblue", alpha=0.28, linewidth=0.6)
    ax.set_axisbelow(False)
    ax.set_xlabel("Sionna local x (m)")
    ax.set_ylabel("Sionna local y (m)")
    ax.set_title("Sionna Munich — bird's-eye mesh projection\nLocal metre coordinates; blank space is not a verified road")
    ax.text(0.01, 0.01, f"{len(mesh_paths):,} meshes • {len(polygons):,} visible polygons",
            transform=ax.transAxes, fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Matplotlib's image includes margins and labels. Save the exact axes pixel
    # rectangle so browser clicks map to the same coordinates as this plot.
    # Freeze the layout first, otherwise savefig re-runs it and the axes move.
    fig.canvas.draw()
    fig.set_layout_engine("none")
    fig.savefig(args.output, dpi=200)
    box = ax.get_window_extent()
    width_px, height_px = fig.canvas.get_width_height()
    view = {
        "x_min": float(bounds[0, 0]), "x_max": float(bounds[1, 0]),
        "y_min": float(bounds[0, 1]), "y_max": float(bounds[1, 1]),
        "left_px": float(box.x0), "right_px": float(box.x1),
        "top_px": float(height_px - box.y1), "bottom_px": float(height_px - box.y0),
    }
    args.output.with_suffix(".view.json").write_text(json.dumps(view, indent=2) + "\n", encoding="utf-8")
    html = """<!doctype html>
<html lang="en"><meta charset="utf-8"><title>Sionna Munich coordinate picker</title>
<style>
body { font: 16px system-ui, sans-serif; max-width: 1300px; margin: 1rem auto; padding: 0 1rem; color: #1f2937; }
.map { position: relative; width: 100%; cursor: crosshair; }
.map img { display: block; width: 100%; }
.marker { position: absolute; transform: translate(-50%,-50%); border: 2px solid white; border-radius: 50%; width: 14px; height: 14px; pointer-events: none; box-shadow: 0 0 3px #222; }
.bs { background: #d02b25; }.ue { background: #126bc5; }
label, button { margin-right: 1rem; } textarea { width: 100%; height: 9rem; margin-top: .5rem; }
</style>
<h1>Sionna Munich coordinate picker</h1>
<p>Coordinates are local metres, not GPS. Click inside the plotted axes. Yellow/orange show higher mesh surfaces; open space is not a verified road.</p>
<label>Click action: <select id="mode"><option value="inspect">Read coordinate</option><option value="bs">Set BS</option><option value="ue">Add UE point</option></select></label>
<button id="clear">Clear markers</button><strong id="status">Click the map to read x and y.</strong>
<div class="map" id="map"><img id="image" src="IMAGE_NAME" alt="Munich mesh with metre-coordinate axes"></div>
<p>For a route, add UE points in travel order. Use z = 1.5 m for UE; choose and validate the BS height separately. Markers are tentative until checked in Sionna.</p>
<textarea id="selection" readonly aria-label="Selected positions as JSON"></textarea>
<script>
const view = VIEW_JSON;
const image = document.getElementById('image');
const map = document.getElementById('map');
const output = document.getElementById('selection');
let bs = null, ue = [];
function refresh() { output.value = JSON.stringify({bs_xy_m: bs, ue_route_xy_m: ue}, null, 2); }
function marker(px, py, kind) {
  const dot = document.createElement('span'); dot.className = 'marker ' + kind;
  dot.style.left = (100 * px / image.naturalWidth) + '%';
  dot.style.top = (100 * py / image.naturalHeight) + '%'; map.appendChild(dot);
}
image.addEventListener('click', event => {
  const rect = image.getBoundingClientRect();
  const px = (event.clientX - rect.left) * image.naturalWidth / rect.width;
  const py = (event.clientY - rect.top) * image.naturalHeight / rect.height;
  if (px < view.left_px || px > view.right_px || py < view.top_px || py > view.bottom_px) {
    document.getElementById('status').textContent = 'Click inside the coordinate axes.'; return;
  }
  const x = view.x_min + (px - view.left_px) / (view.right_px - view.left_px) * (view.x_max - view.x_min);
  const y = view.y_max - (py - view.top_px) / (view.bottom_px - view.top_px) * (view.y_max - view.y_min);
  const xy = [Number(x.toFixed(1)), Number(y.toFixed(1))];
  document.getElementById('status').textContent = `x = ${xy[0]} m, y = ${xy[1]} m`;
  const mode = document.getElementById('mode').value;
  if (mode === 'bs') { document.querySelectorAll('.marker.bs').forEach(e => e.remove()); bs = xy; marker(px, py, 'bs'); }
  if (mode === 'ue') { ue.push(xy); marker(px, py, 'ue'); }
  refresh();
});
document.getElementById('clear').addEventListener('click', () => {
  bs = null; ue = []; document.querySelectorAll('.marker').forEach(e => e.remove()); refresh();
});
refresh();
</script></html>
""".replace("IMAGE_NAME", args.output.name).replace("VIEW_JSON", json.dumps(view))
    html_path = args.output.with_suffix(".html")
    html_path.write_text(html, encoding="utf-8")
    plt.close(fig)
    print(f"Saved {args.output} and {html_path}")
    print(f"x: {bounds[0, 0]:.1f} to {bounds[1, 0]:.1f} m; y: {bounds[0, 1]:.1f} to {bounds[1, 1]:.1f} m")


if __name__ == "__main__":
    main()
