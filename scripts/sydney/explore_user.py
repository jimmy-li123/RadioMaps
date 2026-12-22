"""Interactive explorer: one random Sydney test user moving in a straight line.

Shows the user's true path, noisy reports, predicted and true later positions
on the Sydney map, and each method's rate against the perfect-CSI optimum at
the snapped ground-truth point (as in evaluate_estimated_velocity_sydney.py).
Map cells are LoS, NLoS, or gray where the dataset has no receiver point
(buildings, blocked points or outside the grid).

Controls: "Random user", "New noise", "Reset view", sliders for speed,
horizon T and GPS error, and the mouse wheel to zoom the map around the
cursor (the toolbar zoom/pan also works and is kept between redraws).
Run with no arguments for the window; --save PATH writes one PNG instead.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "sydney-mpl-cache"))

import matplotlib
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from models.radio_map import RadioMapNet
from scripts.sydney.evaluate_static_baselines import geometry_beams, load_checkpoint, make_ckm_beams, predict_beams
from utils.data_helpers import load_loc_bounds, split_indices, subcarrier_frequency_offsets
from utils.metrics import cal_opt_SE, cal_SE, load_dataset, normalise_loc
from utils.tracking import kalman_cv, path_on_grid, predict_position


N_REPORTS = 5
REPORT_INTERVAL_S = 0.1
MAX_SNAP_M = 1.0
GRID_M = 1.0                  # Sydney receiver spacing
WEAK_OPTIMUM_BPS_HZ = 0.5     # below this, "% of optimum" is unstable
CELL_COLOURS = ListedColormap(["#c8c8c8", "#cfe3f5", "#f7d5c2"])   # no data, LoS, NLoS
MARKERS = {"stale": ("s", "#d62728"), "Kalman": ("o", "#1f77b4"), "true v": ("D", "#2ca02c")}


class Explorer:
    def __init__(self, seed, speed, horizon_s):
        self.locations, self.csi, self.los, self.bs, self.aod = load_dataset(
            "sydney", return_bsloc=True, return_aod=True)
        self.train_idx, _, _ = split_indices(len(self.locations), n_train=config.DEFAULT_N_TRAIN)
        with np.load(config.OUTPUTS_DIR / "splits/sydney_seed1_n1000.npz") as split:
            self.test_ids = split["test_idx"]
        self.tree = cKDTree(self.locations)
        self.offsets = subcarrier_frequency_offsets("sydney")
        self.bounds = load_loc_bounds("sydney")
        self.rm = load_checkpoint(RadioMapNet, "RM")
        # Same noise power as the evaluators, so rates are comparable.
        baseline = json.loads((config.OUTPUTS_DIR / "static/evaluations/sydney_15khz_seed1_n1000_static.json").read_text())
        self.noise = float(baseline["conditions"]["noise_power"])
        self.rng = np.random.default_rng(seed)
        self.report_times = (np.arange(N_REPORTS) - (N_REPORTS - 1)) * REPORT_INTERVAL_S
        self.cells, self.cell_extent = self.make_cells()
        self.new_user(speed, horizon_s)

    def make_cells(self, margin_m=40.0):
        """Raster of the map: 0 = no receiver point, 1 = LoS, 2 = NLoS."""
        low = self.locations.min(axis=0) - margin_m
        high = self.locations.max(axis=0) + margin_m
        shape = np.ceil((high - low) / GRID_M).astype(int)
        cells = np.zeros(shape[::-1], dtype=np.int8)          # rows = y, columns = x
        index = np.floor((self.locations - low) / GRID_M).astype(int)
        cells[index[:, 1], index[:, 0]] = np.where(self.los == 1, 1, 2)
        extent = (low[0], low[0] + shape[0] * GRID_M, low[1], low[1] + shape[1] * GRID_M)
        return cells, extent

    def path_ok(self, speed, horizon_s):
        """Whether the true path from the first report to T stays on open grid cells."""
        start = self.locations[self.user][None]
        velocity = speed * np.array([[np.cos(self.heading), np.sin(self.heading)]])
        return bool(path_on_grid(self.tree, start, velocity, self.report_times[0], horizon_s)[0])

    def new_user(self, speed, horizon_s, tries=500):
        # Redraw until the path avoids buildings, as the evaluators require.
        for _ in range(tries):
            self.user = int(self.rng.choice(self.test_ids))
            self.heading = self.rng.uniform(0, 2 * np.pi)
            if self.path_ok(speed, horizon_s):
                break
        self.new_noise()

    def new_noise(self):
        # Unit noise, scaled by the GPS slider, so moving the slider keeps the same draw.
        self.unit_noise = self.rng.standard_normal((N_REPORTS, 1, 2))

    def beams(self, position):
        position = position[None]
        return {
            "RM": predict_beams(self.rm, normalise_loc(position, self.bounds).astype(np.float32)),
            "GBM": geometry_beams(position, self.bs, self.offsets),
            "CKM": make_ckm_beams(position, self.locations[self.train_idx], self.aod[self.train_idx], self.offsets),
        }

    def evaluate(self, speed, horizon_s, loc_std):
        start = self.locations[self.user]
        velocity = speed * np.array([np.cos(self.heading), np.sin(self.heading)])
        path = start + velocity * self.report_times[:, None]
        reports = path[:, None] + self.unit_noise * loc_std / np.sqrt(2)
        true_later = start + velocity * horizon_s
        snap_m, snap = self.tree.query(true_later)
        truth = self.csi[snap][None]
        optimum = float(cal_opt_SE(truth, self.noise)[0])

        kf_pos, kf_vel, _ = kalman_cv(self.report_times, reports, loc_std / np.sqrt(2))
        positions = {
            "stale": reports[-1, 0],
            "Kalman": predict_position(kf_pos[0], kf_vel[0], horizon_s),
            "true v": reports[-1, 0] + velocity * horizon_s,
        }
        rates = {}
        for label, position in positions.items():
            beams = self.beams(position)
            rate = {name: float(cal_SE(truth, beam, self.noise)[0]) for name, beam in beams.items()}
            map_los = self.los[self.tree.query(position)[1]] == 1
            rate["hybrid"] = rate["GBM"] if map_los else rate["RM"]
            rates[label] = rate
        return {
            "start": start, "path": path, "reports": reports[:, 0], "true_later": true_later,
            "snap_m": snap_m, "positions": positions, "rates": rates, "optimum": optimum,
            "los_start": self.los[self.user] == 1, "los_end": self.los[snap] == 1,
            "velocity_error": float(np.linalg.norm(kf_vel[0] - velocity)),
            "path_ok": self.path_ok(speed, horizon_s),
        }


def map_legend(ax):
    handles = [
        Patch(color=CELL_COLOURS(1), label="LoS cell"),
        Patch(color=CELL_COLOURS(2), label="NLoS cell"),
        Patch(color=CELL_COLOURS(0), label="no data (building/blocked)"),
        Line2D([], [], marker="^", ls="", color="black", markersize=8, label="BS"),
        Line2D([], [], color="black", ls="--", lw=1, label="true path"),
        Line2D([], [], color="black", lw=0.8, alpha=0.4, label="direction to BS"),
        Line2D([], [], marker="o", ls="", color="#555555", markersize=5, label="GPS reports"),
    ]
    for label, (marker, colour) in MARKERS.items():
        handles.append(Line2D([], [], marker=marker, ls="", markerfacecolor="none", markeredgecolor=colour,
                              markeredgewidth=2, markersize=8, label=f"predicted ({label})"))
    handles.append(Line2D([], [], marker="*", ls="", markerfacecolor="gold", markeredgecolor="black",
                          markersize=12, label="true later"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)


def draw(fig, ax_map, ax_bar, explorer, speed, horizon_s, loc_std, keep_view=False):
    result = explorer.evaluate(speed, horizon_s, loc_std)
    view = (ax_map.get_xlim(), ax_map.get_ylim()) if keep_view else None
    ax_map.clear()
    ax_bar.clear()

    ax_map.imshow(explorer.cells, extent=explorer.cell_extent, origin="lower", cmap=CELL_COLOURS,
                  vmin=0, vmax=2, interpolation="nearest", zorder=0)
    ax_map.scatter(*explorer.bs[0], marker="^", s=120, c="black", zorder=5)
    # The BS is often off-screen when zoomed in; a faint line shows its direction.
    ax_map.plot(*np.vstack((result["true_later"], explorer.bs[0])).T, color="black", lw=0.8, alpha=0.4)
    ax_map.plot(*np.vstack((result["path"], result["true_later"])).T, "k--", lw=1)
    ax_map.scatter(*result["reports"].T, s=25, c="#555555", zorder=6)
    for label, position in result["positions"].items():
        marker, colour = MARKERS[label]
        ax_map.scatter(*position, marker=marker, s=70, facecolors="none", edgecolors=colour, lw=2, zorder=7)
    ax_map.scatter(*result["true_later"], marker="*", s=200, c="gold", edgecolors="black", zorder=8)
    if view is None:
        span = max(20.0, 1.5 * speed * horizon_s, 6 * loc_std)
        centre = (result["start"] + result["true_later"]) / 2
        view = ((centre[0] - span, centre[0] + span), (centre[1] - span, centre[1] + span))
    ax_map.set_xlim(*view[0])
    ax_map.set_ylim(*view[1])
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_xlabel("x (m)")
    ax_map.set_ylabel("y (m)")
    map_legend(ax_map)
    ax_map.set_title(f"User {explorer.user}: {speed:.3g} m/s for {horizon_s * 1e3:.0f} ms "
                     f"({speed * horizon_s:.1f} m), GPS {loc_std:.2g} m", fontsize=10)

    # Bars: % of optimal for each beam type and position estimate.
    methods = ("RM", "GBM", "CKM", "hybrid")
    labels = list(result["positions"])
    width = 0.8 / len(labels)
    x = np.arange(len(methods))
    for i, label in enumerate(labels):
        values = [100 * result["rates"][label][m] / result["optimum"] for m in methods]
        bars = ax_bar.bar(x + (i - 1) * width, values, width, color=MARKERS[label][1], label=label)
        ax_bar.bar_label(bars, fmt="%.0f", fontsize=7)
    ax_bar.axhline(100, color="black", lw=1, ls=":")
    ax_bar.set_xticks(x, methods)
    ax_bar.set_ylim(0, 115)
    ax_bar.set_ylabel("% of perfect-CSI rate")
    ax_bar.legend(title="position used", fontsize=8, title_fontsize=8, loc="upper right")
    notes = []
    if not result["path_ok"]:
        notes.append("true path crosses a building: excluded in the evaluators")
    if result["snap_m"] > MAX_SNAP_M:
        notes.append("snap > 1 m: dropped in the evaluators")
    if result["optimum"] < WEAK_OPTIMUM_BPS_HZ:
        notes.append("very weak channel: % is unstable")
    ax_bar.set_title(
        f"Optimum {result['optimum']:.2f} bps/Hz | start {'LoS' if result['los_start'] else 'NLoS'} → "
        f"end {'LoS' if result['los_end'] else 'NLoS'}\n"
        f"snap {result['snap_m']:.2f} m | Kalman velocity error {result['velocity_error']:.1f} m/s"
        + (f"\n⚠ {'; '.join(notes)}" if notes else ""),
        fontsize=9)
    fig.canvas.draw_idle()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=None, help="Seed for user/heading/noise draws")
    parser.add_argument("--save", type=Path, default=None, help="Write one PNG instead of opening a window")
    parser.add_argument("--speed", type=float, default=30.0)
    parser.add_argument("--horizon-ms", type=float, default=500.0)
    parser.add_argument("--loc-std", type=float, default=1.0)
    args = parser.parse_args()
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button, Slider

    explorer = Explorer(args.seed, args.speed, args.horizon_ms * 1e-3)
    fig = plt.figure(figsize=(15, 7.5))
    ax_map = fig.add_axes([0.04, 0.25, 0.40, 0.68])
    ax_bar = fig.add_axes([0.66, 0.25, 0.32, 0.60])
    if args.save:
        draw(fig, ax_map, ax_bar, explorer, args.speed, args.horizon_ms * 1e-3, args.loc_std)
        fig.savefig(args.save, dpi=120)
        print(f"Saved {args.save}")
        return

    speed = Slider(fig.add_axes([0.10, 0.12, 0.30, 0.03]), "speed (m/s)", 0, 30, valinit=args.speed)
    horizon = Slider(fig.add_axes([0.10, 0.07, 0.30, 0.03]), "horizon (ms)", 10, 1000, valinit=args.horizon_ms)
    gps = Slider(fig.add_axes([0.10, 0.02, 0.30, 0.03]), "GPS error (m)", 0, 5, valinit=args.loc_std)
    user_button = Button(fig.add_axes([0.66, 0.05, 0.10, 0.06]), "Random user")
    noise_button = Button(fig.add_axes([0.77, 0.05, 0.10, 0.06]), "New noise")
    reset_button = Button(fig.add_axes([0.88, 0.05, 0.10, 0.06]), "Reset view")
    # Keep the user's zoom between redraws until "Reset view" or a new user.
    state = {"keep_view": False}

    def redraw(_=None):
        draw(fig, ax_map, ax_bar, explorer, speed.val, horizon.val * 1e-3, gps.val, keep_view=state["keep_view"])

    def on_user(_):
        explorer.new_user(speed.val, horizon.val * 1e-3)
        state["keep_view"] = False
        redraw()

    def on_noise(_):
        explorer.new_noise()
        redraw()

    def on_reset(_):
        state["keep_view"] = False
        redraw()

    def on_scroll(event):
        if event.inaxes is not ax_map or event.xdata is None:
            return
        factor = 1 / 1.25 if event.button == "up" else 1.25
        for get, set_, centre in ((ax_map.get_xlim, ax_map.set_xlim, event.xdata),
                                  (ax_map.get_ylim, ax_map.set_ylim, event.ydata)):
            low, high = get()
            set_(centre - (centre - low) * factor, centre + (high - centre) * factor)
        state["keep_view"] = True
        fig.canvas.draw_idle()

    def on_release(event):
        # Toolbar zoom/pan changes the limits directly; keep them afterwards.
        toolbar = getattr(fig.canvas, "toolbar", None)
        if event.inaxes is ax_map and toolbar is not None and str(toolbar.mode):
            state["keep_view"] = True

    for slider in (speed, horizon, gps):
        slider.on_changed(redraw)
    user_button.on_clicked(on_user)
    noise_button.on_clicked(on_noise)
    reset_button.on_clicked(on_reset)
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    fig.canvas.mpl_connect("button_release_event", on_release)
    redraw()
    plt.show()


if __name__ == "__main__":
    main()
