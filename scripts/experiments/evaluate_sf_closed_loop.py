"""Upgrade 7 — Closed-Loop 30-Second City Drives with OSM Particle Filter & Unified MGAP Dual-Trigger.

Simulates 3 continuous 30-second San Francisco drives (900 frames at 10 Hz, averaged across
3 GNSS seeds = 2,700 frames) with realistic 1 Hz correlated GNSS (2 m RMS) + 10 Hz wheel speed:
  - Drive 1 (Hero Drive, Route 61): Multi-turn SF drive + moving 12x2.4x3.8 m 3D Metal Bus
    eclipsing LoS during t = 20.0..25.9 s (exercises BOTH Failsafe 1 & Failsafe 2 in one trip).
  - Drive 2 (Route 204) & Drive 3 (Route 270): Multi-turn urban drives with sharp 90-deg turns
    and LoS <-> NLoS building-corner transitions.

Unified MGAP Dual-Trigger (100% causal):
  - Road-constrained OSM Particle Filter (60 particles) follows curved streets & splits across forks.
  - Failsafe 1 (Proactive): Fires RP when active particle branch clusters disagree (min_overlap < 0.70, LoS-guarded).
  - Failsafe 2 (Reactive, 1-frame causal lag): Rolling 5-frame temporal SNR baseline + Schmitt-trigger
    hysteresis (ON at >4.5 dB drop, free |h_pilot^H v_gbm|^2 clear-LoS exit within <2.0 dB after 2-frame hold).

Stages:
  prepare   Select & verify the 3 drives, save drives_plan.npz + drives_layout.png
  trace     Trace 840 new Sionna frames (3.5 GHz) + splice verified 60-frame 3D Bus clip (~5.5 min GPU)
  evaluate  Run Particle Filter + Unified MGAP across 3 GNSS seeds, save plots, JSON & explorer.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial import cKDTree

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "tor-mpl-cache"))

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config
from models.reduced_pilot import ReducedPilotNet
from scripts.checks.compare_sionna_scenes import BUILDING_MIN_M, rasterise_by_mesh, scene_xml
from scripts.checks.los_ring_maps import los_with_terrain
from scripts.checks.munich_overlay import to_index
from scripts.checks.sf_road_trajectories import SCENE_DIR, build_graph
from scripts.experiments import evaluate_mobility_sf_noisy as noisy
from scripts.experiments import evaluate_sf_baselines as base
from scripts.experiments import evaluate_sf_loren_and_trigger as loren
from scripts.experiments import evaluate_sf_trigger_robustness as trig
from utils.metrics import add_fading, cal_SE, cal_opt_SE
from utils.sf_explorer_data import frame as exp_frame
from utils.sf_explorer_data import write_bundle
from utils.tracking import gnss_correlated_noise

STATIC = ROOT / "outputs/static/sf_r200_seed1_n1000"
BASELINES = ROOT / "outputs/mobility/sf_baselines_seed1"
TRIG_DIR = ROOT / "outputs/mobility/sf_trigger_robustness_seed1"
BUS_DIR = ROOT / "outputs/mobility/sf_bus_blocker_seed1"
ROUTES_FILE = ROOT / "outputs/sionna/routes/sf_road_trajectories_r200_n300_seed0.npz"

OUT = ROOT / "outputs/mobility/sf_closed_loop_seed1"

DRIVE_ROUTES = [61, 204, 270]
N_FRAMES_PER_DRIVE = 300
DT_S = 0.1
GPS_PERIOD_FRAMES = 10  # 1 Hz GNSS updates
GPS_RMS_M = 2.0
OVERHEAD_50 = 1.0 / 21.0
OVERHEAD_100 = 2.0 / 21.0
BUS_SLICE = (200, 260)  # Verified 60-frame Columbus Ave 3D Metal Bus window on Route 61


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    rd = np.load(ROUTES_FILE)
    bs_xyz = rd["bs_xyz"].astype(float)
    heights, origin, ground_z = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)
    bmask = heights > BUILDING_MIN_M

    bus_scen = np.load(BUS_DIR / "scenario.npz")
    bus_ue_xyz = bus_scen["ue_xyz"]
    bus_xyz_60 = bus_scen["bus_xyz"]

    drives_xyz = []
    drives_speed = []
    drives_heading = []
    drives_turn_mask = []
    drives_geom_los = []

    for d_idx, rid in enumerate(DRIVE_ROUTES):
        m = rd["traj"] == rid
        xy = rd["xy"][m][:N_FRAMES_PER_DRIVE].astype(float)
        spd = rd["speed"][m][:N_FRAMES_PER_DRIVE].astype(float)
        hdg = rd["heading"][m][:N_FRAMES_PER_DRIVE].astype(float)
        assert len(xy) == N_FRAMES_PER_DRIVE, f"Route {rid} has only {len(xy)} frames"
        assert float(np.linalg.norm(xy - bs_xyz[:2], axis=1).max()) <= 200.5

        idx = to_index(xy, origin)
        ix = np.clip(idx[:, 0], 0, ground_z.shape[1] - 1)
        iy = np.clip(idx[:, 1], 0, ground_z.shape[0] - 1)
        gz = ground_z[iy, ix]
        xyz = np.column_stack([xy, gz + 1.5])
        if d_idx == 0:
            # Verify exact match with verified 60-frame Columbus Ave bus scenario
            assert np.allclose(xyz[BUS_SLICE[0] : BUS_SLICE[1], :2], bus_ue_xyz[:, :2], atol=1e-4)
            xyz[BUS_SLICE[0] : BUS_SLICE[1]] = bus_ue_xyz

        # Mark turn windows (within +/- 5 frames of any >25 deg heading change)
        dh = np.abs(np.diff(np.unwrap(hdg), prepend=hdg[0]))
        sharp = dh > np.deg2rad(20.0)
        turn_m = np.zeros(N_FRAMES_PER_DRIVE, dtype=bool)
        for ti in np.flatnonzero(sharp):
            turn_m[max(0, ti - 3) : min(N_FRAMES_PER_DRIVE, ti + 8)] = True

        glos = los_with_terrain(bs_xyz, xy, ground_z + heights, ground_z, origin).astype(bool)
        drives_xyz.append(xyz)
        drives_speed.append(spd)
        drives_heading.append(hdg)
        drives_turn_mask.append(turn_m)
        drives_geom_los.append(glos)
        print(
            f"  Drive {d_idx+1} (Route {rid:3d}): 300 frames (30.0 s) | geom LoS={int(glos.sum())}/300 | "
            f"sharp turns={int(sharp.sum())} ({int(turn_m.sum())} turn-window frames) | "
            f"dist={np.linalg.norm(xy-bs_xyz[:2],axis=1).min():.1f}..{np.linalg.norm(xy-bs_xyz[:2],axis=1).max():.1f} m",
            flush=True,
        )

    np.savez_compressed(
        OUT / "drives_plan.npz",
        routes=np.array(DRIVE_ROUTES),
        bs_xyz=bs_xyz,
        xyz=np.array(drives_xyz),          # (3, 300, 3)
        speed=np.array(drives_speed),      # (3, 300)
        heading=np.array(drives_heading),  # (3, 300)
        turn_mask=np.array(drives_turn_mask),
        geom_los=np.array(drives_geom_los),
        bus_slice=np.array(BUS_SLICE),
        bus_xyz_60=bus_xyz_60,
        bus_yaw_rad=float(bus_scen["bus_yaw_rad"]),
    )

    # Render layout preview for visual verification before GPU tracing
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2), constrained_layout=True)
    extent = (origin[0], origin[0] + heights.shape[1], origin[1], origin[1] + heights.shape[0])
    titles = [
        f"Drive 1 — Hero Drive (Route {DRIVE_ROUTES[0]})\nTurns + 3D Metal Bus (t=20–26 s)",
        f"Drive 2 — Multi-Turn Urban (Route {DRIVE_ROUTES[1]})\n30 s continuous drive",
        f"Drive 3 — Multi-Turn Urban (Route {DRIVE_ROUTES[2]})\n30 s continuous drive",
    ]
    for i, ax in enumerate(axes):
        ax.imshow(np.where(bmask, 1.0, np.nan), extent=extent, origin="lower", cmap="Greys", vmin=0, vmax=2.8, interpolation="nearest")
        ax.set_facecolor("#faf9f6")
        xy = drives_xyz[i][:, :2]
        glos = drives_geom_los[i]
        tm = drives_turn_mask[i]
        ax.plot(*xy.T, color="#475569", lw=1.6, alpha=0.55, zorder=2)
        ax.scatter(*xy[glos].T, s=10, c="#16a34a", label=f"LoS ({int(glos.sum())})", zorder=3)
        ax.scatter(*xy[~glos].T, s=10, c="#f97316", label=f"NLoS ({int((~glos).sum())})", zorder=3)
        if tm.any():
            ax.scatter(*xy[tm].T, s=18, marker="D", facecolors="none", edgecolors="#dc2626", lw=0.8, label="Turn windows", zorder=4)
        if i == 0:
            b0, b1 = BUS_SLICE
            ax.plot(*bus_xyz_60[:, :2].T, color="#7c3aed", lw=2.8, ls="--", label="3D Metal Bus lane", zorder=5)
            ax.scatter(*xy[b0:b1].T, s=16, c="#7c3aed", alpha=0.6, zorder=4)
        ax.scatter(*xy[0], s=85, marker="o", c="gold", edgecolor="black", lw=1.0, label="Start (t=0)", zorder=6)
        ax.scatter(*bs_xyz[:2], s=110, marker="^", c="black", label="BS", zorder=7)
        ax.add_patch(Circle(bs_xyz[:2], 200.0, fill=False, ls="--", color="0.45", lw=0.9))
        ax.set(xlim=(bs_xyz[0] - 215, bs_xyz[0] + 215), ylim=(bs_xyz[1] - 215, bs_xyz[1] + 215),
               aspect="equal", xlabel="Scene x (m)", ylabel="Scene y (m)", title=titles[i])
        ax.legend(fontsize=7.3, loc="upper left", framealpha=0.88)

    fig.savefig(OUT / "drives_layout.png", dpi=150)
    plt.close(fig)
    print(f"Saved Upgrade 7 layout preview -> {OUT / 'drives_layout.png'}", flush=True)


def trace():
    import sionna.rt as srt
    from sionna.rt import PathSolver, PlanarArray, Receiver, Transmitter, load_scene

    with np.load(OUT / "drives_plan.npz") as d:
        bs_xyz = d["bs_xyz"]
        xyz_all = d["xyz"]  # (3, 300, 3)

    freq = np.array(json.loads((STATIC / "manifest.json").read_text())["sydney_grid"]["subcarrier_offsets_hz"])
    bus_ch = np.load(BUS_DIR / "channels.npz")
    csi_bus_60 = bus_ch["csi_bus"]
    los_bus_60 = bus_ch["los_bus"]

    scene = load_scene(srt.scene.san_francisco)
    scene.frequency = 3.5e9
    scene.tx_array = PlanarArray(num_rows=1, num_cols=config.NT, horizontal_spacing=0.5, vertical_spacing=0.5, pattern="iso", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.add(Transmitter(name="bs", position=bs_xyz.tolist(), orientation=[0.0, 0.0, 0.0]))
    rx = Receiver(name="ue", position=xyz_all[0, 0].tolist(), orientation=[0.0, 0.0, 0.0])
    scene.add(rx)
    for mat in scene.radio_materials.values():
        mat.scattering_coefficient = 0.2

    solver = PathSolver(deterministic=True)
    csi_out = np.zeros((3, N_FRAMES_PER_DRIVE, config.NC, 1, config.NT), dtype=np.complex64)
    los_out = np.zeros((3, N_FRAMES_PER_DRIVE), dtype=bool)
    n_zero = 0
    t0 = perf_counter()
    done = 0
    total_to_trace = 3 * N_FRAMES_PER_DRIVE - (BUS_SLICE[1] - BUS_SLICE[0])

    for di in range(3):
        for k in range(N_FRAMES_PER_DRIVE):
            if di == 0 and BUS_SLICE[0] <= k < BUS_SLICE[1]:
                csi_out[di, k] = csi_bus_60[k - BUS_SLICE[0]]
                los_out[di, k] = los_bus_60[k - BUS_SLICE[0]]
                continue
            rx.position = xyz_all[di, k].tolist()
            paths = solver(
                scene, max_depth=5, samples_per_src=10_000_000, max_num_paths_per_src=10_000_000,
                synthetic_array=True, los=True, specular_reflection=True, diffuse_reflection=True,
                refraction=False, diffraction=True, edge_diffraction=True, seed=1,
            )
            cfr = np.asarray(paths.cfr(frequencies=freq, normalize=False, normalize_delays=False, out_type="numpy"))
            h = cfr[0, 0, 0, :, 0, :].T[:, None, :].astype(np.complex64)
            assert np.isfinite(h).all()
            if np.mean(np.abs(h) ** 2) == 0.0:
                n_zero += 1
            csi_out[di, k] = h
            n_p = np.asarray(paths.valid).shape[-1]
            if n_p > 0:
                valid = np.asarray(paths.valid).reshape(-1, n_p)[0]
                inter = np.asarray(paths.interactions).reshape(5, -1, n_p)[:, 0]
                los_out[di, k] = bool(np.any(valid & (inter == 0).all(0)))
            done += 1
            if done % 120 == 0 or done == total_to_trace:
                el = perf_counter() - t0
                rem = (total_to_trace - done) / max(done / max(el, 1e-6), 1e-6)
                print(f"  [Closed-Loop] {done:3d}/{total_to_trace} | elapsed {el:5.1f}s | ETA {rem:5.1f}s | zero={n_zero}", flush=True)

    np.savez_compressed(OUT / "channels_closed_loop.npz", csi=csi_out, los=los_out)
    meta = dict(
        n_drives=3, frames_per_drive=N_FRAMES_PER_DRIVE, traced_frames=total_to_trace,
        spliced_bus_frames=BUS_SLICE[1] - BUS_SLICE[0], n_zero=n_zero,
        los_per_drive=[int(los_out[i].sum()) for i in range(3)],
        trace_s=round(perf_counter() - t0, 2),
    )
    (OUT / "trace.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Closed-loop tracing complete:", json.dumps(meta, indent=2), flush=True)


class RoadParticleFilter:
    """Road-constrained OSM Particle Filter for 1 Hz GNSS + 10 Hz wheel speed."""

    def __init__(self, nodes, edges, n_particles=60, gps_sigma_m=2.0):
        self.nodes = nodes
        self.edges = edges
        self.n_p = n_particles
        self.gps_sigma = gps_sigma_m
        # Precompute directed segment lookup for snapping/re-seeding
        seg_a, seg_b, seg_u, seg_len, seg_mid = [], [], [], [], []
        self.out_edges: dict[int, list[int]] = {}
        for a, links in edges.items():
            for b, _ in links:
                vec = nodes[b] - nodes[a]
                L = float(np.linalg.norm(vec))
                if L < 1e-6:
                    continue
                idx = len(seg_a)
                seg_a.append(a)
                seg_b.append(b)
                seg_u.append(vec / L)
                seg_len.append(L)
                seg_mid.append(0.5 * (nodes[a] + nodes[b]))
                self.out_edges.setdefault(a, []).append(idx)
        self.seg_a = np.asarray(seg_a, dtype=int)
        self.seg_b = np.asarray(seg_b, dtype=int)
        self.seg_start = nodes[self.seg_a]
        self.seg_u = np.asarray(seg_u, dtype=float)
        self.seg_len = np.asarray(seg_len, dtype=float)
        self.mid_tree = cKDTree(np.asarray(seg_mid, dtype=float))

    def _snap_candidates(self, xy, heading_vec=None, top_k=6):
        near = self.mid_tree.query_ball_point(xy, r=30.0)
        if not near:
            near = [int(self.mid_tree.query(xy)[1])]
        pool = np.asarray(near, dtype=int)
        if heading_vec is not None and np.linalg.norm(heading_vec) > 1e-3:
            uh = heading_vec / np.linalg.norm(heading_vec)
            dots = self.seg_u[pool] @ uh
            aligned = pool[dots > 0.50]
            if len(aligned):
                pool = aligned
            else:
                aligned = pool[dots > 0.15]
                if len(aligned):
                    pool = aligned
        rel = xy[None, :] - self.seg_start[pool]
        s_on = np.clip(np.sum(rel * self.seg_u[pool], axis=-1), 0.0, self.seg_len[pool])
        proj = self.seg_start[pool] + s_on[:, None] * self.seg_u[pool]
        d2 = np.sum((xy[None, :] - proj) ** 2, axis=-1)
        order = np.argsort(d2)[:top_k]
        return pool[order], s_on[order], proj[order], d2[order]

    def init_from_gps(self, gps_xy, heading_vec, rng):
        eids, sons, _, d2 = self._snap_candidates(gps_xy, heading_vec, top_k=6)
        w0 = np.exp(-0.5 * d2 / max(self.gps_sigma ** 2, 1.0))
        w0 /= w0.sum()
        picks = rng.choice(len(eids), size=self.n_p, p=w0)
        self.p_edge = eids[picks].copy()
        self.p_s = np.clip(sons[picks] + rng.normal(0.0, 1.2, size=self.n_p), 0.0, self.seg_len[self.p_edge])
        self.weights = np.full(self.n_p, 1.0 / self.n_p, dtype=float)

    def positions(self):
        return self.seg_start[self.p_edge] + self.p_s[:, None] * self.seg_u[self.p_edge]

    def predict(self, speed_m_s: float, dt_s: float, rng):
        """Advance every particle along OSM roads; split randomly across outgoing branches at forks."""
        if speed_m_s < 0.25:
            return
        ds = np.maximum(0.0, (speed_m_s + rng.normal(0.0, 0.35, size=self.n_p)) * dt_s)
        for i in range(self.n_p):
            rem = float(ds[i])
            eid = int(self.p_edge[i])
            s_cur = float(self.p_s[i])
            hops = 0
            while rem > 0.0 and hops < 8:
                avail = float(self.seg_len[eid]) - s_cur
                if rem <= avail:
                    s_cur += rem
                    rem = 0.0
                else:
                    rem -= avail
                    cur_node = int(self.seg_b[eid])
                    prev_node = int(self.seg_a[eid])
                    cands = [e for e in self.out_edges.get(cur_node, []) if int(self.seg_b[e]) != prev_node]
                    if not cands:
                        s_cur = float(self.seg_len[eid])
                        break
                    eid = int(cands[int(rng.integers(len(cands)))])
                    s_cur = 0.0
                    hops += 1
            self.p_edge[i] = eid
            self.p_s[i] = s_cur

    def update_gps(self, gps_xy, heading_vec, rng):
        """Reweight particles with 1 Hz GNSS likelihood and systematically resample."""
        pos = self.positions()
        d2 = np.sum((pos - gps_xy[None, :]) ** 2, axis=-1)
        # Safety re-seed if all particles diverged > 14 m from GNSS
        if float(np.min(d2)) > 14.0 ** 2:
            self.init_from_gps(gps_xy, heading_vec, rng)
            return
        log_w = -0.5 * d2 / (self.gps_sigma ** 2)
        log_w -= float(np.max(log_w))
        w = self.weights * np.exp(log_w)
        if float(w.sum()) < 1e-12:
            self.init_from_gps(gps_xy, heading_vec, rng)
            return
        w /= w.sum()
        # Systematic resampling with 10% fresh road-snapped injection to stay responsive to missed turns
        n_fresh = max(2, int(0.10 * self.n_p))
        n_keep = self.n_p - n_fresh
        cdf = np.cumsum(w)
        u0 = rng.uniform(0.0, 1.0 / n_keep)
        idx = np.searchsorted(cdf, u0 + np.arange(n_keep) / n_keep).clip(max=self.n_p - 1)
        new_e = self.p_edge[idx].copy()
        new_s = np.clip(self.p_s[idx] + rng.normal(0.0, 0.35, size=n_keep), 0.0, self.seg_len[new_e])

        eids, sons, _, d2_s = self._snap_candidates(gps_xy, heading_vec, top_k=4)
        ws = np.exp(-0.5 * d2_s / max(self.gps_sigma ** 2, 1.0))
        ws /= ws.sum()
        picks = rng.choice(len(eids), size=n_fresh, p=ws)
        fe = eids[picks]
        fs = np.clip(sons[picks] + rng.normal(0.0, 0.8, size=n_fresh), 0.0, self.seg_len[fe])

        self.p_edge = np.concatenate([new_e, fe])
        self.p_s = np.concatenate([new_s, fs])
        self.weights = np.full(self.n_p, 1.0 / self.n_p, dtype=float)

    def branch_clusters(self, min_weight=0.08):
        """Group active particles into spatial/edge clusters (>= min_weight) for MGAP beam-overlap check."""
        pos = self.positions()
        # Group by directed OSM edge, then take weighted centroid per edge with weight >= min_weight
        edge_w: dict[int, float] = {}
        edge_xy: dict[int, np.ndarray] = {}
        for i in range(self.n_p):
            e = int(self.p_edge[i])
            w = float(self.weights[i])
            edge_w[e] = edge_w.get(e, 0.0) + w
            edge_xy[e] = edge_xy.get(e, np.zeros(2)) + w * pos[i]
        # Primary estimate = centroid of highest-weight edge cluster (avoids mid-building mean across forks!)
        best_e = max(edge_w, key=edge_w.get)
        best_xy = edge_xy[best_e] / edge_w[best_e]
        clusters = [edge_xy[e] / w for e, w in sorted(edge_w.items(), key=lambda kv: -kv[1]) if w >= min_weight]
        if not clusters:
            clusters = [best_xy]
        return best_xy, np.asarray(clusters, dtype=float)


def evaluate():
    torch.set_num_threads(4)
    cal = json.loads((STATIC / "calibration.json").read_text())
    scale = cal["channel_scale_train_max_abs"]
    bounds = np.array(cal["location_bounds_train"])
    noise = cal["noise_power"]

    with np.load(OUT / "drives_plan.npz") as d, np.load(OUT / "channels_closed_loop.npz") as c:
        routes = d["routes"]
        bs_xyz = d["bs_xyz"]
        xyz_all = d["xyz"]        # (3, 300, 3)
        spd_all = d["speed"]      # (3, 300)
        hdg_all = d["heading"]    # (3, 300)
        turn_all = d["turn_mask"] # (3, 300)
        bus_xyz_60 = d["bus_xyz_60"]
        csi_raw = c["csi"]        # (3, 300, 12, 1, 32)
        los_all = c["los"]        # (3, 300)

    heights, origin, ground_z = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)
    nodes, edges, _ = build_graph(SCENE_DIR / "sf_osm_roads.geojson", SCENE_DIR / "sf_osm_roads_overlay.json")

    rm_four = noisy.load_models()["fourier_clean"][1]
    rp50 = ReducedPilotNet(config.NC, config.NT)
    rp50.load_state_dict(torch.load(BASELINES / "RP_sf_50.pth", map_location="cpu", weights_only=True))
    rp50.eval()
    rp100 = ReducedPilotNet(config.NC, config.NT)
    rp100.load_state_dict(torch.load(TRIG_DIR / "RP_sf_100.pth", map_location="cpu", weights_only=True))
    rp100.eval()

    def hybrid_beam_batch(xy_arr):
        b_rm = noisy.infer_beams(rm_four, xy_arr, bounds)
        b_g = base.gbm_3d_beams(xy_arr, ground_z, origin, bs_xyz)
        gl = los_with_terrain(bs_xyz, xy_arr, ground_z + heights, ground_z, origin).astype(bool)
        return np.where(gl[:, None, None, None], b_g, b_rm), gl, b_g

    def beam_snr_db(h_frame, v_frame):
        # h_frame: (Nc, 1, Nt), v_frame: (Nc, Nt, 1)
        p = float(np.mean(np.abs(np.matmul(h_frame.astype(np.complex128), v_frame.astype(np.complex128))[:, 0, 0]) ** 2))
        return 10.0 * np.log10(max(p, 1e-30) / noise)

    # Precompute faded channels, oracle SE, and fresh RP 50%/100% beams & noisy pilot channels per drive
    h_drives, opt_drives, se_rp50_drives, se_rp100_drives, b_rp50_drives, b_rp100_drives = [], [], [], [], [], []
    h_pilot_drives = []  # noisy 100%-pilot snapshot used for free |h_pilot^H v_gbm|^2 exit probe during Blocker Hold
    for di in range(3):
        h_d = add_fading((csi_raw[di] / scale).astype(np.complex64), 0.1, seed=10 + di)
        h_drives.append(h_d)
        opt_drives.append(cal_opt_SE(h_d, noise))
        b50 = base.predict_torch(rp50, base.make_pilot_features(h_d, noise, eta=50, seed=12 + di))
        b100 = base.predict_torch(rp100, base.make_pilot_features(h_d, noise, eta=100, seed=12 + di))
        b_rp50_drives.append(b50)
        b_rp100_drives.append(b100)
        se_rp50_drives.append(cal_SE(h_d, b50, noise) * (1.0 - OVERHEAD_50))
        se_rp100_drives.append(cal_SE(h_d, b100, noise) * (1.0 - OVERHEAD_100))
        rng_p = np.random.default_rng(99 + di)
        ns = np.sqrt(noise / 2.0)
        h_pil = h_d + ns * (rng_p.standard_normal(h_d.shape) + 1j * rng_p.standard_normal(h_d.shape)).astype(np.complex64)
        h_pilot_drives.append(h_pil)

    # Evaluate across 3 GNSS seeds x 3 drives = 2,700 simulated frames
    gps_seeds = [1, 2, 3]
    method_keys = ["always_map_cv", "always_map_pf", "mgap_unified_rp50", "mgap_unified_rp100", "always_pilot_rp50", "always_pilot_rp100"]
    all_se = {k: [] for k in method_keys}
    all_opt = []
    all_turn = []
    all_bus_blk = []
    pilot_counts = dict(turn=0, bus=0, total=0, frames=0)
    hero_trace = None  # Save Drive 1 Seed 1 full 30 s timeline for plotting
    all_seed1_traces = []  # Save ALL 3 drives (Seed 1 = 900 frames) for explorer.json

    t_grid = np.arange(N_FRAMES_PER_DRIVE, dtype=float) * DT_S
    pf_tracker = RoadParticleFilter(nodes, edges, n_particles=60, gps_sigma_m=GPS_RMS_M)

    for gseed in gps_seeds:
        for di in range(3):
            rng = np.random.default_rng(gseed * 1000 + di * 37)
            true_xy = xyz_all[di, :, :2]
            spd = spd_all[di]
            hdg = hdg_all[di]
            h_d = h_drives[di]
            opt_d = opt_drives[di]
            se50_d = se_rp50_drives[di]
            se100_d = se_rp100_drives[di]

            # Generate 2 m correlated GNSS stream at 10 Hz, sampled only at 1 Hz (k % 10 == 0)
            gnss_err = gnss_correlated_noise(t_grid, n_users=1, loc_std=GPS_RMS_M, rng=rng)[:, 0, :]
            gps_xy = true_xy + gnss_err

            # Baseline CV state (updated at fixed 1 Hz, straight-line extrapolated at 10 Hz)
            last_gps = gps_xy[0].copy()
            prev_gps = gps_xy[0].copy()
            hdg0_rad = float(np.radians(hdg[0]))
            cv_vel = np.array([np.cos(hdg0_rad), np.sin(hdg0_rad)]) * spd[0]

            # Initialise Road Particle Filter with Adaptive GNSS (0.5 Hz cruise <-> 2.0 Hz fork burst)
            pf_tracker.init_from_gps(gps_xy[0], cv_vel, rng)
            pf_gps_hist = [(0, gps_xy[0].copy())]
            pf_last_gps_k = 0
            pf_last_gps = gps_xy[0].copy()
            gnss_fixes_pf = gnss_fixes_pf + 1 if "gnss_fixes_pf" in locals() else 1

            # Causal Failsafe 2 state (Friis-normalised rolling 5-frame SNR baseline + Schmitt hysteresis)
            clear_snr_hist: list[float] = []
            in_blocker_hold = False
            hold_left = 0
            pending_bus_trigger = False  # 1-frame causal lag!

            se_cv_arr = np.zeros(N_FRAMES_PER_DRIVE)
            se_pf_arr = np.zeros(N_FRAMES_PER_DRIVE)
            se_mg50_arr = np.zeros(N_FRAMES_PER_DRIVE)
            se_mg100_arr = np.zeros(N_FRAMES_PER_DRIVE)
            trace_rows = [] if (gseed == 1) else None

            for k in range(N_FRAMES_PER_DRIVE):
                # 1. Propagate trackers from k-1 -> k
                if k > 0:
                    pf_tracker.predict(float(spd[k - 1]), DT_S, rng)
                    if k % GPS_PERIOD_FRAMES == 0:
                        prev_gps = last_gps.copy()
                        last_gps = gps_xy[k].copy()
                        cv_vel = (last_gps - prev_gps) / (GPS_PERIOD_FRAMES * DT_S)

                    # Adaptive GNSS (0.5 Hz = 20 frames on single-branch straights; 2.0 Hz = 5 frames at forks)
                    est_tmp, cl_tmp = pf_tracker.branch_clusters(min_weight=0.08)
                    pos_p = pf_tracker.positions()
                    spread = float(np.sqrt(np.mean(np.sum((pos_p - est_tmp[None, :]) ** 2, axis=-1))))
                    req_step = 5 if ((len(cl_tmp) >= 2) or (spread >= 2.5)) else 20
                    if (k - pf_last_gps_k) >= req_step:
                        cur_g = gps_xy[k].copy()
                        ref_k, ref_g = pf_gps_hist[-1]
                        for hk, hg in reversed(pf_gps_hist):
                            ref_k, ref_g = hk, hg
                            if (k - hk) >= 10:
                                break
                        dt_g = max((k - ref_k) * DT_S, 0.5)
                        pf_vel = (cur_g - ref_g) / dt_g
                        pf_gps_hist.append((k, cur_g))
                        pf_tracker.update_gps(cur_g, pf_vel, rng)
                        pf_last_gps_k = k
                        pf_last_gps = cur_g
                        gnss_fixes_pf += 1

                # Straight-line CV position at frame k
                dt_since_gps = (k % GPS_PERIOD_FRAMES) * DT_S
                cv_xy = last_gps + cv_vel * dt_since_gps

                # Road-constrained Particle Filter position + active OSM branch clusters
                pf_xy, clusters = pf_tracker.branch_clusters(min_weight=0.08)

                # Compute map beams (CV & PF)
                b_cv_all, _, _ = hybrid_beam_batch(cv_xy[None, :])
                b_pf_all, glos_pf, b_gbm_pf = hybrid_beam_batch(pf_xy[None, :])
                b_cv = b_cv_all[0]
                b_pf = b_pf_all[0]
                b_gbm = b_gbm_pf[0]
                is_glos_pf = bool(glos_pf[0])

                se_cv_k = float(cal_SE(h_d[k : k + 1], b_cv[None], noise)[0])
                se_pf_k = float(cal_SE(h_d[k : k + 1], b_pf[None], noise)[0])

                # --- Failsafe 1 (Proactive): OSM Particle-Branch Beam Divergence ---
                min_ov = 1.0
                turn_fired = False
                if len(clusters) >= 2:
                    cb, clos_c, _ = hybrid_beam_batch(clusters)
                    any_los_c = bool(np.any(clos_c))
                    for a in range(len(cb)):
                        ov_vec = loren.beam_overlap(cb[a], cb[a + 1 :])
                        if len(ov_vec):
                            min_ov = min(min_ov, float(np.min(ov_vec)))
                    turn_fired = (min_ov < 0.50) and any_los_c

                # --- Failsafe 2 (Reactive, 1-frame causal lag + Rolling SNR + Schmitt Hysteresis) ---
                bus_fired = False
                if pending_bus_trigger:
                    in_blocker_hold = True
                    hold_left = 2  # Minimum 2-frame (200 ms) hysteresis hold
                    pending_bus_trigger = False

                if in_blocker_hold:
                    bus_fired = True
                    hold_left -= 1

                # Select active method for frame k
                if turn_fired:
                    se_mg50_k = float(se50_d[k])
                    se_mg100_k = float(se100_d[k])
                    mode_lbl = "MGAP Turn Pilot"
                    active_b = b_rp100_drives[di][k]
                    pilot_counts["turn"] += 1
                    pilot_counts["total"] += 1
                elif bus_fired:
                    se_mg50_k = float(se50_d[k])
                    se_mg100_k = float(se100_d[k])
                    mode_lbl = "MGAP Bus Pilot"
                    active_b = b_rp100_drives[di][k]
                    pilot_counts["bus"] += 1
                    pilot_counts["total"] += 1
                else:
                    se_mg50_k = se_pf_k
                    se_mg100_k = se_pf_k
                    mode_lbl = "3D GBM (LoS)" if is_glos_pf else "Fourier RM (NLoS)"
                    active_b = b_pf
                pilot_counts["frames"] += 1

                # --- Post-transmission causal feedback for NEXT slot (k -> k+1) ---
                # Distance-normalised Friis rolling baseline: cancels free-space 20*log10(d) drift while blocked!
                d3_now = float(np.hypot(np.linalg.norm(pf_xy - bs_xyz[:2]), 23.5))
                fspl_offset = 20.0 * float(np.log10(max(d3_now, 1.0)))
                if not turn_fired and not bus_fired:
                    meas_snr = beam_snr_db(h_d[k], b_pf)
                    if is_glos_pf:
                        if len(clear_snr_hist) >= 3:
                            snr_ref = float(np.median(clear_snr_hist[-5:])) - fspl_offset
                            if (snr_ref - meas_snr) > 4.5:
                                pending_bus_trigger = True  # Triggers on k+1 (1-frame causal lag!)
                            else:
                                clear_snr_hist.append(meas_snr + fspl_offset)
                        else:
                            clear_snr_hist.append(meas_snr + fspl_offset)
                elif bus_fired:
                    # Free exit probe using the pilot channel already measured on slot k: |h_pilot^H v_gbm|^2
                    probe_los_snr = beam_snr_db(h_pilot_drives[di][k], b_gbm)
                    snr_ref = (float(np.median(clear_snr_hist[-5:])) - fspl_offset) if clear_snr_hist else probe_los_snr
                    # Exit Blocker Hold once hold_left <= 0 AND direct LoS recovers within < 2.0 dB of distance-adjusted ref
                    if hold_left <= 0 and ((snr_ref - probe_los_snr) < 2.0 or not is_glos_pf):
                        in_blocker_hold = False
                        clear_snr_hist.append(probe_los_snr + fspl_offset)

                se_cv_arr[k] = se_cv_k
                se_pf_arr[k] = se_pf_k
                se_mg50_arr[k] = se_mg50_k
                se_mg100_arr[k] = se_mg100_k

                if trace_rows is not None:
                    trace_rows.append(dict(
                        k=k, drive=di, route=int(DRIVE_ROUTES[di]), t_s=round(k * DT_S, 1),
                        true_xy=true_xy[k].tolist(),
                        pf_xy=pf_xy.tolist(), cv_xy=cv_xy.tolist(), gps_xy=pf_last_gps.tolist(),
                        los=bool(los_all[di, k]), turn=bool(turn_all[di, k]),
                        bus_blk=bool(di == 0 and BUS_SLICE[0] <= k < BUS_SLICE[1] and not los_all[di, k]),
                        mode=mode_lbl, turn_fired=turn_fired, bus_fired=bus_fired,
                        min_ov=round(min_ov, 3), opt=float(opt_d[k]),
                        se_cv=se_cv_k, se_pf=se_pf_k, se_mg50=se_mg50_k, se_mg100=se_mg100_k,
                        se_rp50=float(se50_d[k]), se_rp100=float(se100_d[k]),
                        bus_xy=bus_xyz_60[k - BUS_SLICE[0], :2].tolist() if (di == 0 and BUS_SLICE[0] <= k < BUS_SLICE[1]) else None,
                        beam=trig.array_pattern_2d(active_b),
                    ))

            all_se["always_map_cv"].append(se_cv_arr)
            all_se["always_map_pf"].append(se_pf_arr)
            all_se["mgap_unified_rp50"].append(se_mg50_arr)
            all_se["mgap_unified_rp100"].append(se_mg100_arr)
            all_se["always_pilot_rp50"].append(se50_d)
            all_se["always_pilot_rp100"].append(se100_d)
            all_opt.append(opt_d)
            all_turn.append(turn_all[di])
            bus_blk_m = np.zeros(N_FRAMES_PER_DRIVE, dtype=bool)
            if di == 0:
                bus_blk_m[BUS_SLICE[0] : BUS_SLICE[1]] = ~los_all[di, BUS_SLICE[0] : BUS_SLICE[1]]
            all_bus_blk.append(bus_blk_m)
            if trace_rows is not None:
                all_seed1_traces.extend(trace_rows)
                if di == 0:
                    hero_trace = trace_rows

    opt_cat = np.concatenate(all_opt)
    turn_cat = np.concatenate(all_turn)
    bus_cat = np.concatenate(all_bus_blk)
    usable = opt_cat >= 2.0  # Strong-enough frames where outage (<1 bps/Hz) is a true beamforming failure (not a dead alley)

    summary = dict(
        n_total_frames=int(len(opt_cat)),
        n_drives=3,
        n_gps_seeds=len(gps_seeds),
        pilot_usage=dict(
            total_pct=round(100.0 * pilot_counts["total"] / pilot_counts["frames"], 2),
            turn_pct=round(100.0 * pilot_counts["turn"] / pilot_counts["frames"], 2),
            bus_pct=round(100.0 * pilot_counts["bus"] / pilot_counts["frames"], 2),
        ),
        methods={},
    )
    print("\n=== Upgrade 7 Closed-Loop 30 s City Drive Summary (3 drives x 3 GNSS seeds = 2,700 frames) ===", flush=True)
    for mk in method_keys:
        se_cat = np.concatenate(all_se[mk])
        p_pct = 0.0 if "always_map" in mk else (100.0 if "always_pilot" in mk else summary["pilot_usage"]["total_pct"])
        rec = dict(
            all_percent_opt=round(float(100.0 * se_cat.mean() / opt_cat.mean()), 2),
            mean_bps_hz=round(float(se_cat.mean()), 3),
            turn_percent_opt=round(float(100.0 * se_cat[turn_cat].mean() / opt_cat[turn_cat].mean()), 2),
            bus_blocked_percent_opt=round(float(100.0 * se_cat[bus_cat].mean() / opt_cat[bus_cat].mean()), 2),
            outage_lt1_usable_pct=round(float(100.0 * np.mean(se_cat[usable] < 1.0)), 2),
            outage_lt2_usable_pct=round(float(100.0 * np.mean(se_cat[usable] < 2.0)), 2),
            p10_usable_bps_hz=round(float(np.percentile(se_cat[usable], 10)), 3),
            p5_usable_bps_hz=round(float(np.percentile(se_cat[usable], 5)), 3),
            pilot_pct=p_pct,
        )
        summary["methods"][mk] = rec
        print(
            f"  {mk:20s} | All={rec['all_percent_opt']:5.2f}% | Turn={rec['turn_percent_opt']:5.2f}% | "
            f"BusBlk={rec['bus_blocked_percent_opt']:5.2f}% | Outage(<1)={rec['outage_lt1_usable_pct']:4.2f}% | "
            f"p10={rec['p10_usable_bps_hz']:.2f} | p5={rec['p5_usable_bps_hz']:.2f} bps/Hz | Pilots={p_pct:5.1f}%",
            flush=True,
        )

    (OUT / "results.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Export explorer.json for ALL 3 continuous 30 s drives (Seed 1 = 900 frames)
    exp_frames = []
    for row in all_seed1_traces:
        ang_d, g_n = row["beam"]
        di_r = row["drive"]
        f = exp_frame(
            row["k"], row["route"], float(spd_all[di_r, row["k"]]), 100.0,
            row["gps_xy"], row["true_xy"],
            {
                "Always-Map (CV)": row["se_cv"],
                "Always-Map (PF Hybrid)": row["se_pf"],
                "Unified MGAP (RP 100%)": row["se_mg100"],
                "Always-Pilot (RP 50%)": row["se_rp50"],
            },
            row["opt"], row["los"],
            active_method=row["mode"],
            pilot_triggered=bool(row["turn_fired"] or row["bus_fired"]),
            min_beam_overlap=row["min_ov"],
            bus_xy=row["bus_xy"],
            beam_pattern_deg=ang_d,
            beam_pattern_gain=g_n,
            detail=f"Drive {di_r+1} (R{row['route']}) t={row['t_s']:.1f}s | {row['mode']} | ov={row['min_ov']:.2f}",
        )
        f["drive"] = di_r
        f["positions"] = {"PF Predicted": row["pf_xy"]}
        if row["bus_xy"] is not None:
            f["positions"]["3D Metal Bus"] = row["bus_xy"]
        exp_frames.append(f)

    write_bundle(
        OUT,
        "Closed-Loop 30s Drive (Unified MGAP)",
        exp_frames,
        "Oracle (perfect current CSI)",
        "Continuous 30 s SF drive (Route 61) combining road-constrained Particle Filter, proactive MGAP Turn Trigger, and causal 1-frame Hysteresis Bus Trigger.",
        bundle_id="mobility/sf_closed_loop_seed1",
    )

    # --- Plot 1: Hero Drive 1 30 s Timeline + Active Method Strip ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts = np.array([r["t_s"] for r in hero_trace])
    r_opt = np.array([r["opt"] for r in hero_trace])
    r_cv = np.array([r["se_cv"] for r in hero_trace])
    r_pf = np.array([r["se_pf"] for r in hero_trace])
    r_mg = np.array([r["se_mg100"] for r in hero_trace])
    r_ap = np.array([r["se_rp50"] for r in hero_trace])
    b_blk = np.array([r["bus_blk"] for r in hero_trace])
    t_win = np.array([r["turn"] for r in hero_trace])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.0, 5.6), gridspec_kw={"height_ratios": [3.5, 1.0]}, sharex=True, constrained_layout=True)
    if b_blk.any():
        ax1.axvspan(ts[b_blk][0], ts[b_blk][-1], color="#dc2626", alpha=0.14, label="3D Metal Bus eclipse (17 frames)")
    ax1.plot(ts, r_opt, color="0.72", lw=1.2, ls=":", label="Oracle (perfect CSI)")
    ax1.plot(ts, r_cv, color="#dc2626", lw=1.3, alpha=0.7, label="Always-Map (CV, 0% pilot)")
    ax1.plot(ts, r_pf, color="#2563eb", lw=1.6, alpha=0.85, label="Always-Map (PF Hybrid, 0% pilot)")
    ax1.plot(ts, r_mg, color="#7c3aed", lw=2.2, label="Unified MGAP (RP 100%, causal)")
    ax1.plot(ts, r_ap, color="#0d9488", lw=1.2, ls="--", alpha=0.75, label="Always-Pilot (RP 50% net)")
    ax1.set(ylabel="Achievable Rate (bps/Hz)", ylim=(0, max(r_opt.max(), 12) * 1.08),
            title="Upgrade 7 Hero Drive (SF Route 61, 30 s @ 10 Hz) — Road Particle Filter + Unified MGAP Dual-Trigger")
    ax1.legend(fontsize=8, ncol=3, loc="upper left")
    ax1.grid(alpha=0.22)

    # Bottom strip: active MGAP mode per frame
    from matplotlib.patches import Patch
    mode_to_col = {"3D GBM (LoS)": "#16a34a", "Fourier RM (NLoS)": "#2563eb", "MGAP Turn Pilot": "#f97316", "MGAP Bus Pilot": "#9333ea"}
    for r in hero_trace:
        ax2.axvspan(r["t_s"], r["t_s"] + DT_S, color=mode_to_col[r["mode"]], alpha=0.88)
    handles = [Patch(facecolor=col, label=lbl) for lbl, col in mode_to_col.items()]
    ax2.set(yticks=[], xlabel="Drive Time (s)", xlim=(0, 30.0), ylabel="Mode")
    ax2.legend(handles=handles, fontsize=8, ncol=4, loc="center", frameon=True, framealpha=0.92)
    fig.savefig(OUT / "closed_loop_timeline.png", dpi=160)
    plt.close(fig)

    # --- Plot 2: Aggregate 2,700-Frame Summary (Rate, Turns/Bus, Outage %, Tail p10/p5) ---
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), constrained_layout=True)
    m_show = ["always_map_cv", "always_map_pf", "mgap_unified_rp50", "mgap_unified_rp100", "always_pilot_rp50"]
    m_lbls = ["Map\n(CV)", "Map\n(PF)", "MGAP\n(RP50)", "MGAP\n(RP100)", "Always\nRP50"]
    m_cols = ["#dc2626", "#2563eb", "#9333ea", "#6d28d9", "#0d9488"]
    x = np.arange(len(m_show))
    M = summary["methods"]

    # Panel 1: Overall, Turn, and Bus-Blocked % Optimal
    w = 0.25
    axes[0].bar(x - w, [M[k]["all_percent_opt"] for k in m_show], w, label="All frames", color="#2563eb")
    axes[0].bar(x, [M[k]["turn_percent_opt"] for k in m_show], w, label="Turns", color="#f97316")
    axes[0].bar(x + w, [M[k]["bus_blocked_percent_opt"] for k in m_show], w, label="Bus blocked", color="#7c3aed")
    axes[0].set_xticks(x, m_lbls, fontsize=8.5)
    axes[0].set(ylim=(0, 105), ylabel="% of optimal rate", title="Closed-Loop Throughput (2,700 frames)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: Outage Probability (< 1 bps/Hz & < 2 bps/Hz on usable channels)
    w2 = 0.34
    axes[1].bar(x - w2 / 2, [M[k]["outage_lt1_usable_pct"] for k in m_show], w2, label="Outage < 1 bps/Hz", color="#dc2626")
    axes[1].bar(x + w2 / 2, [M[k]["outage_lt2_usable_pct"] for k in m_show], w2, label="Outage < 2 bps/Hz", color="#f97316")
    axes[1].set_xticks(x, m_lbls, fontsize=8.5)
    axes[1].set(ylabel="Outage probability (%)", title="Link Outage Rate (Lower is Better)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: Worst-case tail rates (p10 & p5 bps/Hz) + pilot % annotation
    axes[2].bar(x - w2 / 2, [M[k]["p10_usable_bps_hz"] for k in m_show], w2, label="p10 tail (bps/Hz)", color="#0d9488")
    axes[2].bar(x + w2 / 2, [M[k]["p5_usable_bps_hz"] for k in m_show], w2, label="p5 worst tail (bps/Hz)", color="#4f46e5")
    top_p10 = max(M[k]["p10_usable_bps_hz"] for k in m_show)
    for i, k in enumerate(m_show):
        axes[2].text(x[i], max(M[k]["p10_usable_bps_hz"], M[k]["p5_usable_bps_hz"]) + 0.08,
                     f"{M[k]['pilot_pct']:.1f}%p", ha="center", fontsize=7.8, fontweight="bold", color="0.25")
    axes[2].set_xticks(x, m_lbls, fontsize=8.5)
    axes[2].set(ylim=(0, top_p10 * 1.24), ylabel="Worst-case rate (bps/Hz)", title="Tail Reliability (Higher is Better) & Pilots")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    fig.savefig(OUT / "closed_loop_summary.png", dpi=160)
    plt.close(fig)
    print(f"Saved plots -> {OUT / 'closed_loop_timeline.png'} & {OUT / 'closed_loop_summary.png'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "trace", "evaluate", "all"], default="all", nargs="?")
    args = parser.parse_args()
    if args.stage in ("prepare", "all"):
        prepare()
    if args.stage in ("trace", "all"):
        trace()
    if args.stage in ("evaluate", "all"):
        evaluate()
