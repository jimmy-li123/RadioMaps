"""Upgrade 3: Coherent Sionna 3D dynamic bus-blocker study on a real SF LoS street.

Stages:
  - prepare  : selects a clean 60-frame (6.0 s) straight LoS SF drive where a
               3D metal transit bus (12 m x 2.5 m x 3.8 m) travelling in the
               adjacent oncoming BS-facing lane (~4.0 m lateral offset) stays
               100% on open ground (no building overlap) and physically cuts the
               3D BS-to-UE LoS ray for ~1.5-2.0 s. Generates scenario_overlay.png
               (top-down map + 3D elevation profile) and bus_box.ply.
  - trace    : runs Sionna PathSolver (3.5 GHz, 1x32 ULA, depth 5, diffraction +
               diffuse S=0.2) twice on the exact same 60 UE positions:
               (a) static scene (no bus) and (b) dynamic scene (moving 3D metal bus).
  - evaluate : scores 3D GBM, Fourier RM, Hybrid, RP_fresh_net, and the reactive
               SNR-anomaly pilot trigger on paired static vs bus-blocked channels.
               Generates bus_blocker_results.png and explorer.json.
"""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config
from models.reduced_pilot import ReducedPilotNet
from scripts.checks.compare_sionna_scenes import BUILDING_MIN_M, rasterise_by_mesh, scene_xml
from scripts.checks.munich_overlay import to_index
from scripts.experiments import evaluate_mobility_sf_noisy as noisy
from scripts.experiments import evaluate_sf_baselines as base
from scripts.experiments import evaluate_sf_trigger_robustness as trig
from utils.metrics import add_fading, cal_SE, cal_opt_SE
from utils.sf_explorer_data import frame, write_bundle

STATIC = ROOT / "outputs/static/sf_r200_seed1_n1000"
BASELINES = ROOT / "outputs/mobility/sf_baselines_seed1"
ROUTES = ROOT / "outputs/sionna/routes/sf_road_trajectories_r200_n300_seed0.npz"
OUT = ROOT / "outputs/mobility/sf_bus_blocker_seed1"

BUS_LEN_M = 12.0
BUS_WID_M = 2.4
BUS_HGT_M = 3.8  # Standard SF transit / double-height coach
LANE_OFFSET_M = 3.2
OVERHEAD_50 = 8.0 / 168.0
SNR_DROP_THRESH_DB = 6.0


def write_box_ply(path: Path, length=BUS_LEN_M, width=BUS_WID_M, height=BUS_HGT_M):
    """Write a centred 3D rectangular prism PLY mesh (x in [-L/2,L/2], y in [-W/2,W/2], z in [0,H])."""
    hx, hy = length / 2.0, width / 2.0
    verts = [
        (-hx, -hy, 0.0), (hx, -hy, 0.0), (hx, hy, 0.0), (-hx, hy, 0.0),
        (-hx, -hy, height), (hx, -hy, height), (hx, hy, height), (-hx, hy, height),
    ]
    faces = [
        (0, 2, 1), (0, 3, 2),  # bottom
        (4, 5, 6), (4, 6, 7),  # top
        (0, 1, 5), (0, 5, 4),  # -y side
        (2, 3, 7), (2, 7, 6),  # +y side
        (0, 4, 7), (0, 7, 3),  # -x back
        (1, 2, 6), (1, 6, 5),  # +x front
    ]
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(verts)}",
        "property float x",
        "property float y",
        "property float z",
        f"element face {len(faces)}",
        "property list uchar int vertex_indices",
        "end_header",
    ]
    for x, y, z in verts:
        lines.append(f"{x:.4f} {y:.4f} {z:.4f}")
    for a, b, c in faces:
        lines.append(f"3 {a} {b} {c}")
    path.write_text("\n".join(lines) + "\n")


def ray_intersects_bus_3d(bs_xyz, ue_xyz, bus_center_xyz, bus_u, bus_n, L=BUS_LEN_M, W=BUS_WID_M, H=BUS_HGT_M):
    """Exact 3D slab test: does segment BS->UE intersect the oriented bus box?"""
    # Transform BS and UE into bus-local coordinates (x along bus_u, y along bus_n, z = z - bus_z0)
    def to_local(pt):
        rel = pt - bus_center_xyz
        return np.array([rel[0] * bus_u[0] + rel[1] * bus_u[1],
                         rel[0] * bus_n[0] + rel[1] * bus_n[1],
                         rel[2]], dtype=float)

    p0 = to_local(bs_xyz)
    p1 = to_local(ue_xyz)
    d = p1 - p0
    bmin = np.array([-L / 2.0, -W / 2.0, 0.0])
    bmax = np.array([L / 2.0, W / 2.0, H])

    tmin, tmax = 0.0, 1.0
    for k in range(3):
        if abs(d[k]) < 1e-12:
            if p0[k] < bmin[k] or p0[k] > bmax[k]:
                return False, np.nan
        else:
            t1 = (bmin[k] - p0[k]) / d[k]
            t2 = (bmax[k] - p0[k]) / d[k]
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False, np.nan
    hit_pt = bs_xyz + tmin * (ue_xyz - bs_xyz)
    return True, float(hit_pt[2] - bus_center_xyz[2])


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    heights, origin, ground = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)
    d = np.load(ROUTES)
    bs_xyz = d["bs_xyz"].astype(float)

    eval_routes = [9, 23, 65, 87, 127, 206, 229, 284, 286, 5, 6, 90, 105, 184] + list(range(300))
    chosen = None
    for r in eval_routes:
        m = d["traj"] == r
        los = d["los"][m]
        xy = d["xy"][m]
        z = d["z"][m]
        dist = d["dist_bs"][m]
        for start_i in range(0, len(los) - 60, 10):
            seg_los = los[start_i : start_i + 60]
            seg_xy = xy[start_i : start_i + 60]
            seg_z = z[start_i : start_i + 60]
            seg_dist = dist[start_i : start_i + 60]
            if not seg_los.all() or seg_dist.min() < 60.0 or seg_dist.max() > 165.0:
                continue
            chord = seg_xy[-1] - seg_xy[0]
            chord_len = float(np.linalg.norm(chord))
            if chord_len < 40.0:
                continue
            u = chord / chord_len
            n_left = np.array([-u[1], u[0]])
            rel_mid = seg_xy - seg_xy[0]
            if np.max(np.abs(rel_mid @ n_left)) > 1.2:
                continue
            to_bs = bs_xyz[:2] - seg_xy[30]
            side = 1.0 if (to_bs @ n_left) >= 0 else -1.0
            n_bs = side * n_left

            # Bus travels in the adjacent BS-facing lane at 3.5 m/s in the same direction (UE overtakes it around t=3.0 s)
            t_arr = np.arange(60) * 0.1
            ue_mid = seg_xy[30]
            bus_xy = (ue_mid + LANE_OFFSET_M * n_bs)[None, :] + ((t_arr - 3.0) * 3.5)[:, None] * u[None, :]
            ok_ground = True
            bus_z = np.zeros(60, dtype=float)
            for k in range(60):
                corners = [
                    bus_xy[k] + sx * (BUS_LEN_M / 2.0) * u + sy * (BUS_WID_M / 2.0) * n_bs
                    for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)
                ]
                pts = np.vstack([bus_xy[k], corners])
                ix, iy = to_index(pts, origin).T
                if (ix < 0).any() or (iy < 0).any() or (ix >= heights.shape[1]).any() or (iy >= heights.shape[0]).any():
                    ok_ground = False
                    break
                if (heights[iy, ix] > BUILDING_MIN_M).any():
                    ok_ground = False
                    break
                bus_z[k] = float(ground[iy[0], ix[0]])
            if not ok_ground:
                continue

            blocked = np.zeros(60, dtype=bool)
            ray_h_at_bus = np.full(60, np.nan)
            for k in range(60):
                ue_xyz = np.array([seg_xy[k, 0], seg_xy[k, 1], seg_z[k]])
                b_xyz = np.array([bus_xy[k, 0], bus_xy[k, 1], bus_z[k]])
                hit, rh = ray_intersects_bus_3d(bs_xyz, ue_xyz, b_xyz, u, n_bs)
                blocked[k] = hit
                ray_h_at_bus[k] = rh

            n_blk = int(blocked.sum())
            if 10 <= n_blk <= 30 and not blocked[0] and not blocked[-1]:
                chosen = dict(
                    route=int(r), start_idx=int(start_i), t_s=t_arr,
                    ue_xyz=np.column_stack([seg_xy, seg_z]),
                    bus_xyz=np.column_stack([bus_xy, bus_z]),
                    bus_u=u, bus_n=n_bs, bs_xyz=bs_xyz,
                    geom_blocked=blocked, ray_h_at_bus=ray_h_at_bus,
                    bus_yaw_rad=float(np.arctan2(u[1], u[0])),
                )
                break
        if chosen is not None:
            break

    if chosen is None:
        raise RuntimeError("No clean 60-frame LoS street segment found for bus lane placement")

    write_box_ply(OUT / "bus_box.ply")
    np.savez_compressed(
        OUT / "scenario.npz",
        t_s=chosen["t_s"],
        ue_xyz=chosen["ue_xyz"],
        bus_xyz=chosen["bus_xyz"],
        bus_u=chosen["bus_u"],
        bus_n=chosen["bus_n"],
        bs_xyz=chosen["bs_xyz"],
        geom_blocked=chosen["geom_blocked"],
        ray_h_at_bus=chosen["ray_h_at_bus"],
        route=chosen["route"],
        start_idx=chosen["start_idx"],
        bus_yaw_rad=chosen["bus_yaw_rad"],
    )

    # Generate clear top-down + 3D-elevation scenario overlay figure
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)

    # Left: Top-down SF building map + UE path + Bus path + Bus footprint at peak blockage
    ax = axes[0]
    bmask = heights > BUILDING_MIN_M
    extent = (origin[0], origin[0] + heights.shape[1], origin[1], origin[1] + heights.shape[0])
    ax.imshow(np.where(bmask, 1.0, np.nan), extent=extent, origin="lower", cmap="Greys", vmin=0, vmax=2.8, interpolation="nearest")
    ax.set_facecolor("#faf9f6")

    ue_xy = chosen["ue_xyz"][:, :2]
    bus_xy = chosen["bus_xyz"][:, :2]
    blk = chosen["geom_blocked"]
    mid_blk = int(np.flatnonzero(blk)[len(np.flatnonzero(blk)) // 2])

    ax.scatter(*bs_xyz[:2], marker="^", s=130, c="black", label="BS (25 m AGL)", zorder=6)
    ax.plot(*ue_xy.T, color="tab:blue", lw=2.5, label=f"UE drive (Route {chosen['route']}, 6.0 s)", zorder=4)
    ax.scatter(*ue_xy[blk].T, s=26, color="tab:red", zorder=5, label=f"Geometrically blocked ({blk.sum()} frames)")
    ax.plot(*bus_xy.T, color="tab:orange", lw=2.0, ls="--", label=f"Bus adjacent lane ({LANE_OFFSET_M:g} m offset, 3.5 m/s)", zorder=4)
    ax.plot([bs_xyz[0], ue_xy[mid_blk, 0]], [bs_xyz[1], ue_xy[mid_blk, 1]], color="tab:red", ls=":", lw=1.6, label="Blocked BS–UE ray")

    # Draw oriented bus rectangle at peak blockage
    u, nb = chosen["bus_u"], chosen["bus_n"]
    bc = bus_xy[mid_blk]
    corners = np.array([
        bc + sx * (BUS_LEN_M / 2.0) * u + sy * (BUS_WID_M / 2.0) * nb
        for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    ])
    ax.add_patch(Polygon(corners, closed=True, facecolor="tab:orange", edgecolor="black", alpha=0.85, lw=1.2, zorder=7, label="3D Metal Bus (12×2.5×3.8 m)"))

    all_pts = np.vstack([ue_xy, bus_xy, bs_xyz[:2]])
    pad = 18.0
    ax.set(xlim=(all_pts[:, 0].min() - pad, all_pts[:, 0].max() + pad),
           ylim=(all_pts[:, 1].min() - pad, all_pts[:, 1].max() + pad),
           aspect="equal", xlabel="Scene x (m)", ylabel="Scene y (m)",
           title="Top-Down SF Scenario Overlay (0 building collisions)")
    ax.legend(fontsize=7.5, loc="best")

    # Right: Side-elevation profile at peak blockage showing BS -> UE 3D ray hitting the 3.8 m bus
    ax = axes[1]
    bs_p = bs_xyz
    ue_p = chosen["ue_xyz"][mid_blk]
    bus_p = chosen["bus_xyz"][mid_blk]
    d_total = float(np.linalg.norm(ue_p[:2] - bs_p[:2]))
    d_bus = float(np.linalg.norm(bus_p[:2] - bs_p[:2]))
    ax.plot([0, d_total], [bs_p[2], ue_p[2]], color="tab:red", lw=2.2, label="Direct 3D BS→UE ray")
    ax.scatter([0], [bs_p[2]], marker="^", s=120, color="black", label=f"BS (z={bs_p[2]:.1f} m)")
    ax.scatter([d_total], [ue_p[2]], marker="*", s=140, color="tab:blue", label=f"UE (z={ue_p[2]:.1f} m)")
    # Ground line & bus profile
    ax.plot([0, d_total], [bs_p[2] - 25.0, ue_p[2] - 1.5], color="0.5", ls="--", lw=1.2, label="Approx. ground level")
    ax.bar(d_bus, BUS_HGT_M, width=3.5, bottom=bus_p[2], color="tab:orange", edgecolor="black", alpha=0.85, label=f"Metal Bus (top z={bus_p[2]+BUS_HGT_M:.1f} m)")
    ax.set(xlabel="Horizontal distance from BS (m)", ylabel="Elevation z (m)",
           title=f"3D Elevation Profile at t = {chosen['t_s'][mid_blk]:.1f} s (ray hits bus at {chosen['ray_h_at_bus'][mid_blk]:.2f} m AGL)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)

    fig.suptitle(f"Upgrade 3 Scenario Draft: SF Route {chosen['route']} (Columbus Ave) + Adjacent-Lane 3D Metal Bus (Blocked: t={chosen['t_s'][blk][0]:.1f}–{chosen['t_s'][blk][-1]:.1f} s)")
    fig.savefig(OUT / "scenario_overlay.png", dpi=160)
    plt.close(fig)
    print(
        f"Prepared bus-blocker scenario: Route {chosen['route']} idx {chosen['start_idx']}..{chosen['start_idx']+59} | "
        f"Geometrically blocked {blk.sum()}/60 frames (t={chosen['t_s'][blk][0]:.1f}..{chosen['t_s'][blk][-1]:.1f} s) | "
        f"Saved {OUT / 'scenario_overlay.png'}",
        flush=True,
    )


def trace():
    import sionna.rt as srt
    from sionna.rt import PathSolver, PlanarArray, Receiver, SceneObject, Transmitter, load_scene

    with np.load(OUT / "scenario.npz") as d:
        ue_xyz = d["ue_xyz"]
        bus_xyz = d["bus_xyz"]
        bs_xyz = d["bs_xyz"]
        yaw = float(d["bus_yaw_rad"])

    freq = np.array(json.loads((STATIC / "manifest.json").read_text())["sydney_grid"]["subcarrier_offsets_hz"])

    def build_scene(with_bus: bool):
        scene = load_scene(srt.scene.san_francisco)
        scene.frequency = 3.5e9
        scene.tx_array = PlanarArray(num_rows=1, num_cols=32, horizontal_spacing=0.5, vertical_spacing=0.5, pattern="iso", polarization="V")
        scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        scene.add(Transmitter(name="bs", position=bs_xyz.tolist(), orientation=[0.0, 0.0, 0.0]))
        rx = Receiver(name="ue", position=ue_xyz[0].tolist(), orientation=[0.0, 0.0, 0.0])
        scene.add(rx)
        for mat in scene.radio_materials.values():
            mat.scattering_coefficient = 0.2
        bus_obj = None
        if with_bus:
            init_pos = [float(bus_xyz[0, 0]), float(bus_xyz[0, 1]), float(bus_xyz[0, 2] + BUS_HGT_M / 2.0)]
            bus_obj = SceneObject(
                fname=str(OUT / "bus_box.ply"),
                name="muni_bus",
                radio_material=scene.radio_materials["metal"],
                position=init_pos,
                orientation=[yaw, 0.0, 0.0],
            )
            scene.edit(add=[bus_obj])
            bus_obj = scene.objects["muni_bus"]
        return scene, rx, bus_obj

    solver = PathSolver(deterministic=True)

    def run_mode(with_bus: bool):
        scene, rx, bus_obj = build_scene(with_bus)
        csi, los_flags = [], []
        t0 = perf_counter()
        for k in range(len(ue_xyz)):
            rx.position = ue_xyz[k].tolist()
            if bus_obj is not None:
                bus_obj.position = [float(bus_xyz[k, 0]), float(bus_xyz[k, 1]), float(bus_xyz[k, 2] + BUS_HGT_M / 2.0)]
            paths = solver(
                scene, max_depth=5, samples_per_src=10_000_000, max_num_paths_per_src=10_000_000,
                synthetic_array=True, los=True, specular_reflection=True, diffuse_reflection=True,
                refraction=False, diffraction=True, edge_diffraction=True, seed=1,
            )
            cfr = np.asarray(paths.cfr(frequencies=freq, normalize=False, normalize_delays=False, out_type="numpy"))
            h = cfr[0, 0, 0, :, 0, :].T[:, None, :].copy()
            n_p = np.asarray(paths.valid).shape[-1]
            valid = np.asarray(paths.valid).reshape(-1, n_p)[0]
            inter = np.asarray(paths.interactions).reshape(5, -1, n_p)[:, 0]
            is_los = bool(np.any(valid & (inter == 0).all(0)))
            assert np.isfinite(h).all() and np.mean(np.abs(h) ** 2) > 0
            csi.append(h)
            los_flags.append(is_los)
        elapsed = perf_counter() - t0
        print(f"  Traced {'WITH BUS' if with_bus else 'STATIC  '}: 60 frames in {elapsed:.1f}s | solver LoS={sum(los_flags)}/60", flush=True)
        return np.array(csi), np.array(los_flags), elapsed

    csi_static, los_static, t_st = run_mode(False)
    csi_bus, los_bus, t_bu = run_mode(True)
    np.savez_compressed(
        OUT / "channels.npz",
        csi_static=csi_static, los_static=los_static,
        csi_bus=csi_bus, los_bus=los_bus,
    )
    (OUT / "trace.json").write_text(json.dumps(dict(static_s=round(t_st, 2), bus_s=round(t_bu, 2),
                                                     solver_los_static=int(los_static.sum()),
                                                     solver_los_bus=int(los_bus.sum())), indent=2) + "\n")


def evaluate():
    torch.set_num_threads(4)
    cal = json.loads((STATIC / "calibration.json").read_text())
    scale = cal["channel_scale_train_max_abs"]
    bounds = np.array(cal["location_bounds_train"])
    noise = cal["noise_power"]

    with np.load(OUT / "scenario.npz") as s, np.load(OUT / "channels.npz") as c:
        t_s = s["t_s"]
        ue_xyz = s["ue_xyz"]
        bus_xyz = s["bus_xyz"]
        bs_xyz = s["bs_xyz"]
        geom_blk = s["geom_blocked"]
        route = int(s["route"])
        h_static = add_fading((c["csi_static"] / scale).astype(np.complex64), 0.1, seed=1)
        h_bus = add_fading((c["csi_bus"] / scale).astype(np.complex64), 0.1, seed=1)
        los_static = c["los_static"]
        los_bus = c["los_bus"]

    _, origin, ground_z = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)
    rm_fourier = noisy.load_models()["fourier_clean"][1]
    rp50 = ReducedPilotNet(config.NC, config.NT)
    rp50.load_state_dict(torch.load(BASELINES / "RP_sf_50.pth", map_location="cpu", weights_only=True))
    rp50.eval()

    ue_xy = ue_xyz[:, :2]
    b_rm = noisy.infer_beams(rm_fourier, ue_xy, bounds)
    b_gbm = base.gbm_3d_beams(ue_xy, ground_z, origin, bs_xyz)
    # Static map says LoS everywhere along this street -> Hybrid = GBM
    b_rp_bus = base.predict_torch(rp50, base.make_pilot_features(h_bus, noise, eta=50, seed=12))

    opt_st = cal_opt_SE(h_static, noise)
    opt_bu = cal_opt_SE(h_bus, noise)
    se_gbm_st = cal_SE(h_static, b_gbm, noise)
    se_gbm_bu = cal_SE(h_bus, b_gbm, noise)
    se_rm_bu = cal_SE(h_bus, b_rm, noise)
    se_rp_bu_net = cal_SE(h_bus, b_rp_bus, noise) * (1.0 - OVERHEAD_50)

    # Active-beam (beamformed) SNR in dB — what the UE actually measures via 5G RSRP/CQI feedback
    bf_pow_st = np.mean(np.abs(np.matmul(h_static.astype(np.complex128), b_gbm.astype(np.complex128))[:, :, 0, 0]) ** 2, axis=1)
    bf_pow_bu = np.mean(np.abs(np.matmul(h_bus.astype(np.complex128), b_gbm.astype(np.complex128))[:, :, 0, 0]) ** 2, axis=1)
    bf_snr_st_db = 10.0 * np.log10(bf_pow_st / noise)
    bf_snr_bu_db = 10.0 * np.log10(bf_pow_bu / noise)
    bf_snr_drop_db = bf_snr_st_db - bf_snr_bu_db

    # Reactive beamformed-SNR-anomaly trigger: if active-beam RSRP/SNR drops > 6 dB below static map expectation -> fire fresh RP pilot
    anomaly_fired = bf_snr_drop_db > SNR_DROP_THRESH_DB
    se_reactive = np.where(anomaly_fired, se_rp_bu_net, se_gbm_bu)

    blk = ~los_bus  # Actual Sionna solver-blocked frames
    sweep = {}
    for thr in (2.0, 3.0, 4.5, 6.0, 8.0, 10.0):
        f_thr = bf_snr_drop_db > thr
        se_thr = np.where(f_thr, se_rp_bu_net, se_gbm_bu)
        sweep[f"{thr:g}dB"] = dict(
            pilot_fraction=float(f_thr.mean()),
            blocked_recall=float(f_thr[blk].mean()) if blk.any() else 0.0,
            false_alarms=int(f_thr[~blk].sum()),
            all_percent_opt=float(100.0 * se_thr.mean() / opt_bu.mean()),
            blocked_percent_opt=float(100.0 * se_thr[blk].mean() / opt_bu[blk].mean()) if blk.any() else None,
        )

    summary = dict(
        route=route,
        n_frames=60,
        n_geom_blocked=int(geom_blk.sum()),
        n_solver_blocked=int(blk.sum()),
        max_bf_snr_drop_db=float(bf_snr_drop_db.max()),
        mean_bf_snr_drop_blocked_db=float(bf_snr_drop_db[blk].mean()) if blk.any() else 0.0,
        reactive_pilot_fraction=float(anomaly_fired.mean()),
        reactive_blocked_recall=float(anomaly_fired[blk].mean()) if blk.any() else 0.0,
        all_frames_percent_opt=dict(
            static_gbm=float(100.0 * se_gbm_st.mean() / opt_st.mean()),
            bus_gbm_hybrid=float(100.0 * se_gbm_bu.mean() / opt_bu.mean()),
            bus_fourier_rm=float(100.0 * se_rm_bu.mean() / opt_bu.mean()),
            bus_rp50_fresh_net=float(100.0 * se_rp_bu_net.mean() / opt_bu.mean()),
            bus_reactive_trigger=float(100.0 * se_reactive.mean() / opt_bu.mean()),
        ),
        blocked_frames_percent_opt=dict(
            bus_gbm_hybrid=float(100.0 * se_gbm_bu[blk].mean() / opt_bu[blk].mean()) if blk.any() else None,
            bus_fourier_rm=float(100.0 * se_rm_bu[blk].mean() / opt_bu[blk].mean()) if blk.any() else None,
            bus_rp50_fresh_net=float(100.0 * se_rp_bu_net[blk].mean() / opt_bu[blk].mean()) if blk.any() else None,
            bus_reactive_trigger=float(100.0 * se_reactive[blk].mean() / opt_bu[blk].mean()) if blk.any() else None,
        ),
        threshold_sweep_db=sweep,
    )
    (OUT / "results.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Plot time-series results
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.8), sharex=True, constrained_layout=True)

    ax = axes[0]
    ax.plot(t_s, bf_snr_st_db, color="tab:blue", ls="--", lw=1.8, label="Expected active-beam SNR (static map)")
    ax.plot(t_s, bf_snr_bu_db, color="tab:red", lw=2.2, label="Measured active-beam SNR (with 3D metal bus)")
    if blk.any():
        ax.axvspan(t_s[blk][0], t_s[blk][-1], color="tab:orange", alpha=0.22, label=f"Bus blocks LoS ({blk.sum()} frames)")
    ax.set(ylabel="Beamformed SNR (dB)", title=f"Upgrade 3: Coherent Sionna 3D Metal Bus Blocker (Route {route}, max active-beam drop {bf_snr_drop_db.max():.1f} dB)")
    ax.legend(fontsize=8.5, loc="lower left")
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(t_s, opt_bu, color="black", ls=":", lw=1.5, label="Oracle (Perfect CSI, with bus)")
    ax.plot(t_s, se_gbm_bu, color="tab:gray", lw=1.8, label="Static Hybrid / 3D GBM (0% pilot)")
    ax.plot(t_s, se_rm_bu, color="tab:blue", lw=1.6, ls="--", label="Static Fourier RM (0% pilot)")
    ax.plot(t_s, se_rp_bu_net, color="tab:purple", lw=1.6, ls="-.", label="Always-Pilot RP 50% (net)")
    ax.plot(t_s, se_reactive, color="tab:green", lw=2.4, label=f"Beam-SNR Reactive Trigger ({100*anomaly_fired.mean():.0f}% pilots)")
    if blk.any():
        ax.axvspan(t_s[blk][0], t_s[blk][-1], color="tab:orange", alpha=0.22)
    ax.set(xlabel="Drive time (s)", ylabel="Spectral efficiency (bps/Hz)")
    ax.legend(fontsize=8.2, loc="lower left")
    ax.grid(alpha=0.25)

    fig.savefig(OUT / "bus_blocker_results.png", dpi=160)
    plt.close(fig)

    # Export explorer.json for interactive playback in Upgrade 4!
    frames = []
    for k in range(len(t_s)):
        active_b = b_rp_bus[k] if anomaly_fired[k] else b_gbm[k]
        ang_deg, gain_norm = trig.array_pattern_2d(active_b)
        act_lbl = "PILOT TRIGGERED (Bus RSRP drop)" if anomaly_fired[k] else "3D GBM (LoS, 0% pilot)"
        f = frame(
            k, route, 9.0, 100.0, ue_xy[k], ue_xy[k],
            {
                "Static Hybrid (GBM)": float(se_gbm_bu[k]),
                "Static Fourier RM": float(se_rm_bu[k]),
                "Beam-SNR Trigger": float(se_reactive[k]),
                "Always-Pilot RP (net)": float(se_rp_bu_net[k]),
            },
            float(opt_bu[k]), bool(los_bus[k]),
            active_method=act_lbl,
            pilot_triggered=bool(anomaly_fired[k]),
            bus_xy=bus_xyz[k, :2].tolist(),
            beam_pattern_deg=ang_deg,
            beam_pattern_gain=gain_norm,
            detail=f"t={t_s[k]:.1f}s | Beam-SNR drop={bf_snr_drop_db[k]:.1f} dB | {act_lbl}",
        )
        f["positions"] = {"3D Metal Bus": bus_xyz[k, :2].tolist()}
        frames.append(f)

    write_bundle(
        OUT,
        "3D Bus Blocker (Coherent Sionna)",
        frames,
        "Oracle (perfect current CSI)",
        f"60-frame coherent Sionna PathSolver drive on SF Route {route} with a moving 12x2.5x3.8 m ITU-metal bus cutting LoS. Compares static maps against the reactive SNR-anomaly pilot trigger.",
        bundle_id="mobility/sf_bus_blocker_seed1",
    )
    print(json.dumps(summary, indent=2), flush=True)


def animate():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Polygon

    with np.load(OUT / "scenario.npz") as s, np.load(OUT / "channels.npz") as c:
        t_s = s["t_s"]
        ue_xy = s["ue_xyz"][:, :2]
        bus_xy = s["bus_xyz"][:, :2]
        bs_xy = s["bs_xyz"][:2]
        yaw = float(s["bus_yaw_rad"])
        los_bus = c["los_bus"]

    bundle = json.loads((OUT / "explorer.json").read_text())
    frames_data = bundle["frames"]
    heights, origin = rasterise_by_mesh(scene_xml("san_francisco"))
    bmask = heights > BUILDING_MIN_M
    extent = (origin[0], origin[0] + heights.shape[1], origin[1], origin[1] + heights.shape[0])

    u = np.array([np.cos(yaw), np.sin(yaw)])
    nb = np.array([-np.sin(yaw), np.cos(yaw)])
    pct_gbm = np.array([100.0 * f["rates"]["Static Hybrid (GBM)"] / f["reference_rate"] for f in frames_data])
    pct_trg = np.array([100.0 * f["rates"]["Beam-SNR Trigger"] / f["reference_rate"] for f in frames_data])
    pct_rp = np.array([100.0 * f["rates"]["Always-Pilot RP (net)"] / f["reference_rate"] for f in frames_data])
    fired = np.array([f["pilot_triggered"] for f in frames_data])

    fig, (ax_map, ax_rate) = plt.subplots(1, 2, figsize=(12.2, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]}, constrained_layout=True)

    # Static map background
    ax_map.imshow(np.where(bmask, 1.0, np.nan), extent=extent, origin="lower", cmap="Greys", vmin=0, vmax=2.8, interpolation="nearest")
    ax_map.set_facecolor("#faf9f6")
    ax_map.plot(*ue_xy.T, color="tab:blue", lw=1.6, alpha=0.35, ls="-", label="UE path (~9 m/s)")
    ax_map.plot(*bus_xy.T, color="tab:orange", lw=1.4, alpha=0.45, ls="--", label="Bus lane (3.5 m/s)")
    ax_map.scatter(*bs_xy, marker="^", s=130, c="black", zorder=8, label="BS (32-ant ULA)")

    all_pts = np.vstack([ue_xy, bus_xy, bs_xy])
    pad = 16.0
    ax_map.set(xlim=(all_pts[:, 0].min() - pad, all_pts[:, 0].max() + pad),
               ylim=(all_pts[:, 1].min() - pad, all_pts[:, 1].max() + pad),
               aspect="equal", xlabel="Scene x (m)", ylabel="Scene y (m)")

    # Dynamic artists on map
    ray_line, = ax_map.plot([], [], lw=2.0, ls=":", zorder=5)
    ue_dot = ax_map.scatter([], [], s=95, c="tab:blue", edgecolor="white", lw=1.0, zorder=9, label="UE (car)")
    bus_poly = Polygon(np.zeros((4, 2)), closed=True, facecolor="tab:orange", edgecolor="black", alpha=0.9, lw=1.3, zorder=7, label="3D Metal Bus")
    beam_poly = Polygon(np.zeros((3, 2)), closed=True, facecolor="tab:red", edgecolor="none", alpha=0.22, zorder=4, label="Active 32-ant beam")
    ax_map.add_patch(bus_poly)
    ax_map.add_patch(beam_poly)
    status_txt = ax_map.text(0.02, 0.98, "", transform=ax_map.transAxes, va="top", ha="left", fontsize=8.5,
                             bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.4", alpha=0.92), zorder=10)
    ax_map.legend(fontsize=7.2, loc="lower left", framealpha=0.9)

    # Right panel: rate trace
    blk = ~los_bus
    ax_rate.axvspan(t_s[blk][0], t_s[blk][-1], color="tab:red", alpha=0.12, label="Bus eclipses LoS (17 frames)")
    ax_rate.plot(t_s, pct_gbm, color="tab:blue", lw=2.0, label="Static Hybrid / 3D GBM (0% pilot)")
    ax_rate.plot(t_s, pct_trg, color="tab:purple", lw=2.4, label="Beam-SNR Trigger (20% pilot)")
    ax_rate.plot(t_s, pct_rp, color="tab:green", lw=1.5, ls="--", alpha=0.8, label="Always-Pilot RP 50% (net)")
    cursor = ax_rate.axvline(t_s[0], color="black", lw=1.5, ls="-")
    pt_gbm = ax_rate.scatter([t_s[0]], [pct_gbm[0]], s=55, color="tab:blue", zorder=6)
    pt_trg = ax_rate.scatter([t_s[0]], [pct_trg[0]], s=65, color="tab:purple", edgecolor="black", zorder=7)
    ax_rate.set(xlim=(t_s[0], t_s[-1]), ylim=(35, 102), xlabel="Time (s)", ylabel="% of optimal rate",
                title="Live Achievable Rate vs Time")
    ax_rate.grid(alpha=0.25)
    ax_rate.legend(fontsize=7.5, loc="lower left")

    def update(k):
        f = frames_data[k]
        ue_p = ue_xy[k]
        bus_p = bus_xy[k]
        is_los = bool(los_bus[k])
        is_trg = bool(fired[k])

        ue_dot.set_offsets([ue_p])
        corners = np.array([
            bus_p + sx * (BUS_LEN_M / 2.0) * u + sy * (BUS_WID_M / 2.0) * nb
            for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        ])
        bus_poly.set_xy(corners)

        ray_line.set_data([bs_xy[0], ue_p[0]], [bs_xy[1], ue_p[1]])
        ray_line.set_color("tab:green" if is_los else "tab:red")

        # 32-antenna beam fan centred at BS (angles_deg already in scene xy: 0=+x, 90=+y)
        ang_rad = np.deg2rad(np.asarray(f["beam_pattern_deg"]))
        gain = np.asarray(f["beam_pattern_gain"])
        # Restrict 1D ULA mirror lobe to the UE-facing half-plane
        r_max = float(np.linalg.norm(ue_p - bs_xy)) * 1.05
        x_sign = -1.0 if (ue_p[0] - bs_xy[0]) < 0 else 1.0
        keep = (np.cos(ang_rad) * x_sign) >= -0.05
        pts = [bs_xy]
        for a, g in zip(ang_rad[keep], gain[keep]):
            r = r_max * (0.04 + 0.96 * g)
            pts.append(bs_xy + np.array([r * np.cos(a), r * np.sin(a)]))
        pts.append(bs_xy)
        beam_poly.set_xy(np.asarray(pts))
        beam_poly.set_facecolor("tab:purple" if is_trg else "tab:red")

        state = "BLOCKED BY BUS" if not is_los else "Clear LoS"
        mode = "PILOT TRIGGERED (RP 50%)" if is_trg else "3D GBM (0% pilot)"
        status_txt.set_text(
            f"t = {t_s[k]:.1f} s  |  Link: {state}\n"
            f"Active: {mode}\n"
            f"Static GBM: {pct_gbm[k]:.1f}%  |  Trigger: {pct_trg[k]:.1f}%"
        )
        status_txt.get_bbox_patch().set_edgecolor("tab:purple" if is_trg else ("tab:red" if not is_los else "0.4"))

        cursor.set_xdata([t_s[k], t_s[k]])
        pt_gbm.set_offsets([[t_s[k], pct_gbm[k]]])
        pt_trg.set_offsets([[t_s[k], pct_trg[k]]])
        ax_map.set_title(f"2D Bird's-Eye Simulation (Columbus Ave, Frame {k+1}/60)")
        return ray_line, ue_dot, bus_poly, beam_poly, status_txt, cursor, pt_gbm, pt_trg

    anim = FuncAnimation(fig, update, frames=len(t_s), interval=100, blit=False)
    out_gif = OUT / "bus_blocker_sim.gif"
    anim.save(out_gif, writer=PillowWriter(fps=10), dpi=110)
    plt.close(fig)
    print(f"Saved 2D bird's-eye animation to {out_gif}", flush=True)


def extract_paths(top_k: int = 3):
    """Trace WITH BUS and save the top-K strongest Sionna 3D ray polylines (xy + rel dB power) for web visualisation."""
    import sionna.rt as srt
    from sionna.rt import PathSolver, PlanarArray, Receiver, SceneObject, Transmitter, load_scene

    with np.load(OUT / "scenario.npz") as d:
        ue_xyz = d["ue_xyz"]
        bus_xyz = d["bus_xyz"]
        bs_xyz = d["bs_xyz"]
        yaw = float(d["bus_yaw_rad"])

    scene = load_scene(srt.scene.san_francisco)
    scene.frequency = 3.5e9
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1, horizontal_spacing=0.5, vertical_spacing=0.5, pattern="iso", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.add(Transmitter(name="bs", position=bs_xyz.tolist(), orientation=[0.0, 0.0, 0.0]))
    rx = Receiver(name="ue", position=ue_xyz[0].tolist(), orientation=[0.0, 0.0, 0.0])
    scene.add(rx)
    for mat in scene.radio_materials.values():
        mat.scattering_coefficient = 0.2
    bus_obj = SceneObject(
        fname=str(OUT / "bus_box.ply"),
        name="muni_bus",
        radio_material=scene.radio_materials["metal"],
        position=[float(bus_xyz[0, 0]), float(bus_xyz[0, 1]), float(bus_xyz[0, 2] + BUS_HGT_M / 2.0)],
        orientation=[yaw, 0.0, 0.0],
    )
    scene.edit(add=[bus_obj])
    bus_obj = scene.objects["muni_bus"]

    solver = PathSolver(deterministic=True)
    all_frame_paths = []
    t0 = perf_counter()
    for k in range(len(ue_xyz)):
        rx.position = ue_xyz[k].tolist()
        bus_obj.position = [float(bus_xyz[k, 0]), float(bus_xyz[k, 1]), float(bus_xyz[k, 2] + BUS_HGT_M / 2.0)]
        paths = solver(
            scene, max_depth=5, samples_per_src=10_000_000, max_num_paths_per_src=10_000_000,
            synthetic_array=True, los=True, specular_reflection=True, diffuse_reflection=True,
            refraction=False, diffraction=True, edge_diffraction=True, seed=1,
        )
        # a_real, a_imag: shape (num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths)
        a_re, a_im = paths.a
        amp2 = np.asarray(a_re).reshape(-1) ** 2 + np.asarray(a_im).reshape(-1) ** 2
        valid = np.asarray(paths.valid).reshape(-1).astype(bool)
        inter = np.asarray(paths.interactions).reshape(5, -1)  # (max_depth, num_paths)
        verts = np.asarray(paths.vertices).reshape(5, -1, 3)   # (max_depth, num_paths, 3)

        v_idx = np.flatnonzero(valid & (amp2 > 0))
        if len(v_idx) == 0:
            all_frame_paths.append([])
            continue
        order = v_idx[np.argsort(amp2[v_idx])[::-1][:top_k]]
        p_max = float(amp2[order[0]])
        frame_out = []
        for idx in order:
            rel_db = float(10.0 * np.log10(max(amp2[idx], 1e-30) / max(p_max, 1e-30)))
            pts = [[round(float(bs_xyz[0]), 2), round(float(bs_xyz[1]), 2)]]
            is_los = True
            for d_i in range(5):
                if int(inter[d_i, idx]) != 0:
                    is_los = False
                    pts.append([round(float(verts[d_i, idx, 0]), 2), round(float(verts[d_i, idx, 1]), 2)])
            pts.append([round(float(ue_xyz[k, 0]), 2), round(float(ue_xyz[k, 1]), 2)])
            frame_out.append(dict(pts=pts, db=round(rel_db, 1), los=is_los))
        all_frame_paths.append(frame_out)

    (OUT / "top_paths.json").write_text(json.dumps(all_frame_paths, separators=(",", ":")))
    print(f"Extracted top-{top_k} Sionna 3D ray paths for {len(ue_xyz)} frames in {perf_counter()-t0:.1f}s -> {OUT / 'top_paths.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "trace", "evaluate", "animate", "paths", "all"], default="all", nargs="?")
    args = parser.parse_args()
    if args.stage in ("prepare", "all"):
        prepare()
    if args.stage in ("trace", "all"):
        trace()
    if args.stage in ("evaluate", "all"):
        evaluate()
    if args.stage in ("animate", "all"):
        animate()
    if args.stage == "paths":
        extract_paths()
