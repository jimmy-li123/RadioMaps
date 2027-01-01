"""Export compact static web assets (web/data/) for the HTML/JS Multi-Band & Multi-City MGAP Explorer.

Exports:
  - sf_map.png + munich_map.png (crisp height-shaded building rasters)
  - scene.json (both SF and Munich scene metadata, routes, training dots, 2 m height grids)
  - experiments.json (8 curated experiments including [3.5 GHz | 28 GHz] paired bands on
    Static RM & Bus Blocker, Upgrade 7's 30 s Closed-Loop Hero Drive, and Upgrade 6B Munich)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from models.radio_map import RadioMapNet
from models.reduced_pilot import ReducedPilotNet
from scripts.checks.compare_sionna_scenes import BUILDING_MIN_M, rasterise_by_mesh, scene_xml
from scripts.checks.los_ring_maps import los_with_terrain
from scripts.checks.munich_overlay import GROUND_MAX_M, munich_xml, rasterise as rasterise_munich
from scripts.checks.sf_road_trajectories import SCENE_DIR, build_graph
from scripts.experiments import evaluate_mobility_sf_noisy as noisy
from scripts.experiments import evaluate_sf_baselines as base
from scripts.experiments import evaluate_sf_loren_and_trigger as loren
from scripts.experiments import evaluate_sf_mmwave_28ghz as mm28
from scripts.experiments import evaluate_sf_trigger_robustness as trig
from scripts.experiments.ablate_sf_radio_map import FourierRadioMapNet, WiderRadioMapNet
from scripts.experiments.check_sf_rigour_and_physics import PhysicsFourierRadioMapNet
from scripts.experiments.train_sf_final_rm import build_phys_tensor
from utils.metrics import add_fading, cal_SE, cal_opt_SE, normalise_V
from utils.sf_explorer_data import discover, read_npz
from utils.tracking import gnss_correlated_noise

WEB_DATA = ROOT / "web" / "data"
OVERHEAD_50 = 1.0 / 21.0
OVERHEAD_100 = 2.0 / 21.0

CURATED_SF_3P5 = [
    dict(
        id="static_ablation",
        match_key="static/sf_rm_ablation_seed1",
        tab="1. Static RM",
        title="Static Radio Map Ablation",
        unit="User",
        chosen="Fourier (clean)",
        chosen_28ghz="Hybrid (0% pilot)",
        chosen_munich="Hybrid (0% pilot)",
        summary="Compares Baseline MLP, Wider MLP, Fourier MLP, and 3D GBM on 300 stationary road users.",
    ),
    dict(
        id="gps_independent",
        match_key="mobility/sf_noisy_r200_seed1:2m Independent GPS (Kalman)",
        tab="2. GPS: Independent",
        title="Noisy GPS — Independent Jumps (Kalman)",
        unit="Trial",
        chosen=None,
        summary="Tests beam tracking when raw 2 m GPS jumps randomly every report and a 2D Kalman filter predicts the car's motion.",
    ),
    dict(
        id="gps_correlated",
        match_key="mobility/sf_noisy_r200_seed1:2m Correlated GNSS (road-snapped)",
        tab="3. GPS: Correlated",
        title="Noisy GNSS — Smooth Drift, Road-Snapped",
        unit="Trial",
        chosen=None,
        summary="Tests realistic smooth-drifting 2 m GNSS snapped onto OSM roads and advanced by vehicle speed.",
    ),
    dict(
        id="baselines_pilots",
        match_key="mobility/sf_baselines_seed1",
        tab="4. Baselines vs Pilots",
        title="Radio Maps vs Reduced-Pilot Baselines (2 m GNSS)",
        unit="Trial",
        chosen="Hybrid (road-snap)",
        summary="Compares Fourier RM, Hybrid (3D GBM/RM), stale Reduced-Pilot (RP), and fresh Integration under 2 m correlated GNSS.",
    ),
    dict(
        id="mgap_turns",
        match_key="mobility/sf_trigger_robustness_seed1",
        tab="5. MGAP: Turn Trigger",
        title="MGAP Proactive Beam-Divergence Trigger (2 m GNSS)",
        unit="Trial",
        chosen="MGAP Turn Trigger",
        chosen_munich="MGAP Turn Trigger (RP 100%)",
        summary="Fires a fresh pilot only when candidate OSM positions diverge in beam space.",
    ),
    dict(
        id="mgap_bus",
        match_key="mobility/sf_bus_blocker_seed1",
        tab="6. MGAP: Bus Blocker",
        title="MGAP Reactive Beam-SNR Trigger (3D Metal Bus)",
        unit="Frame",
        chosen="MGAP Bus Trigger",
        chosen_28ghz="MGAP Bus Trigger",
        summary="60-frame coherent Sionna drive where a moving 12 m metal bus cuts LoS; triggers a fresh pilot on active-beam SNR drop.",
    ),
    dict(
        id="mgap_closed_loop",
        match_key="mobility/sf_closed_loop_seed1",
        tab="7. 30s Closed-Loop",
        title="Closed-Loop 30 s City Drives (Particle Filter + Unified MGAP)",
        unit="Frame",
        chosen="Unified MGAP (RP 100%)",
        summary="3 continuous 30 s SF drives combining a 60-particle OSM tracker with Adaptive 0.5↔2 Hz GNSS, proactive Turn Trigger, and Friis-adjusted Hysteresis 3D Bus Trigger (~9.4% pilots).",
    ),
]

_RATE_RENAMES = {
    "Map-Disagreement Trigger": "MGAP Turn Trigger",
    "Beam-SNR Trigger": "MGAP Bus Trigger",
    "Baseline RM (2-16-128, noisy)": "Baseline (noisy)",
    "RM (2-16-128, clean)": "Baseline (clean)",
    "RM (2-16-128, clean + bal-SNR)": "Baseline (bal-SNR)",
    "Wider MLP (2-128-256, clean)": "Wider MLP (clean)",
    "Fourier MLP (noisy)": "Fourier (noisy)",
    "Fourier MLP (clean)": "Fourier (clean)",
    "Fourier MLP (clean + bal-SNR)": "Fourier (bal-SNR)",
}


def _rename_rate_key(name: str) -> str:
    return _RATE_RENAMES.get(name, name)


def _cone_from_pattern(ang_a: np.ndarray, gain_a: np.ndarray, target: np.ndarray, bs_xy: np.ndarray, dz_m: float = 23.5) -> tuple[float, float] | None:
    rel = target - bs_xy
    x_sign = -1.0 if rel[0] < 0 else 1.0
    keep = (np.cos(np.deg2rad(ang_a)) * x_sign) >= -0.05
    ang_k = ang_a[keep]
    gain_k = gain_a[keep]
    if len(ang_k) < 3:
        return None
    peak_i = int(np.argmax(gain_k))
    peak_deg = float(ang_k[peak_i])
    above = np.flatnonzero(gain_k >= 0.5 * float(gain_k[peak_i]))
    if len(above) >= 2:
        diffs = np.abs(((ang_k[above] - peak_deg + 180.0) % 360.0) - 180.0)
        near = diffs[diffs <= 25.0]
        hw = float(max(near.max(), 2.2)) if len(near) else 3.0
    else:
        hw = 2.8

    # Exact 3D ULA cone de-projection onto the UE's elevation plane (bs_z - ue_z ~= 23.5 m):
    # array_pattern_2d evaluated u_y = sin(phi_2d) at elev=0; at elev angle cos_el = r2d / r3d,
    # the true azimuth on the UE's elevation cone satisfies sin(phi_true) = u_y / cos_el.
    r2d = float(np.hypot(rel[0], rel[1]))
    if r2d > 1.0 and dz_m > 0.0:
        cos_el = r2d / float(np.hypot(r2d, dz_m))
        u_y = float(np.sin(np.deg2rad(peak_deg)))
        if abs(u_y) <= cos_el + 1e-6:
            phi_abs = float(np.rad2deg(np.arcsin(np.clip(u_y / cos_el, -1.0, 1.0))))
            peak_deg = phi_abs if x_sign >= 0 else (180.0 - phi_abs if phi_abs >= 0 else -180.0 - phi_abs)
            hw = hw / max(cos_el, 0.35)

    return round(peak_deg, 2), round(min(max(hw, 2.2), 18.0), 2)


def _extract_beam_cone(frame: dict, bs_xy: np.ndarray) -> tuple[float, float] | None:
    ang = frame.get("beam_pattern_deg")
    gain = frame.get("beam_pattern_gain")
    if not ang or not gain:
        return None
    return _cone_from_pattern(
        np.asarray(ang, dtype=float), np.asarray(gain, dtype=float),
        np.asarray(frame["target_xy"], dtype=float), bs_xy,
    )


def _save_map_png(heights: np.ndarray, origin: np.ndarray, bmask: np.ndarray, bs_xy: np.ndarray, pad: float, out_png: Path):
    x0 = max(int(np.floor(bs_xy[0] - pad - origin[0])), 0)
    x1 = min(int(np.ceil(bs_xy[0] + pad - origin[0])), heights.shape[1])
    y0 = max(int(np.floor(bs_xy[1] - pad - origin[1])), 0)
    y1 = min(int(np.ceil(bs_xy[1] + pad - origin[1])), heights.shape[0])
    crop_h = heights[y0:y1, x0:x1]
    crop_b = bmask[y0:y1, x0:x1]
    img_h, img_w = crop_b.shape
    rgba = np.zeros((img_h, img_w, 4), dtype=np.uint8)
    b_flip = crop_b[::-1, :]
    h_flip = np.clip(crop_h[::-1, :], 0.0, 60.0)
    shade = np.clip(212 - (h_flip / 60.0) * 55.0, 150, 212).astype(np.uint8)
    rgba[b_flip, 0] = shade[b_flip]
    rgba[b_flip, 1] = (shade[b_flip] * 0.99).astype(np.uint8)
    rgba[b_flip, 2] = (shade[b_flip] * 1.02).clip(0, 255).astype(np.uint8)
    rgba[b_flip, 3] = 255
    Image.fromarray(rgba, mode="RGBA").save(out_png, optimize=True)
    h_2m = np.where(crop_b[::2, ::2], np.rint(crop_h[::2, ::2]).astype(int), 0)
    extent = [float(origin[0] + x0), float(origin[0] + x1), float(origin[1] + y0), float(origin[1] + y1)]
    return extent, h_2m


def _build_static_28ghz_frames(heights, origin, ground_z, bs_xyz):
    d28 = ROOT / "outputs/mmwave_28ghz/static"
    cal = json.loads((d28 / "calibration.json").read_text())
    scale, noise = cal["channel_scale_train_max_abs"], cal["noise_power"]
    bounds = np.array(cal["location_bounds_train"])
    pos = read_npz(ROOT / "outputs/static/sf_r200_seed1_n1000/positions.npz")
    te = pos["split"] == "test"
    xy_te = pos["xyz"][te, :2]
    h_te = add_fading((np.load(d28 / "CSI_raw.npy")[te] / scale).astype(np.complex64), 0.1, seed=1)
    los_te = np.load(d28 / "LoS.npy")[te]
    opt_te = cal_opt_SE(h_te, noise)

    x_norm = torch.as_tensor(((xy_te - bounds[0]) / (bounds[1] - bounds[0])).astype(np.float32))
    x_phys = torch.as_tensor(build_phys_tensor(xy_te, bounds, bs_xyz, heights, origin, ground_z))

    def load_eval(cls, fname, x_in):
        m = cls(config.NC, config.NT)
        m.load_state_dict(torch.load(d28 / fname, map_location="cpu", weights_only=True))
        m.eval()
        with torch.no_grad():
            b = normalise_V(m(x_in).numpy())
        return b, cal_SE(h_te, b, noise)

    _, se_base = load_eval(RadioMapNet, "baseline.pth", x_norm)
    _, se_wide = load_eval(WiderRadioMapNet, "wider_mlp.pth", x_norm)
    b_four, se_four = load_eval(FourierRadioMapNet, "fourier_clean.pth", x_norm)
    _, se_fpg = load_eval(PhysicsFourierRadioMapNet, "fourier_physics_gps_aug.pth", x_phys)
    b_gbm = base.gbm_3d_beams(xy_te, ground_z, origin, bs_xyz)
    se_gbm = cal_SE(h_te, b_gbm, noise)
    geom_los = los_with_terrain(bs_xyz, xy_te, ground_z + heights, ground_z, origin).astype(bool)
    se_hyb = np.where(geom_los, se_gbm, se_four)

    rp50 = ReducedPilotNet(config.NC, config.NT)
    rp50.load_state_dict(torch.load(d28 / "RP_28ghz_50.pth", map_location="cpu", weights_only=True))
    rp50.eval()
    b_rp = base.predict_torch(rp50, mm28.make_cdm_pilot_features(h_te, noise, eta=50, seed=12))
    se_rp = cal_SE(h_te, b_rp, noise) * (1.0 - OVERHEAD_50)

    rp100 = ReducedPilotNet(config.NC, config.NT)
    rp100.load_state_dict(torch.load(d28 / "RP_28ghz_100.pth", map_location="cpu", weights_only=True))
    rp100.eval()
    b_rp100 = base.predict_torch(rp100, mm28.make_cdm_pilot_features(h_te, noise, eta=100, seed=12))
    se_rp100 = cal_SE(h_te, b_rp100, noise) * (1.0 - (2.0 / 21.0))

    frames = []
    for k in range(len(xy_te)):
        ang_d, g_n = trig.array_pattern_2d(b_four[k])
        cone = _cone_from_pattern(np.asarray(ang_d), np.asarray(g_n), xy_te[k], bs_xyz[:2])
        item = dict(
            a=int(k), r=None, sp=0.0, ag=0.0,
            s=[round(float(xy_te[k, 0]), 2), round(float(xy_te[k, 1]), 2)],
            t=[round(float(xy_te[k, 0]), 2), round(float(xy_te[k, 1]), 2)],
            ref=round(float(opt_te[k]), 4), los=bool(los_te[k]),
            rates={
                "Baseline (noisy)": round(float(se_base[k]), 4),
                "Wider MLP (clean)": round(float(se_wide[k]), 4),
                "Fourier (clean)": round(float(se_four[k]), 4),
                "Fourier+Phys+GPS": round(float(se_fpg[k]), 4),
                "3D GBM": round(float(se_gbm[k]), 4),
                "Hybrid (0% pilot)": round(float(se_hyb[k]), 4),
                "RP 50% (CDM net)": round(float(se_rp[k]), 4),
                "RP 100% (CDM net)": round(float(se_rp100[k]), 4),
            },
        )
        if cone is not None:
            item["beam"] = [cone[0], cone[1]]
        frames.append(item)
    return frames


def _upa_beam_cone(v_k, ant_norm_pos, ue_xyz, bs_xyz):
    """Azimuth 3 dB cone for a 2D UPA beam evaluated at the user's 3D elevation."""
    v = np.asarray(v_k[0, :, 0], dtype=np.complex128)
    d = ue_xyz - bs_xyz
    horiz = float(np.hypot(d[0], d[1]))
    el = float(np.arctan2(d[2], max(horiz, 1e-6)))
    cos_el, sin_el = np.cos(el), np.sin(el)
    az_grid = np.linspace(-np.pi / 2.0, np.pi / 2.0, 361)
    # Matching steering convention: channel phase = +2pi (p_y cos(el) sin(az) + p_z sin(el))
    phase = 2.0 * np.pi * (
        ant_norm_pos[:, 1:2] * (cos_el * np.sin(az_grid)[None, :])
        + ant_norm_pos[:, 2:3] * sin_el
    )
    af = np.abs(np.exp(1j * phase).T @ v) ** 2
    pk = float(af.max())
    if pk <= 0.0:
        return None
    gn = af / pk
    # Peak half-plane: match true user side (+x or -x) for the y-z array mirror ambiguity
    pk_az = float(az_grid[int(np.argmax(gn))])
    above = gn >= 0.5
    half_bw = max(float(np.rad2deg(np.ptp(az_grid[above]))) * 0.5, 2.0) if above.any() else 6.0
    world_az = pk_az if d[0] >= 0.0 else (np.pi - pk_az)
    return [round(float(np.rad2deg(world_az)), 1), round(half_bw, 1)]


def _build_static_28ghz_upa_frames(heights, origin, ground_z, bs_xyz):
    """Export per-user static 28 GHz 2D UPA scaling frames (4x8, 8x8, 8x16; clean & 2 m GPS)."""
    from scripts.experiments import evaluate_sf_upa_scaling_28ghz as upa

    upa_root = ROOT / "outputs/mmwave_28ghz/upa_scaling"
    if not (upa_root / "summary.json").exists():
        return None

    pos = read_npz(ROOT / "outputs/static/sf_r200_seed1_n1000/positions.npz")
    te = pos["split"] == "test"
    xyz_te = pos["xyz"][te]
    xy_te = xyz_te[:, :2]
    surface = ground_z + heights
    out = {}

    for tag in ("4x8", "8x8", "8x16"):
        arr_dir = upa_root / tag
        if not (arr_dir / "calibration.json").exists():
            continue
        r, c = upa.parse_array_spec(tag)
        nt = r * c
        cal = json.loads((arr_dir / "calibration.json").read_text())
        scale, noise = cal["channel_scale_train_max_abs"], cal["noise_power"]
        bounds = np.array(cal["location_bounds_train"], dtype=float)
        ant_norm_pos = np.load(arr_dir / "ant_norm_pos.npy")

        h_te = add_fading((np.load(arr_dir / "CSI_raw.npy")[te] / scale).astype(np.complex64), 0.1, seed=1)
        los_te = np.load(arr_dir / "LoS.npy")[te]
        opt_te = cal_opt_SE(h_te, noise)

        hidden = 256 if nt <= 32 else (384 if nt <= 64 else 512)
        rm_clean = FourierRadioMapNet(Nc=config.NC, Nt=nt, num_freqs=6, hidden=hidden)
        rm_clean.load_state_dict(torch.load(arr_dir / "fourier_rm_clean.pt", map_location="cpu", weights_only=True))
        rm_clean.eval()

        rm_aug = FourierRadioMapNet(Nc=config.NC, Nt=nt, num_freqs=6, hidden=hidden)
        rm_aug.load_state_dict(torch.load(arr_dir / "fourier_rm_gps2m.pt", map_location="cpu", weights_only=True))
        rm_aug.eval()

        rp50 = upa.ReducedPilotUPANet(r, c, nc=config.NC)
        rp50.load_state_dict(torch.load(arr_dir / "rp50_upa.pt", map_location="cpu", weights_only=True))
        rp50.eval()

        rp100 = upa.ReducedPilotUPANet(r, c, nc=config.NC)
        rp100.load_state_dict(torch.load(arr_dir / "rp100_upa.pt", map_location="cpu", weights_only=True))
        rp100.eval()

        ov50 = upa.pilot_overhead(nt, 50)
        ov100 = upa.pilot_overhead(nt, 100)
        v_rp50 = upa._predict_beams(rp50, upa.make_upa_cdm_pilot_features(h_te, noise, r, c, eta=50, seed=999))
        v_rp100 = upa._predict_beams(rp100, upa.make_upa_cdm_pilot_features(h_te, noise, r, c, eta=100, seed=999))
        se_rp50 = cal_SE(h_te, v_rp50, noise) * (1.0 - ov50)
        se_rp100 = cal_SE(h_te, v_rp100, noise) * (1.0 - ov100)

        # Clean 0 m GPS
        xn_c = ((xy_te - bounds[0]) / (bounds[1] - bounds[0])).astype(np.float32)
        gl_c = los_with_terrain(bs_xyz, xy_te, surface, ground_z, origin).astype(bool)
        v_gbm_c = upa.gbm_3d_upa_beams(xy_te, ground_z, origin, bs_xyz, ant_norm_pos)
        v_rm_c = upa._predict_beams(rm_clean, xn_c)
        v_hyb_c = np.where(gl_c[:, None, None, None], v_gbm_c, v_rm_c)
        se_gbm_c = cal_SE(h_te, v_gbm_c, noise)
        se_rm_c = cal_SE(h_te, v_rm_c, noise)
        se_hyb_c = cal_SE(h_te, v_hyb_c, noise)

        frames_c = []
        for k in range(len(xy_te)):
            cone = _upa_beam_cone(v_hyb_c[k], ant_norm_pos, xyz_te[k], bs_xyz)
            item = dict(
                a=int(k), r=None, sp=0.0, ag=0.0,
                s=[round(float(xy_te[k, 0]), 2), round(float(xy_te[k, 1]), 2)],
                t=[round(float(xy_te[k, 0]), 2), round(float(xy_te[k, 1]), 2)],
                ref=round(float(opt_te[k]), 4), los=bool(los_te[k]),
                rates={
                    "3D UPA GBM": round(float(se_gbm_c[k]), 4),
                    "Fourier RM (0% pilot)": round(float(se_rm_c[k]), 4),
                    "Hybrid MGAP (0% pilot)": round(float(se_hyb_c[k]), 4),
                    f"RP 50% ({100*ov50:.1f}% ov)": round(float(se_rp50[k]), 4),
                    f"RP 100% ({100*ov100:.1f}% ov)": round(float(se_rp100[k]), 4),
                },
            )
            if cone is not None:
                item["beam"] = cone
            frames_c.append(item)
        out[f"{tag}_clean"] = frames_c

        # Realistic 2 m GPS noise (exact 3-seed average matching summary.json; seed-1 reported pos shown on map)
        se_gbm_n, se_rm_n, se_hyb_n = [], [], []
        xy_rep_s1, v_hyb_s1 = None, None
        for s in upa.GPS_NOISE_SEEDS:
            rng = np.random.default_rng(100 + s)
            xy_n = xy_te + rng.normal(0.0, upa.GPS_SIGMA_M / np.sqrt(2.0), xy_te.shape)
            xn_n = ((xy_n - bounds[0]) / (bounds[1] - bounds[0])).astype(np.float32)
            gl_n = los_with_terrain(bs_xyz, xy_n, surface, ground_z, origin).astype(bool)
            v_gn = upa.gbm_3d_upa_beams(xy_n, ground_z, origin, bs_xyz, ant_norm_pos)
            v_rn = upa._predict_beams(rm_aug, xn_n)
            v_hn = np.where(gl_n[:, None, None, None], v_gn, v_rn)
            se_gbm_n.append(cal_SE(h_te, v_gn, noise))
            se_rm_n.append(cal_SE(h_te, v_rn, noise))
            se_hyb_n.append(cal_SE(h_te, v_hn, noise))
            if s == 1:
                xy_rep_s1, v_hyb_s1 = xy_n, v_hn
        se_gbm_n = np.mean(se_gbm_n, axis=0)
        se_rm_n = np.mean(se_rm_n, axis=0)
        se_hyb_n = np.mean(se_hyb_n, axis=0)

        frames_n = []
        for k in range(len(xy_te)):
            cone = _upa_beam_cone(v_hyb_s1[k], ant_norm_pos, xyz_te[k], bs_xyz)
            item = dict(
                a=int(k), r=None, sp=0.0, ag=0.0,
                s=[round(float(xy_rep_s1[k, 0]), 2), round(float(xy_rep_s1[k, 1]), 2)],
                t=[round(float(xy_te[k, 0]), 2), round(float(xy_te[k, 1]), 2)],
                ref=round(float(opt_te[k]), 4), los=bool(los_te[k]),
                rates={
                    "3D UPA GBM": round(float(se_gbm_n[k]), 4),
                    "Fourier RM (GPS-Aug)": round(float(se_rm_n[k]), 4),
                    "Hybrid MGAP (0% pilot)": round(float(se_hyb_n[k]), 4),
                    f"RP 50% ({100*ov50:.1f}% ov)": round(float(se_rp50[k]), 4),
                    f"RP 100% ({100*ov100:.1f}% ov)": round(float(se_rp100[k]), 4),
                },
            )
            if cone is not None:
                item["beam"] = cone
            frames_n.append(item)
        out[f"{tag}_gps2m"] = frames_n

    return out if out else None


def _build_bus_28ghz_frames(heights, origin, ground_z, bs_xyz, bus_top_paths):
    d28 = ROOT / "outputs/mmwave_28ghz/static"
    cal = json.loads((d28 / "calibration.json").read_text())
    scale, noise = cal["channel_scale_train_max_abs"], cal["noise_power"]
    bounds = np.array(cal["location_bounds_train"])

    with np.load(ROOT / "outputs/mobility/sf_bus_blocker_seed1/scenario.npz") as s, \
         np.load(ROOT / "outputs/mmwave_28ghz/bus_blocker/channels_bus_28ghz.npz") as c:
        ue_xy = s["ue_xyz"][:, :2]
        bus_xy = s["bus_xyz"][:, :2]
        h_st = add_fading((c["csi_static"] / scale).astype(np.complex64), 0.1, seed=1)
        h_bu = add_fading((c["csi_bus"] / scale).astype(np.complex64), 0.1, seed=1)
        los_bu = c["los_bus"]

    rm_four = FourierRadioMapNet(config.NC, config.NT)
    rm_four.load_state_dict(torch.load(d28 / "fourier_clean.pth", map_location="cpu", weights_only=True))
    rm_four.eval()
    rp50 = ReducedPilotNet(config.NC, config.NT)
    rp50.load_state_dict(torch.load(d28 / "RP_28ghz_50.pth", map_location="cpu", weights_only=True))
    rp50.eval()

    b_gbm = base.gbm_3d_beams(ue_xy, ground_z, origin, bs_xyz)
    b_rm = noisy.infer_beams(rm_four, ue_xy, bounds)
    b_rp = base.predict_torch(rp50, mm28.make_cdm_pilot_features(h_bu, noise, eta=50, seed=12))

    opt_bu = cal_opt_SE(h_bu, noise)
    se_gbm = cal_SE(h_bu, b_gbm, noise)
    se_rm = cal_SE(h_bu, b_rm, noise)
    se_rp = cal_SE(h_bu, b_rp, noise) * (1.0 - OVERHEAD_50)

    p_st = np.mean(np.abs(np.matmul(h_st.astype(np.complex128), b_gbm.astype(np.complex128))[:, :, 0, 0]) ** 2, axis=1)
    p_bu = np.mean(np.abs(np.matmul(h_bu.astype(np.complex128), b_gbm.astype(np.complex128))[:, :, 0, 0]) ** 2, axis=1)
    drop_db = 10.0 * np.log10(np.maximum(p_st, 1e-30) / np.maximum(p_bu, 1e-30))
    fired = drop_db > 4.5  # Optimal 28 GHz threshold (94.1% recall, 1 false alarm, beats Always-Pilot!)
    se_trg = np.where(fired, se_rp, se_gbm)

    frames = []
    for k in range(len(ue_xy)):
        act_b = b_rp[k] if fired[k] else b_gbm[k]
        ang_d, g_n = trig.array_pattern_2d(act_b)
        cone = _cone_from_pattern(np.asarray(ang_d), np.asarray(g_n), ue_xy[k], bs_xyz[:2])
        item = dict(
            a=int(k), r=61, sp=9.0, ag=100.0,
            s=[round(float(ue_xy[k, 0]), 2), round(float(ue_xy[k, 1]), 2)],
            t=[round(float(ue_xy[k, 0]), 2), round(float(ue_xy[k, 1]), 2)],
            ref=round(float(opt_bu[k]), 4), los=bool(los_bu[k]),
            act="PILOT TRIGGERED (28 GHz RSRP drop)" if fired[k] else "3D GBM (LoS, 0% pilot)",
            trg=bool(fired[k]),
            bus=[round(float(bus_xy[k, 0]), 2), round(float(bus_xy[k, 1]), 2)],
            rates={
                "Static Hybrid (GBM)": round(float(se_gbm[k]), 4),
                "Static Fourier RM": round(float(se_rm[k]), 4),
                "MGAP Bus Trigger": round(float(se_trg[k]), 4),
                "Always-Pilot RP (net)": round(float(se_rp[k]), 4),
            },
        )
        if cone is not None:
            item["beam"] = [cone[0], cone[1]]
        if bus_top_paths is not None and k < len(bus_top_paths):
            item["paths"] = bus_top_paths[k]
        frames.append(item)
    return frames


def _build_munich_static_frames():
    dm = ROOT / "outputs/munich_3p5ghz"
    cal = json.loads((dm / "calibration.json").read_text())
    scale, noise = cal["channel_scale_train_max_abs"], cal["noise_power"]
    bounds = np.array(cal["location_bounds_train"])
    with np.load(dm / "dataset_plan.npz", allow_pickle=True) as d:
        bs_xyz = d["bs_xyz"]
        xyz_st = d["static_xyz"]
        split = d["static_split"]
    tr, te = split == "train", split == "test"
    xy_te = xyz_st[te, :2]
    h_te = add_fading((np.load(dm / "CSI_static.npy")[te] / scale).astype(np.complex64), 0.1, seed=1)
    los_all = np.load(dm / "LoS_static.npy")
    los_te = los_all[te]
    opt_te = cal_opt_SE(h_te, noise)

    heights, _, origin = rasterise_munich(munich_xml())
    ground = np.zeros_like(heights)
    x_norm = torch.as_tensor(((xy_te - bounds[0]) / (bounds[1] - bounds[0])).astype(np.float32))
    x_phys = torch.as_tensor(build_phys_tensor(xy_te, bounds, bs_xyz, heights, origin, ground))

    def load_eval(cls, fname, x_in):
        m = cls(config.NC, config.NT)
        m.load_state_dict(torch.load(dm / fname, map_location="cpu", weights_only=True))
        m.eval()
        with torch.no_grad():
            b = normalise_V(m(x_in).numpy())
        return b, cal_SE(h_te, b, noise)

    _, se_base = load_eval(RadioMapNet, "baseline.pth", x_norm)
    _, se_wide = load_eval(WiderRadioMapNet, "wider_mlp.pth", x_norm)
    b_four, se_four = load_eval(FourierRadioMapNet, "fourier_clean.pth", x_norm)
    _, se_fpg = load_eval(PhysicsFourierRadioMapNet, "fourier_physics_gps_aug.pth", x_phys)
    b_gbm = base.gbm_3d_beams(xy_te, ground, origin, bs_xyz)
    se_gbm = cal_SE(h_te, b_gbm, noise)
    geom_los = los_with_terrain(bs_xyz, xy_te, ground + heights, ground, origin).astype(bool)
    se_hyb = np.where(geom_los, se_gbm, se_four)

    rp50 = ReducedPilotNet(config.NC, config.NT)
    rp50.load_state_dict(torch.load(dm / "RP_munich_50.pth", map_location="cpu", weights_only=True))
    rp50.eval()
    b_rp = base.predict_torch(rp50, base.make_pilot_features(h_te, noise, eta=50, seed=12))
    se_rp = cal_SE(h_te, b_rp, noise) * (1.0 - OVERHEAD_50)

    frames = []
    for k in range(len(xy_te)):
        ang_d, g_n = trig.array_pattern_2d(b_four[k])
        cone = _cone_from_pattern(np.asarray(ang_d), np.asarray(g_n), xy_te[k], bs_xyz[:2])
        item = dict(
            a=int(k), r=None, sp=0.0, ag=0.0,
            s=[round(float(xy_te[k, 0]), 2), round(float(xy_te[k, 1]), 2)],
            t=[round(float(xy_te[k, 0]), 2), round(float(xy_te[k, 1]), 2)],
            ref=round(float(opt_te[k]), 4), los=bool(los_te[k]),
            rates={
                "Baseline (noisy)": round(float(se_base[k]), 4),
                "Wider MLP (clean)": round(float(se_wide[k]), 4),
                "Fourier (clean)": round(float(se_four[k]), 4),
                "Fourier+Phys+GPS": round(float(se_fpg[k]), 4),
                "3D GBM": round(float(se_gbm[k]), 4),
                "Hybrid (0% pilot)": round(float(se_hyb[k]), 4),
                "RP 50% (net)": round(float(se_rp[k]), 4),
            },
        )
        if cone is not None:
            item["beam"] = [cone[0], cone[1]]
        frames.append(item)

    tr_xy = xyz_st[tr, :2]
    tr_los = los_all[tr]
    return frames, bs_xyz[:2], heights, origin, tr_xy, tr_los


def _build_munich_turn_frames():
    dm = ROOT / "outputs/munich_3p5ghz"
    cal = json.loads((dm / "calibration.json").read_text())
    scale, noise = cal["channel_scale_train_max_abs"], cal["noise_power"]
    bounds = np.array(cal["location_bounds_train"])
    with np.load(dm / "dataset_plan.npz", allow_pickle=True) as d:
        bs_xyz = d["bs_xyz"]
        mob_xyz = d["mob_xyz"]
        mob_hist_xy = d["mob_hist_xy"]
    h_mb = add_fading((np.load(dm / "CSI_mob.npy") / scale).astype(np.complex64), 0.1, seed=1)
    los_mb = np.load(dm / "LoS_mob.npy")
    heights, _, origin = rasterise_munich(munich_xml())
    ground = np.zeros_like(heights)

    rm_four = FourierRadioMapNet(config.NC, config.NT)
    rm_four.load_state_dict(torch.load(dm / "fourier_clean.pth", map_location="cpu", weights_only=True))
    rm_four.eval()
    rp50 = ReducedPilotNet(config.NC, config.NT)
    rp50.load_state_dict(torch.load(dm / "RP_munich_50.pth", map_location="cpu", weights_only=True))
    rp50.eval()
    rp100 = ReducedPilotNet(config.NC, config.NT)
    rp100.load_state_dict(torch.load(dm / "RP_munich_100.pth", map_location="cpu", weights_only=True))
    rp100.eval()

    nodes, edges, _ = build_graph(SCENE_DIR / "munich_osm_roads.geojson", SCENE_DIR / "munich_osm_roads_overlay.json")
    matcher = loren.StreetGraphMatcher(nodes, edges)

    def hyb(xy_arr):
        b_rm = noisy.infer_beams(rm_four, xy_arr, bounds)
        b_g = base.gbm_3d_beams(xy_arr, ground, origin, bs_xyz)
        gl = los_with_terrain(bs_xyz, xy_arr, ground + heights, ground, origin).astype(bool)
        return np.where(gl[:, None, None, None], b_g, b_rm), gl

    n_tr = len(mob_hist_xy)
    report_times = np.array([-0.4, -0.3, -0.2, -0.1, 0.0])
    frames = []
    for dist_m, offset in [(15.0, n_tr), (30.0, 2 * n_tr)]:
        h_end = h_mb[offset : offset + n_tr]
        los_end = los_mb[offset : offset + n_tr]
        opt_end = cal_opt_SE(h_end, noise)
        b_rp50 = base.predict_torch(rp50, base.make_pilot_features(h_end, noise, eta=50, seed=12))
        b_rp100 = base.predict_torch(rp100, base.make_pilot_features(h_end, noise, eta=100, seed=12))
        se_rp50 = cal_SE(h_end, b_rp50, noise) * (1.0 - OVERHEAD_50)
        se_rp100 = cal_SE(h_end, b_rp100, noise) * (1.0 - OVERHEAD_100)

        for j in range(n_tr):
            rng_j = np.random.default_rng(10000 + j)
            nh = mob_hist_xy[j] + gnss_correlated_noise(report_times, n_users=1, loc_std=2.0, rng=rng_j)[:, 0, :]
            v_vec = (nh[-1] - nh[0]) / 0.4
            vn = float(np.linalg.norm(v_vec))
            u_dir = v_vec / vn if vn > 1e-3 else np.array([1.0, 0.0])
            p_cv = nh[-1] + u_dir * dist_m
            p_road = matcher.primary_continuation(nh[-1], u_dir, dist_m)
            cands = matcher.plausible_endpoints(nh[-1], u_dir, dist_m, along_delta=2.0)
            b_cv, _ = hyb(p_cv[None, :])
            b_rd, gl_rd = hyb(p_road[None, :])
            se_cv = float(cal_SE(h_end[j : j + 1], b_cv, noise)[0])
            se_rd = float(cal_SE(h_end[j : j + 1], b_rd, noise)[0])

            min_ov = 1.0
            any_los = bool(gl_rd[0])
            if len(cands) >= 2:
                cb, clos = hyb(cands)
                any_los = bool(np.any(clos))
                for a in range(len(cb)):
                    ov_v = loren.beam_overlap(cb[a], cb[a + 1 :])
                    if len(ov_v):
                        min_ov = min(min_ov, float(np.min(ov_v)))
            fired = (min_ov < 0.70) and any_los
            act_b = b_rp100[j] if fired else b_rd[0]
            act_lbl = "PILOT TRIGGERED (RP 100%)" if fired else ("3D GBM (LoS, OSM Road)" if gl_rd[0] else "Fourier RM (NLoS, OSM Road)")
            ang_d, g_n = trig.array_pattern_2d(act_b)
            t_xy = mob_xyz[offset + j, :2]
            cone = _cone_from_pattern(np.asarray(ang_d), np.asarray(g_n), t_xy, bs_xyz[:2])
            item = dict(
                a=int(j), r=None, sp=float(dist_m), ag=1000.0,
                s=[round(float(mob_xyz[j, 0]), 2), round(float(mob_xyz[j, 1]), 2)],
                t=[round(float(t_xy[0]), 2), round(float(t_xy[1]), 2)],
                ref=round(float(opt_end[j]), 4), los=bool(los_end[j]),
                pos={"Predicted": [round(float(p_road[0]), 2), round(float(p_road[1]), 2)]},
                act=act_lbl, trg=bool(fired), ov=round(min_ov, 3),
                br=[[round(float(p[0]), 2), round(float(p[1]), 2)] for p in cands[:8]],
                rates={
                    "Always-Map (Straight CV)": round(se_cv, 4),
                    "Always-Map (OSM Road)": round(se_rd, 4),
                    "MGAP Turn Trigger (RP 50%)": round(float(se_rp50[j] if fired else se_rd), 4),
                    "MGAP Turn Trigger (RP 100%)": round(float(se_rp100[j] if fired else se_rd), 4),
                    "Always-Pilot (RP 50% net)": round(float(se_rp50[j]), 4),
                },
            )
            if cone is not None:
                item["beam"] = [cone[0], cone[1]]
            frames.append(item)
    return frames


def main():
    torch.set_num_threads(4)
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    all_ds = {d["key"]: d for d in discover()}

    # 1. SF map & metadata
    heights_sf, origin_sf, ground_sf = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)
    route_data = read_npz(ROOT / "outputs/sionna/routes/sf_road_trajectories_r200_n300_seed0.npz")
    bs_xyz_sf = np.asarray(route_data["bs_xyz"], dtype=float)
    bs_xy_sf = bs_xyz_sf[:2]
    sf_extent, sf_h2m = _save_map_png(heights_sf, origin_sf, heights_sf > BUILDING_MIN_M, bs_xy_sf, 235.0, WEB_DATA / "sf_map.png")

    bus_paths_file = ROOT / "outputs/mobility/sf_bus_blocker_seed1/top_paths.json"
    bus_top_paths = json.loads(bus_paths_file.read_text()) if bus_paths_file.exists() else None
    cl_top_paths = {}
    for di in (0, 1, 2):
        pf = ROOT / f"outputs/mobility/sf_closed_loop_seed1/drive{di}_top_paths.json"
        if pf.exists():
            cl_top_paths[di] = json.loads(pf.read_text())

    cal_sf = json.loads((ROOT / "outputs/static/sf_r200_seed1_n1000/calibration.json").read_text())
    bounds_sf = np.array(cal_sf["location_bounds_train"])
    rm_fourier_sf = noisy.load_models()["fourier_clean"][1]

    pos_st = read_npz(ROOT / "outputs/static/sf_r200_seed1_n1000/positions.npz")
    te_mask = pos_st["split"] == "test"
    h_st_test = add_fading(
        (np.load(ROOT / "outputs/static/sf_r200_seed1_n1000/CSI_raw.npy")[te_mask] / cal_sf["channel_scale_train_max_abs"]).astype(np.complex64),
        0.1, seed=1,
    )
    se_gbm_static = cal_SE(h_st_test, base.gbm_3d_beams(pos_st["xyz"][te_mask, :2], ground_sf, origin_sf, bs_xyz_sf), cal_sf["noise_power"])

    used_routes: set[int] = set()
    exported_exps = []

    for spec in CURATED_SF_3P5:
        ds = all_ds.get(spec["match_key"])
        if ds is None:
            raise KeyError(f"Missing expected explorer bundle: {spec['match_key']}")

        missing_idx = [i for i, f in enumerate(ds["frames"]) if not f.get("beam_pattern_deg")]
        inferred_cones: dict[int, tuple[float, float]] = {}
        if missing_idx:
            query_xy = np.array([
                ds["frames"][i].get("positions", {}).get("Predicted", ds["frames"][i]["target_xy"])
                for i in missing_idx
            ], dtype=float)
            beams = noisy.infer_beams(rm_fourier_sf, query_xy, bounds_sf)
            for j, i in enumerate(missing_idx):
                ang_d, g_n = trig.array_pattern_2d(beams[j])
                cone = _cone_from_pattern(np.asarray(ang_d), np.asarray(g_n), np.asarray(ds["frames"][i]["target_xy"], dtype=float), bs_xy_sf)
                if cone is not None:
                    inferred_cones[i] = cone

        compact_frames = []
        for idx_f, f in enumerate(ds["frames"]):
            if f.get("route") is not None:
                used_routes.add(int(f["route"]))
            rates = {_rename_rate_key(k): round(float(v), 4) for k, v in f["rates"].items()}
            if spec["id"] == "static_ablation" and idx_f < len(se_gbm_static):
                rates["3D GBM"] = round(float(se_gbm_static[idx_f]), 4)
            pos = {k: [round(float(v[0]), 2), round(float(v[1]), 2)]
                   for k, v in f.get("positions", {}).items()
                   if k not in ("Stale report", "3D Metal Bus")}
            item = dict(
                a=int(f["anchor"]),
                r=int(f["route"]) if f.get("route") is not None else None,
                sp=round(float(f["speed_m_s"]), 3),
                ag=round(float(f["age_ms"]), 1),
                s=[round(float(f["start_xy"][0]), 2), round(float(f["start_xy"][1]), 2)],
                t=[round(float(f["target_xy"][0]), 2), round(float(f["target_xy"][1]), 2)],
                ref=round(float(f["reference_rate"]), 4),
                los=bool(f["los_end"]),
                rates=rates,
            )
            if f.get("drive") is not None:
                item["dr"] = int(f["drive"])
            if pos:
                item["pos"] = pos
            if f.get("active_method"):
                item["act"] = f["active_method"]
            if f.get("pilot_triggered") is not None:
                item["trg"] = bool(f["pilot_triggered"])
            if f.get("min_beam_overlap") is not None:
                item["ov"] = round(float(f["min_beam_overlap"]), 3)
            if f.get("branch_candidates"):
                item["br"] = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in f["branch_candidates"]]
            if f.get("bus_xy"):
                item["bus"] = [round(float(f["bus_xy"][0]), 2), round(float(f["bus_xy"][1]), 2)]
            cone = _extract_beam_cone(f, bs_xy_sf) or inferred_cones.get(idx_f)
            if cone is not None:
                item["beam"] = [cone[0], cone[1]]
            if spec["id"] == "mgap_bus" and bus_top_paths is not None and idx_f < len(bus_top_paths):
                item["paths"] = bus_top_paths[idx_f]
            elif spec["id"] == "mgap_closed_loop" and f.get("drive") is not None:
                di = int(f["drive"])
                local_k = idx_f - di * 300
                if di in cl_top_paths and 0 <= local_k < len(cl_top_paths[di]):
                    item["paths"] = cl_top_paths[di][local_k]
                elif di == 0 and bus_top_paths is not None and 200 <= local_k < 260:
                    item["paths"] = bus_top_paths[local_k - 200]
            compact_frames.append(item)

        exp_obj = dict(
            id=spec["id"], tab=spec["tab"], title=spec["title"], unit=spec["unit"],
            chosen=spec.get("chosen"),
            chosen_28ghz=spec.get("chosen_28ghz"),
            chosen_munich=spec.get("chosen_munich"),
            summary=spec["summary"], ref_label=ds["reference_label"],
            frames=compact_frames,
        )
        if spec["id"] == "static_ablation":
            exp_obj["frames_28ghz"] = _build_static_28ghz_frames(heights_sf, origin_sf, ground_sf, bs_xyz_sf)
            upa_frames = _build_static_28ghz_upa_frames(heights_sf, origin_sf, ground_sf, bs_xyz_sf)
            if upa_frames:
                exp_obj["frames_28ghz_upa"] = upa_frames
                exp_obj["chosen_28ghz_upa"] = "Hybrid MGAP (0% pilot)"
            mun_frames, bs_xy_mun, heights_mun, origin_mun, tr_xy_mun, tr_los_mun = _build_munich_static_frames()
            exp_obj["frames_munich"] = mun_frames
            ood_path = ROOT / "outputs/static/sf_ood_adaptive_gnss/ood_web_bundle.json"
            if ood_path.exists():
                ood_web = json.loads(ood_path.read_text())
                exp_obj["frames_ood"] = ood_web["frames"]
                exp_obj["chosen_ood"] = "MGAP OOD Guard (RP 100%)"
        elif spec["id"] == "mgap_turns":
            exp_obj["frames_munich"] = _build_munich_turn_frames()
        elif spec["id"] == "mgap_bus":
            exp_obj["frames_28ghz"] = _build_bus_28ghz_frames(heights_sf, origin_sf, ground_sf, bs_xyz_sf, bus_top_paths)
        exported_exps.append(exp_obj)

    mun_extent, mun_h2m = _save_map_png(heights_mun, origin_mun, heights_mun > GROUND_MAX_M, bs_xy_mun, 275.0, WEB_DATA / "munich_map.png")

    # Build multi-scene metadata dictionary ("sf" and "munich")
    routes_out = {}
    for rid in sorted(used_routes):
        xy = route_data["xy"][route_data["traj"] == rid]
        pts = xy[::2]
        if len(xy) and not np.allclose(pts[-1], xy[-1]):
            pts = np.vstack([pts, xy[-1]])
        routes_out[str(rid)] = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts]

    tr_mask_sf = pos_st["split"] == "train"
    tr_xy_sf = pos_st["xyz"][tr_mask_sf, :2]
    tr_los_sf = np.load(ROOT / "outputs/static/sf_r200_seed1_n1000/LoS.npy")[tr_mask_sf]
    bus_yaw = float(np.load(ROOT / "outputs/mobility/sf_bus_blocker_seed1/scenario.npz")["bus_yaw_rad"])

    ood_path = ROOT / "outputs/static/sf_ood_adaptive_gnss/ood_web_bundle.json"
    ood_meta = json.loads(ood_path.read_text()) if ood_path.exists() else None
    scenes_meta = {
        "sf": dict(
            map_img="data/sf_map.png",
            bs=[round(float(bs_xy_sf[0]), 2), round(float(bs_xy_sf[1]), 2)],
            radius_m=200.0,
            extent=sf_extent,
            h_grid_step=2.0,
            h_grid_shape=[int(sf_h2m.shape[0]), int(sf_h2m.shape[1])],
            h_grid=sf_h2m.ravel().tolist(),
            bus_yaw_rad=round(bus_yaw, 4),
            bus_len_m=12.0,
            bus_wid_m=2.4,
            train_los=[[round(float(p[0]), 1), round(float(p[1]), 1)] for p in tr_xy_sf[tr_los_sf]],
            train_nlos=[[round(float(p[0]), 1), round(float(p[1]), 1)] for p in tr_xy_sf[~tr_los_sf]],
            ood_train_los=ood_meta["train_los"] if ood_meta else [],
            ood_train_nlos=ood_meta["train_nlos"] if ood_meta else [],
            routes=routes_out,
        ),
        "munich": dict(
            map_img="data/munich_map.png",
            bs=[round(float(bs_xy_mun[0]), 2), round(float(bs_xy_mun[1]), 2)],
            radius_m=250.0,
            extent=mun_extent,
            h_grid_step=2.0,
            h_grid_shape=[int(mun_h2m.shape[0]), int(mun_h2m.shape[1])],
            h_grid=mun_h2m.ravel().tolist(),
            bus_yaw_rad=0.0,
            bus_len_m=12.0,
            bus_wid_m=2.4,
            train_los=[[round(float(p[0]), 1), round(float(p[1]), 1)] for p in tr_xy_mun[tr_los_mun]],
            train_nlos=[[round(float(p[0]), 1), round(float(p[1]), 1)] for p in tr_xy_mun[~tr_los_mun]],
            routes={},
        ),
    }

    (WEB_DATA / "scene.json").write_text(json.dumps(scenes_meta, separators=(",", ":")))
    (WEB_DATA / "experiments.json").write_text(json.dumps(exported_exps, separators=(",", ":")))

    total_kb = sum(p.stat().st_size for p in WEB_DATA.iterdir()) / 1024.0
    print(f"Exported {len(exported_exps)} experiments (SF 3.5/28 GHz + Closed-Loop 30s + Munich) -> {WEB_DATA} ({total_kb:.1f} KB total)")
    for p in sorted(WEB_DATA.iterdir()):
        print(f"  {p.name:20s} {p.stat().st_size / 1024.0:7.1f} KB")


if __name__ == "__main__":
    main()
