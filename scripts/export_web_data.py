"""Export compact static web assets (web/data/) for the HTML/JS SF MGAP Explorer.

Reads existing verified outputs/**/explorer.json bundles and the SF building raster,
producing a self-contained <2 MB web/data/ directory suitable for local http.server
or static hosting (GitHub Pages / Vercel / Cloudflare Pages).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.checks.compare_sionna_scenes import BUILDING_MIN_M, rasterise_by_mesh, scene_xml
from scripts.experiments import evaluate_mobility_sf_noisy as noisy
from scripts.experiments import evaluate_sf_baselines as base
from scripts.experiments import evaluate_sf_trigger_robustness as trig
from utils.metrics import add_fading, cal_SE
from utils.sf_explorer_data import discover, read_npz

WEB_DATA = ROOT / "web" / "data"

# Curated 6 experiments in logical research-story order
CURATED = [
    dict(
        id="static_ablation",
        match_key="static/sf_rm_ablation_seed1",
        tab="1. Static RM",
        title="Static Radio Map Ablation",
        unit="User",
        summary="Compares Baseline MLP, Wider MLP, and Fourier MLP on 300 stationary San Francisco road users with exact locations.",
    ),
    dict(
        id="gps_independent",
        match_key="mobility/sf_noisy_r200_seed1:2m Independent GPS (Kalman)",
        tab="2. GPS: Independent",
        title="Noisy GPS — Independent Jumps (Kalman)",
        unit="Trial",
        summary="Tests beam tracking when raw 2 m GPS jumps randomly every report and a 2D Kalman filter predicts the car's motion.",
    ),
    dict(
        id="gps_correlated",
        match_key="mobility/sf_noisy_r200_seed1:2m Correlated GNSS (road-snapped)",
        tab="3. GPS: Correlated",
        title="Noisy GNSS — Smooth Drift, Road-Snapped",
        unit="Trial",
        summary="Tests realistic smooth-drifting 2 m GNSS snapped onto OSM roads and advanced by vehicle speed.",
    ),
    dict(
        id="baselines_pilots",
        match_key="mobility/sf_baselines_seed1",
        tab="4. Baselines vs Pilots",
        title="Radio Maps vs Reduced-Pilot Baselines (2 m GNSS)",
        unit="Trial",
        summary="Compares Fourier RM, Hybrid (3D GBM/RM), stale Reduced-Pilot (RP), and fresh Integration under 2 m correlated GNSS.",
    ),
    dict(
        id="mgap_turns",
        match_key="mobility/sf_trigger_robustness_seed1",
        tab="5. MGAP: Turn Trigger",
        title="MGAP Proactive Beam-Divergence Trigger (2 m GNSS)",
        unit="Trial",
        summary="Fires a fresh pilot only when candidate OSM road branches diverge in beam space, avoiding beam loss around unknown turns.",
    ),
    dict(
        id="mgap_bus",
        match_key="mobility/sf_bus_blocker_seed1",
        tab="6. MGAP: Bus Blocker",
        title="MGAP Reactive Beam-SNR Trigger (3D Metal Bus)",
        unit="Frame",
        summary="60-frame coherent Sionna drive where a moving 12 m metal bus cuts LoS; triggers a fresh pilot when active-beam SNR drops.",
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


def _cone_from_pattern(ang_a: np.ndarray, gain_a: np.ndarray, target: np.ndarray, bs_xy: np.ndarray) -> tuple[float, float] | None:
    x_sign = -1.0 if (target[0] - bs_xy[0]) < 0 else 1.0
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
    return round(peak_deg, 2), round(min(max(hw, 2.2), 18.0), 2)


def _extract_beam_cone(frame: dict, bs_xy: np.ndarray) -> tuple[float, float] | None:
    """Return (main_lobe_deg, half_width_deg) in scene xy coordinates for a clean BS->/\\->UE cone."""
    ang = frame.get("beam_pattern_deg")
    gain = frame.get("beam_pattern_gain")
    if not ang or not gain:
        return None
    return _cone_from_pattern(
        np.asarray(ang, dtype=float),
        np.asarray(gain, dtype=float),
        np.asarray(frame["target_xy"], dtype=float),
        bs_xy,
    )


def main():
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    all_ds = {d["key"]: d for d in discover()}

    # 1. Export SF building raster cropped around BS (+/- 235 m) as a crisp PNG + 2 m height grid
    heights, origin, ground_z = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)
    route_data = read_npz(ROOT / "outputs/sionna/routes/sf_road_trajectories_r200_n300_seed0.npz")
    bs_xy = np.asarray(route_data["bs_xyz"][:2], dtype=float)
    bs_xyz = np.asarray(route_data["bs_xyz"], dtype=float)

    pad = 235.0
    x0 = max(int(np.floor(bs_xy[0] - pad - origin[0])), 0)
    x1 = min(int(np.ceil(bs_xy[0] + pad - origin[0])), heights.shape[1])
    y0 = max(int(np.floor(bs_xy[1] - pad - origin[1])), 0)
    y1 = min(int(np.ceil(bs_xy[1] + pad - origin[1])), heights.shape[0])

    crop_h = heights[y0:y1, x0:x1]
    crop_b = crop_h > BUILDING_MIN_M
    # Render clean RGBA PNG (top-down image: flip y so row 0 is max y)
    from PIL import Image

    img_h, img_w = crop_b.shape
    rgba = np.zeros((img_h, img_w, 4), dtype=np.uint8)
    # Subtle building shading by height (darker = taller)
    b_flip = crop_b[::-1, :]
    h_flip = np.clip(crop_h[::-1, :], 0.0, 60.0)
    shade = np.clip(212 - (h_flip / 60.0) * 55.0, 150, 212).astype(np.uint8)
    rgba[b_flip, 0] = shade[b_flip]
    rgba[b_flip, 1] = (shade[b_flip] * 0.99).astype(np.uint8)
    rgba[b_flip, 2] = (shade[b_flip] * 1.02).clip(0, 255).astype(np.uint8)
    rgba[b_flip, 3] = 255
    Image.fromarray(rgba, mode="RGBA").save(WEB_DATA / "sf_map.png", optimize=True)

    # Downsampled 2 m integer height grid for instant hover building-height readout
    h_2m = np.where(crop_b[::2, ::2], np.rint(crop_h[::2, ::2]).astype(int), 0)

    bus_paths_file = ROOT / "outputs/mobility/sf_bus_blocker_seed1/top_paths.json"
    bus_top_paths = json.loads(bus_paths_file.read_text()) if bus_paths_file.exists() else None

    # Load trained Fourier RM once to compute real 32-antenna beam cones for Tabs 1-4
    cal = json.loads((ROOT / "outputs/static/sf_r200_seed1_n1000/calibration.json").read_text())
    bounds = np.array(cal["location_bounds_train"])
    rm_fourier = noisy.load_models()["fourier_clean"][1]

    # Compute exact 3D GBM rates on the 300 Static SF test users (demonstrates why GBM wins LoS and fails NLoS)
    pos_st = read_npz(ROOT / "outputs/static/sf_r200_seed1_n1000/positions.npz")
    te_mask = pos_st["split"] == "test"
    h_st_test = add_fading(
        (np.load(ROOT / "outputs/static/sf_r200_seed1_n1000/CSI_raw.npy")[te_mask] / cal["channel_scale_train_max_abs"]).astype(np.complex64),
        0.1,
        seed=1,
    )
    b_gbm_static = base.gbm_3d_beams(pos_st["xyz"][te_mask, :2], ground_z, origin, bs_xyz)
    se_gbm_static = cal_SE(h_st_test, b_gbm_static, cal["noise_power"])
    te_los = np.load(ROOT / "outputs/static/sf_r200_seed1_n1000/LoS.npy")[te_mask]
    print(f"Static 3D GBM check: mean={se_gbm_static.mean():.3f} | LoS={se_gbm_static[te_los].mean():.3f} | NLoS={se_gbm_static[~te_los].mean():.3f}")

    # 2. Export curated experiments
    used_routes: set[int] = set()
    exported_exps = []
    for spec in CURATED:
        ds = all_ds.get(spec["match_key"])
        if ds is None:
            raise KeyError(f"Missing expected explorer bundle: {spec['match_key']}")

        # Batch-infer real Fourier RM 32-antenna beams for frames without saved beam patterns
        missing_idx = [i for i, f in enumerate(ds["frames"]) if not f.get("beam_pattern_deg")]
        inferred_cones: dict[int, tuple[float, float]] = {}
        if missing_idx:
            query_xy = np.array([
                ds["frames"][i].get("positions", {}).get("Predicted", ds["frames"][i]["target_xy"])
                for i in missing_idx
            ], dtype=float)
            beams = noisy.infer_beams(rm_fourier, query_xy, bounds)
            for j, i in enumerate(missing_idx):
                ang_d, g_n = trig.array_pattern_2d(beams[j])
                cone = _cone_from_pattern(np.asarray(ang_d), np.asarray(g_n), np.asarray(ds["frames"][i]["target_xy"], dtype=float), bs_xy)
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
            cone = _extract_beam_cone(f, bs_xy) or inferred_cones.get(idx_f)
            if cone is not None:
                item["beam"] = [cone[0], cone[1]]
            if spec["id"] == "mgap_bus" and bus_top_paths is not None and idx_f < len(bus_top_paths):
                item["paths"] = bus_top_paths[idx_f]
            compact_frames.append(item)

        exported_exps.append(
            dict(
                id=spec["id"],
                tab=spec["tab"],
                title=spec["title"],
                unit=spec["unit"],
                summary=spec["summary"],
                ref_label=ds["reference_label"],
                frames=compact_frames,
            )
        )

    # 3. Export scene metadata (routes, training dots, bus geometry)
    routes_out = {}
    for rid in sorted(used_routes):
        xy = route_data["xy"][route_data["traj"] == rid]
        # Subsample every 2nd point to keep JSON tiny while preserving smooth curves
        pts = xy[::2]
        if len(xy) and not np.allclose(pts[-1], xy[-1]):
            pts = np.vstack([pts, xy[-1]])
        routes_out[str(rid)] = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts]

    static = read_npz(ROOT / "outputs/static/sf_r200_seed1_n1000/positions.npz")
    tr_mask = static["split"] == "train"
    tr_xy = static["xyz"][tr_mask, :2]
    tr_los = np.load(ROOT / "outputs/static/sf_r200_seed1_n1000/LoS.npy")[tr_mask]

    bus_yaw = 0.0
    bus_scen = ROOT / "outputs/mobility/sf_bus_blocker_seed1/scenario.npz"
    if bus_scen.exists():
        with np.load(bus_scen) as d:
            bus_yaw = float(d["bus_yaw_rad"])

    scene_meta = dict(
        bs=[round(float(bs_xy[0]), 2), round(float(bs_xy[1]), 2)],
        radius_m=200.0,
        extent=[float(origin[0] + x0), float(origin[0] + x1), float(origin[1] + y0), float(origin[1] + y1)],
        h_grid_step=2.0,
        h_grid_shape=[int(h_2m.shape[0]), int(h_2m.shape[1])],
        h_grid=h_2m.ravel().tolist(),
        bus_yaw_rad=round(bus_yaw, 4),
        bus_len_m=12.0,
        bus_wid_m=2.4,
        train_los=[[round(float(p[0]), 1), round(float(p[1]), 1)] for p in tr_xy[tr_los]],
        train_nlos=[[round(float(p[0]), 1), round(float(p[1]), 1)] for p in tr_xy[~tr_los]],
        routes=routes_out,
    )

    (WEB_DATA / "scene.json").write_text(json.dumps(scene_meta, separators=(",", ":")))
    (WEB_DATA / "experiments.json").write_text(json.dumps(exported_exps, separators=(",", ":")))

    total_kb = sum(p.stat().st_size for p in WEB_DATA.iterdir()) / 1024.0
    print(f"Exported {len(exported_exps)} curated experiments + SF map to {WEB_DATA} ({total_kb:.1f} KB total)")
    for p in sorted(WEB_DATA.iterdir()):
        print(f"  {p.name:20s} {p.stat().st_size / 1024.0:7.1f} KB")


if __name__ == "__main__":
    main()
