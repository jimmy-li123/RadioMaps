"""Step 3 paired noisy-navigation SF evaluation on frozen Option A datasets.

Compares three frozen RM checkpoints (baseline, wider_mlp, fourier_clean) on
identical Sionna endpoint channels, fading, physical receiver noise, and paired
navigation-error draws across:
  - Experiment 3A: Independent white GPS noise vs time-correlated Gauss-Markov
    GNSS bias across loc_std in {0, 0.5, 1, 2, 5} m (3 seeds), comparing stale
    report, CV Kalman, CV odometry, road-snapped route extrapolation, true-pos
    RM, and perfect-CSI oracle.
  - Experiment 3B: One error at a time (position-only, heading-only, speed-only,
    and combined realistic GNSS).

Zero new Sionna ray tracing or model retraining. Exports explorer.json for the
SF interactive viewer.
"""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.radio_map import RadioMapNet
from scripts.experiments import evaluate_mobility_sf_ideal as ideal
from scripts.experiments import evaluate_mobility_sf_speed_sweep as sweep
from scripts.experiments.ablate_sf_radio_map import FourierRadioMapNet, WiderRadioMapNet
from utils.metrics import add_fading, cal_SE, cal_opt_SE, normalise_V
from utils.sf_explorer_data import frame, write_bundle
from utils.tracking import (
    advance_along_route,
    gnss_correlated_noise,
    kalman_cv,
    predict_position,
    project_onto_route,
)

STATIC = ROOT / "outputs/static/sf_r200_seed1_n1000"
ABLATION = ROOT / "outputs/static/sf_rm_ablation_seed1"
IDEAL = ROOT / "outputs/mobility/sf_ideal_r200_seed1"
SPEED = ROOT / "outputs/mobility/sf_speed_sweep_seed1"
OUT = ROOT / "outputs/mobility/sf_noisy_r200_seed1"

BS_XY = np.array([322.0, -257.0])
NEAR_BS_M = 100.0
LOC_STDS = [0.0, 0.5, 1.0, 2.0, 5.0]
GPS_SEEDS = [1, 2, 3]
REPORT_TIMES = np.array([-0.4, -0.3, -0.2, -0.1, 0.0])  # K = 5 reports, 100 ms spacing
TAU_S = 5.0
JITTER_STD_M = 0.2
ODO_SPEED_STD_MS = 0.2


def load_models():
    specs = [
        ("baseline", "Baseline RM (2-16-128, noisy)", RadioMapNet(12, 32), STATIC / "RM_best.pth"),
        ("wider_mlp", "Wider MLP (2-128-256, clean)", WiderRadioMapNet(12, 32), ABLATION / "wider_mlp.pth"),
        ("fourier_clean", "Fourier MLP (clean)", FourierRadioMapNet(12, 32), ABLATION / "fourier_clean.pth"),
    ]
    models = {}
    for key, label, net, path in specs:
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        net.eval()
        models[key] = (label, net)
    return models


def infer_beams(model, xy, bounds):
    x = ((xy - bounds[0]) / (bounds[1] - bounds[0])).astype(np.float32)
    with torch.no_grad():
        return normalise_V(model(torch.from_numpy(x)).numpy())


def build_route_geoms(routes):
    return [sweep.geometry(segments) for segments, _ in routes]


def local_project_and_advance(noisy_xy, geom, s0, delta_s, window_m=25.0):
    """Project noisy 2D point onto the route within +-window_m of s0, then advance by delta_s."""
    starts, ends, lengths, cumulative = geom
    # Include any segment whose arc-length interval overlaps [s0 - window_m, s0 + window_m]
    local = (cumulative[1:] >= s0 - window_m) & (cumulative[:-1] <= s0 + window_m)
    if not np.any(local):
        local = np.ones(len(lengths), dtype=bool)
    idx = np.flatnonzero(local)
    seg_vec = ends[idx] - starts[idx]
    seg_len_sq = np.maximum(lengths[idx] ** 2, 1e-18)
    rel = noisy_xy[None, :] - starts[idx]
    t = np.clip(np.sum(rel * seg_vec, axis=-1) / seg_len_sq, 0.0, 1.0)
    proj = starts[idx] + t[:, None] * seg_vec
    dist_sq = np.sum((noisy_xy[None, :] - proj) ** 2, axis=-1)
    s_cand = cumulative[idx] + t * lengths[idx]
    # Tiny arc-length tie-breaker avoids teleporting onto a revisited/overlapping U-turn segment
    best = int(np.argmin(dist_sq + 1e-9 * (s_cand - s0) ** 2))
    s_hat = float(s_cand[best])
    return advance_along_route(starts, ends, lengths, cumulative, s_hat, delta_s)


def run_self_tests(routes, geoms):
    # 1. Gauss-Markov correlated GNSS statistical verification
    rng = np.random.default_rng(123)
    times = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    errs = gnss_correlated_noise(times, 40000, loc_std=2.0, tau_s=5.0, jitter_std=0.2, rng=rng)
    emp_rms = float(np.sqrt(np.mean(np.sum(errs ** 2, axis=-1))))
    assert abs(emp_rms - 2.0) < 0.04, f"Correlated GNSS radial RMS mismatch: {emp_rms}"
    # Lag-1 autocorrelation of x component: (sigma_b^2 * exp(-0.1/5)) / (sigma_b^2 + sigma_j^2)
    x0 = errs[0, :, 0]
    x1 = errs[1, :, 0]
    emp_corr = float(np.corrcoef(x0, x1)[0, 1])
    total_v = 2.0 ** 2 / 2.0
    jit_v = 0.2 ** 2 / 2.0
    exp_corr = ((total_v - jit_v) * np.exp(-0.1 / 5.0)) / total_v
    assert abs(emp_corr - exp_corr) < 0.01, f"Correlated GNSS lag-1 corr mismatch: {emp_corr} vs {exp_corr}"

    # 2. Exact 0 m road projection + advance check on speed-sweep 15 m cohort
    with np.load(SPEED / "positions.npz") as p:
        m = p["mapping"]
        valid = p["valid"]
        j15 = int(np.flatnonzero(np.isclose(p["distances_m"], 15.0))[0])
        for i in np.flatnonzero(valid[:, j15]):
            route_id = int(p["route"][i])
            t0 = float(p["start_original_t"][i])
            segments, _ = routes[route_id]
            g = geoms[route_id]
            starts, ends, lengths, cumulative = g
            k = int(np.searchsorted([s[1] for s in segments], t0, side="right"))
            s0 = cumulative[k] + (t0 - segments[k][0]) / (segments[k][1] - segments[k][0]) * lengths[k]
            start_xy = p["xyz"][m[i, 0], :2]
            end_xy = p["xyz"][m[i, j15 + 1], :2]
            pred_xy = local_project_and_advance(start_xy, g, s0, 15.0)
            err = float(np.linalg.norm(pred_xy - end_xy))
            assert err < 1e-5, f"Route projection/advance error {err} on trial {i}"
    print("[SELF-TEST PASSED] Gauss-Markov GNSS stats and exact 0 m route projection verified.", flush=True)


def prepare_road_speed_cohort(routes, geoms, scale):
    """Build road-speed 500 ms cohort (n = 200) with exact K=5 past report history."""
    with np.load(IDEAL / "positions.npz") as p:
        pos = {k: p[k] for k in p.files}
    with np.load(IDEAL / "channels.npz") as c:
        raw = c["csi"]
        los = c["los"]
    h_all = add_fading((raw / scale).astype(np.complex64), 0.1, seed=1)

    m = pos["mapping"]
    j = len(pos["ages_s"]) - 1  # 500 ms
    age = float(pos["ages_s"][j])
    n = len(pos["route"])
    true_history = np.zeros((len(REPORT_TIMES), n, 2), dtype=float)
    true_vel = np.zeros((n, 2), dtype=float)
    true_speed = np.zeros(n, dtype=float)
    s0_arr = np.zeros(n, dtype=float)

    for i in range(n):
        r_id = int(pos["route"][i])
        t0 = float(pos["start_t"][i])
        segments, _ = routes[r_id]
        starts, ends, lengths, cumulative = geoms[r_id]
        hist_xy, _ = ideal.positions_at(segments, t0 + REPORT_TIMES)
        true_history[:, i, :] = hist_xy
        k = int(np.searchsorted([s[1] for s in segments], t0, side="right"))
        k = min(k, len(segments) - 1)
        s0_arr[i] = cumulative[k] + (t0 - segments[k][0]) / (segments[k][1] - segments[k][0]) * lengths[k]
        tangent = (ends[k] - starts[k]) / max(lengths[k], 1e-18)
        true_speed[i] = float(pos["speed"][i])
        true_vel[i] = true_speed[i] * tangent

    start_xy = pos["xyz"][m[:, 0], :2]
    end_xy = pos["xyz"][m[:, j + 1], :2]
    assert np.allclose(true_history[-1], start_xy, atol=1e-6)

    return dict(
        name="road_500ms",
        label="Road speeds, 500 ms",
        age_s=age,
        speed_label=None,
        route_ids=pos["route"].astype(int),
        anchors=np.arange(n, dtype=int),
        start_xy=start_xy,
        end_xy=end_xy,
        true_history=true_history,
        true_vel=true_vel,
        true_speed=true_speed,
        s0=s0_arr,
        target_h=h_all[m[:, j + 1]],
        los_start=los[m[:, 0]],
        los_end=los[m[:, j + 1]],
        turn=pos["turn"][:, j].astype(bool),
    )


def prepare_speed_sweep_cohort(routes, geoms, scale, speed_ms, age_s):
    """Build constant-speed cohort for (speed_ms, age_s) with exact K=5 past history."""
    dist = float(speed_ms * age_s)
    with np.load(SPEED / "positions.npz") as p:
        pos = {k: p[k] for k in p.files}
    with np.load(SPEED / "channels.npz") as c:
        raw = c["csi"]
        los = c["los"]
    h_all = add_fading((raw / scale).astype(np.complex64), 0.1, seed=1)

    j = int(np.flatnonzero(np.isclose(pos["distances_m"], dist))[0])
    keep = pos["valid"][:, j]
    anchors = np.flatnonzero(keep)
    m = pos["mapping"]
    n = len(anchors)

    true_history = np.zeros((len(REPORT_TIMES), n, 2), dtype=float)
    true_vel = np.zeros((n, 2), dtype=float)
    true_speed = np.full(n, float(speed_ms), dtype=float)
    s0_arr = np.zeros(n, dtype=float)
    route_ids = pos["route"][anchors].astype(int)

    for idx_out, i in enumerate(anchors):
        r_id = int(pos["route"][i])
        t0 = float(pos["start_original_t"][i])
        segments, _ = routes[r_id]
        starts, ends, lengths, cumulative = geoms[r_id]
        k = int(np.searchsorted([s[1] for s in segments], t0, side="right"))
        k = min(k, len(segments) - 1)
        s0 = float(cumulative[k] + (t0 - segments[k][0]) / (segments[k][1] - segments[k][0]) * lengths[k])
        s0_arr[idx_out] = s0
        tangent = (ends[k] - starts[k]) / max(lengths[k], 1e-18)
        true_vel[idx_out] = float(speed_ms) * tangent

        # Past arc lengths along the route; if s_hist < 0, extrapolate straight back along initial tangent
        s_hist = s0 + float(speed_ms) * REPORT_TIMES
        init_tangent = (ends[0] - starts[0]) / max(lengths[0], 1e-18)
        for kt, sh in enumerate(s_hist):
            if sh >= 0.0:
                true_history[kt, idx_out] = advance_along_route(starts, ends, lengths, cumulative, sh, 0.0)
            else:
                true_history[kt, idx_out] = starts[0] + sh * init_tangent

    start_xy = pos["xyz"][m[anchors, 0], :2]
    end_xy = pos["xyz"][m[anchors, j + 1], :2]
    assert np.allclose(true_history[-1], start_xy, atol=1e-6)

    return dict(
        name=f"speed_{int(dist)}m",
        label=f"{int(speed_ms)} m/s, {int(age_s * 1000)} ms ({int(dist)} m)",
        age_s=float(age_s),
        speed_label=float(speed_ms),
        route_ids=route_ids,
        anchors=anchors,
        start_xy=start_xy,
        end_xy=end_xy,
        true_history=true_history,
        true_vel=true_vel,
        true_speed=true_speed,
        s0=s0_arr,
        target_h=h_all[m[anchors, j + 1]],
        los_start=los[m[anchors, 0]],
        los_end=los[m[anchors, j + 1]],
        turn=pos["turn"][anchors, j].astype(bool),
    )


def subgroup_masks(cohort):
    dist_bs = np.linalg.norm(cohort["start_xy"] - BS_XY, axis=-1)
    near = dist_bs < NEAR_BS_M
    return {
        "all": np.ones(len(cohort["los_end"]), dtype=bool),
        "LoS": cohort["los_end"],
        "NLoS": ~cohort["los_end"],
        "turn": cohort["turn"],
        "near_bs_lt100m": near,
        "far_bs_ge100m": ~near,
    }


def score_positions(model, pred_xy, cohort, bounds, noise, opt_se):
    beams = infer_beams(model, pred_xy, bounds)
    se = cal_SE(cohort["target_h"], beams, noise)
    assert np.isfinite(se).all() and (se <= opt_se + 1e-4).all()
    pos_err = np.linalg.norm(pred_xy - cohort["end_xy"], axis=-1)
    return se, pos_err


def aggregate_metrics(se_list, pos_err_list, opt_se, masks):
    """Aggregate across GPS seeds (se_list: list of (N,) arrays)."""
    se_stack = np.stack(se_list, axis=0)  # (S, N)
    err_stack = np.stack(pos_err_list, axis=0)  # (S, N)
    out = {}
    for gname, mask in masks.items():
        if not np.any(mask):
            continue
        opt_mean = float(opt_se[mask].mean())
        seed_pcts = [float(100.0 * se_stack[s, mask].mean() / opt_mean) for s in range(len(se_list))]
        seed_bps = [float(se_stack[s, mask].mean()) for s in range(len(se_list))]
        seed_p10 = [float(np.percentile(se_stack[s, mask], 10)) for s in range(len(se_list))]
        out[gname] = dict(
            n=int(mask.sum()),
            rate_percent=float(np.mean(seed_pcts)),
            rate_percent_std=float(np.std(seed_pcts)),
            mean_bps_hz=float(np.mean(seed_bps)),
            p10_bps_hz=float(np.mean(seed_p10)),
            median_pos_err_m=float(np.median(err_stack[:, mask])),
        )
    return out


def run_experiment_3a(cohorts, models, geoms, bounds, noise):
    results = {}
    explorer_frames = []

    for cohort in cohorts:
        cname = cohort["name"]
        masks = subgroup_masks(cohort)
        opt_se = cal_opt_SE(cohort["target_h"], noise)
        n = len(opt_se)
        age = cohort["age_s"]

        # Precompute true-position RM for each model
        true_rm_se = {}
        for mkey, (_, net) in models.items():
            se_t, _ = score_positions(net, cohort["end_xy"], cohort, bounds, noise, opt_se)
            true_rm_se[mkey] = se_t

        c_res = dict(
            label=cohort["label"],
            age_ms=age * 1000.0,
            n=n,
            oracle_mean_bps_hz={g: float(opt_se[m].mean()) for g, m in masks.items() if m.any()},
            true_position_rm={
                mkey: aggregate_metrics([true_rm_se[mkey]], [np.zeros(n)], opt_se, masks)
                for mkey in models
            },
            modes={},
        )

        for mode in ["independent", "correlated"]:
            c_res["modes"][mode] = {}
            for loc_std in LOC_STDS:
                # Generate predictions for all seeds once, then score every model on identical draws
                preds_by_method = {p: [] for p in ["stale", "cv_kalman", "cv_odometry", "road_snapped"]}
                for seed in GPS_SEEDS:
                    rng = np.random.default_rng([seed, 100 if mode == "independent" else 200, int(round(loc_std * 1000))])
                    if mode == "independent":
                        errs = rng.normal(0.0, loc_std / np.sqrt(2.0), cohort["true_history"].shape) if loc_std > 0 else np.zeros_like(cohort["true_history"])
                    else:
                        errs = gnss_correlated_noise(REPORT_TIMES, n, loc_std, tau_s=TAU_S, jitter_std=JITTER_STD_M, rng=rng)
                    reports = cohort["true_history"] + errs

                    # 1. Stale noisy report
                    preds_by_method["stale"].append(reports[-1])

                    # 2. Constant-velocity Kalman filter over K=5 reports
                    meas_axis = max(loc_std / np.sqrt(2.0), 1e-3)
                    pos_kf, vel_kf, _ = kalman_cv(REPORT_TIMES, reports, meas_std_axis=meas_axis)
                    preds_by_method["cv_kalman"].append(predict_position(pos_kf, vel_kf, age))

                    # 3. CV odometry (noisy report + vehicle/Doppler speed along current tangent)
                    speed_noise = rng.normal(0.0, ODO_SPEED_STD_MS, size=n) if loc_std > 0 else np.zeros(n)
                    v_hat = np.maximum(cohort["true_speed"] + speed_noise, 0.0)
                    unit_dir = cohort["true_vel"] / np.maximum(cohort["true_speed"][:, None], 1e-12)
                    preds_by_method["cv_odometry"].append(reports[-1] + (v_hat[:, None] * unit_dir) * age)

                    # 4. Road-snapped route extrapolation (project noisy report onto route, advance by v_hat * age)
                    snapped_pred = np.zeros((n, 2), dtype=float)
                    for i in range(n):
                        g = geoms[cohort["route_ids"][i]]
                        snapped_pred[i] = local_project_and_advance(reports[-1, i], g, cohort["s0"][i], v_hat[i] * age)
                    preds_by_method["road_snapped"].append(snapped_pred)

                std_key = f"{loc_std:g}m"
                c_res["modes"][mode][std_key] = {}
                for mkey, (_, net) in models.items():
                    m_res = {}
                    se_cache = {}
                    for pname, xy_list in preds_by_method.items():
                        se_list, err_list = [], []
                        for xy_pred in xy_list:
                            se_i, err_i = score_positions(net, xy_pred, cohort, bounds, noise, opt_se)
                            se_list.append(se_i)
                            err_list.append(err_i)
                        m_res[pname] = aggregate_metrics(se_list, err_list, opt_se, masks)
                        se_cache[pname] = se_list[0]  # seed 1 for explorer
                    c_res["modes"][mode][std_key][mkey] = m_res

                    # Export representative noisy comparison (fourier_clean, 2 m GPS, seed 1) to SF explorer
                    if mkey == "fourier_clean" and np.isclose(loc_std, 2.0):
                        variant_name = (
                            "2m Correlated GNSS (road-snapped)"
                            if mode == "correlated"
                            else "2m Independent GPS (Kalman)"
                        )
                        pred_method = "road_snapped" if mode == "correlated" else "cv_kalman"
                        stale_xy_s1 = preds_by_method["stale"][0]
                        pred_xy_s1 = preds_by_method[pred_method][0]
                        for i in range(n):
                            f = frame(
                                int(cohort["anchors"][i]),
                                int(cohort["route_ids"][i]),
                                float(cohort["true_speed"][i]),
                                float(age * 1000.0),
                                cohort["start_xy"][i],
                                cohort["end_xy"][i],
                                {
                                    "Stale RM": float(se_cache["stale"][i]),
                                    "Predicted RM": float(se_cache[pred_method][i]),
                                    "Static RM (true location)": float(true_rm_se[mkey][i]),
                                },
                                float(opt_se[i]),
                                bool(cohort["los_end"][i]),
                                turn=bool(cohort["turn"][i]),
                                variant=variant_name,
                                detail=f"{cohort['label']}; {variant_name}; seed 1",
                            )
                            f["positions"] = {
                                "Stale report": stale_xy_s1[i].tolist(),
                                "Predicted": pred_xy_s1[i].tolist(),
                            }
                            explorer_frames.append(f)

        results[cname] = c_res
    return results, explorer_frames


def run_experiment_3b(cohorts, models, geoms, bounds, noise):
    """One error at a time: heading-only, speed-only, and combined realistic GNSS."""
    out = {}
    for cohort in cohorts:
        if cohort["name"] not in ("road_500ms", "speed_15m", "speed_30m"):
            continue
        masks = subgroup_masks(cohort)
        opt_se = cal_opt_SE(cohort["target_h"], noise)
        n = len(opt_se)
        age = cohort["age_s"]
        unit_dir = cohort["true_vel"] / np.maximum(cohort["true_speed"][:, None], 1e-12)
        base_theta = np.arctan2(unit_dir[:, 1], unit_dir[:, 0])

        c_out = dict(heading_only_deg={}, speed_only_ms={})

        # Heading-only sweep (0 m pos error, exact speed, straight CV with heading error)
        for deg in [0.0, 5.0, 15.0, 30.0]:
            xy_list = []
            for seed in GPS_SEEDS:
                rng = np.random.default_rng([seed, 301, int(deg)])
                dtheta = np.deg2rad(rng.normal(0.0, deg, size=n)) if deg > 0 else np.zeros(n)
                th = base_theta + dtheta
                v_vec = cohort["true_speed"][:, None] * np.stack([np.cos(th), np.sin(th)], axis=-1)
                xy_list.append(cohort["start_xy"] + v_vec * age)
            c_out["heading_only_deg"][f"{int(deg)}deg"] = {}
            for mkey, (_, net) in models.items():
                se_l, err_l = zip(*(score_positions(net, xy, cohort, bounds, noise, opt_se) for xy in xy_list))
                c_out["heading_only_deg"][f"{int(deg)}deg"][mkey] = aggregate_metrics(list(se_l), list(err_l), opt_se, masks)

        # Speed-only sweep (0 m pos error, exact route, speed error)
        for dv_std in [0.0, 1.0, 2.0, 5.0]:
            xy_list = []
            for seed in GPS_SEEDS:
                rng = np.random.default_rng([seed, 302, int(dv_std * 10)])
                v_hat = np.maximum(cohort["true_speed"] + (rng.normal(0.0, dv_std, size=n) if dv_std > 0 else 0.0), 0.0)
                pred = np.zeros((n, 2), dtype=float)
                for i in range(n):
                    starts, ends, lengths, cumulative = geoms[cohort["route_ids"][i]]
                    pred[i] = advance_along_route(starts, ends, lengths, cumulative, cohort["s0"][i], v_hat[i] * age)
                xy_list.append(pred)
            c_out["speed_only_ms"][f"{dv_std:g}ms"] = {}
            for mkey, (_, net) in models.items():
                se_l, err_l = zip(*(score_positions(net, xy, cohort, bounds, noise, opt_se) for xy in xy_list))
                c_out["speed_only_ms"][f"{dv_std:g}ms"][mkey] = aggregate_metrics(list(se_l), list(err_l), opt_se, masks)

        out[cohort["name"]] = c_out
    return out


def plot_results(res_3a, res_3b):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Figure 1: Model robustness & independent vs correlated GNSS across loc_std
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), constrained_layout=True)
    x = np.array(LOC_STDS)
    std_keys = [f"{s:g}m" for s in LOC_STDS]

    # Row 0: Compare the 3 models (baseline, wider_mlp, fourier_clean) on correlated road_snapped vs stale
    cohorts_plot = [("road_500ms", "Road speeds (500 ms)"), ("speed_15m", "15 m/s × 1 s (15 m)"), ("speed_30m", "30 m/s × 1 s (30 m)")]
    model_styles = [
        ("baseline", "Baseline RM", "tab:gray"),
        ("wider_mlp", "Wider MLP", "tab:orange"),
        ("fourier_clean", "Fourier MLP", "tab:blue"),
    ]
    for col, (ckey, title) in enumerate(cohorts_plot):
        ax = axes[0, col]
        for mkey, mlabel, color in model_styles:
            y_snap = [res_3a[ckey]["modes"]["correlated"][sk][mkey]["road_snapped"]["all"]["rate_percent"] for sk in std_keys]
            y_stale = [res_3a[ckey]["modes"]["correlated"][sk][mkey]["stale"]["all"]["rate_percent"] for sk in std_keys]
            ax.plot(x, y_snap, marker="o", color=color, lw=2, label=f"{mlabel} (road-snapped)")
            ax.plot(x, y_stale, marker="x", color=color, ls="--", alpha=0.6, label=f"{mlabel} (stale)")
        ax.set(xlabel="Radial RMS GPS error (m)", ylabel="RM / optimal mean rate (%)", title=f"{title} — Model comparison", ylim=(50, 95))
        ax.grid(alpha=0.25)
        if col == 0:
            ax.legend(fontsize=7.5, loc="lower left")

    # Row 1: Focus on fourier_clean — independent vs correlated GNSS predictors
    for col, (ckey, title) in enumerate(cohorts_plot):
        ax = axes[1, col]
        mkey = "fourier_clean"
        y_true = res_3a[ckey]["true_position_rm"][mkey]["all"]["rate_percent"]
        ax.axhline(y_true, color="black", ls=":", lw=1.2, label="True-pos RM")
        series = [
            ("independent", "stale", "Indep. GPS — Stale", "tab:gray", "--", "x"),
            ("independent", "cv_kalman", "Indep. GPS — Kalman", "tab:red", "-", "s"),
            ("correlated", "cv_kalman", "Corr. GNSS — Kalman", "tab:purple", "-", "^"),
            ("correlated", "cv_odometry", "Corr. GNSS — CV odo", "tab:orange", "-", "d"),
            ("correlated", "road_snapped", "Corr. GNSS — Road-snapped", "tab:blue", "-", "o"),
        ]
        for mode, pname, label, color, ls, mk in series:
            y = [res_3a[ckey]["modes"][mode][sk][mkey][pname]["all"]["rate_percent"] for sk in std_keys]
            ax.plot(x, y, marker=mk, color=color, ls=ls, lw=1.8, label=label)
        ax.set(xlabel="Radial RMS GPS error (m)", ylabel="RM / optimal mean rate (%)", title=f"{title} — Fourier MLP predictors", ylim=(50, 95))
        ax.grid(alpha=0.25)
        if col == 0:
            ax.legend(fontsize=7.5, loc="lower left")

    fig.suptitle("Step 3 SF Noisy Navigation: Independent GPS vs Correlated GNSS + Road-Snapping (3 seeds)")
    fig.savefig(OUT / "gps_noise_comparison.png", dpi=160)
    plt.close(fig)

    # Figure 2: One error at a time (heading-only & speed-only on 15 m and 30 m)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    degs = [0, 5, 15, 30]
    for mkey, mlabel, color in model_styles:
        y15 = [res_3b["speed_15m"]["heading_only_deg"][f"{d}deg"][mkey]["all"]["rate_percent"] for d in degs]
        y30 = [res_3b["speed_30m"]["heading_only_deg"][f"{d}deg"][mkey]["all"]["rate_percent"] for d in degs]
        axes[0].plot(degs, y15, marker="o", color=color, lw=2, label=f"{mlabel} (15 m)")
        axes[0].plot(degs, y30, marker="^", color=color, ls="--", lw=1.5, label=f"{mlabel} (30 m)")
    axes[0].set(xlabel="Heading error std (deg)", ylabel="RM / optimal mean rate (%)", title="Heading error only (0 m GPS, straight CV)", ylim=(60, 95))
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7.5)

    dvs = [0, 1, 2, 5]
    for mkey, mlabel, color in model_styles:
        y15 = [res_3b["speed_15m"]["speed_only_ms"][f"{d}ms"][mkey]["all"]["rate_percent"] for d in dvs]
        y30 = [res_3b["speed_30m"]["speed_only_ms"][f"{d}ms"][mkey]["all"]["rate_percent"] for d in dvs]
        axes[1].plot(dvs, y15, marker="o", color=color, lw=2, label=f"{mlabel} (15 m)")
        axes[1].plot(dvs, y30, marker="^", color=color, ls="--", lw=1.5, label=f"{mlabel} (30 m)")
    axes[1].set(xlabel="Speed error std (m/s)", ylabel="RM / optimal mean rate (%)", title="Speed error only (0 m GPS, along-route)", ylim=(60, 95))
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7.5)

    fig.suptitle("Step 3B: Isolated Heading and Speed Navigation Errors (SF, 3 seeds)")
    fig.savefig(OUT / "one_error_at_a_time.png", dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    t0 = perf_counter()

    cal = json.loads((STATIC / "calibration.json").read_text())
    scale = cal["channel_scale_train_max_abs"]
    bounds = np.array(cal["location_bounds_train"])
    noise = cal["noise_power"]

    routes, _ = ideal.replay()
    geoms = build_route_geoms(routes)
    run_self_tests(routes, geoms)

    models = load_models()
    cohorts = [
        prepare_road_speed_cohort(routes, geoms, scale),
        prepare_speed_sweep_cohort(routes, geoms, scale, 5.0, 1.0),
        prepare_speed_sweep_cohort(routes, geoms, scale, 15.0, 1.0),
        prepare_speed_sweep_cohort(routes, geoms, scale, 30.0, 1.0),
    ]

    res_3a, explorer_frames = run_experiment_3a(cohorts, models, geoms, bounds, noise)
    res_3b = run_experiment_3b(cohorts, models, geoms, bounds, noise)

    # Verify 0 m baseline reproduces Step 1 ablation numbers within 1e-4
    ablation = json.loads((ABLATION / "summary.json").read_text())
    for mkey in ["baseline", "wider_mlp", "fourier_clean"]:
        got = res_3a["speed_30m"]["true_position_rm"][mkey]["all"]["rate_percent"]
        exp = ablation["variants"][mkey]["speed_sweep"]["30m"]["all"]["predicted_percent"]
        assert abs(got - exp) < 1e-3, f"0 m replay mismatch for {mkey}: {got} vs {exp}"
    print("[VERIFIED] 0 m true-position RM matches Step 1 ablation to < 1e-3 pp.", flush=True)

    payload = dict(
        purpose="Step 3 paired noisy-navigation SF evaluation on frozen Option A datasets",
        conditions=dict(
            scene="san_francisco (Option A same-road interpolation, 200 m radius)",
            loc_stds_m=LOC_STDS,
            gps_seeds=GPS_SEEDS,
            report_times_s=REPORT_TIMES.tolist(),
            correlated_tau_s=TAU_S,
            correlated_jitter_m=JITTER_STD_M,
            odo_speed_std_m_s=ODO_SPEED_STD_MS,
            fading_ratio=0.1,
            noise_power=noise,
            models={k: v[0] for k, v in models.items()},
        ),
        experiment_3a=res_3a,
        experiment_3b=res_3b,
        elapsed_s=round(perf_counter() - t0, 2),
    )
    (OUT / "results.json").write_text(json.dumps(payload, indent=2) + "\n")

    plot_results(res_3a, res_3b)

    write_bundle(
        OUT,
        "SF noisy navigation (2m GPS)",
        explorer_frames,
        "Oracle (perfect current CSI)",
        "Option A SF noisy-navigation comparison (Fourier MLP, 2 m radial RMS GPS error, seed 1). Contrasts 2 m Independent GPS (Kalman) against 2 m Correlated GNSS (tau=5 s, road-snapped + 0.2 m/s speed noise). Static RM uses true current location; Oracle is perfect current CSI.",
        bundle_id="mobility/sf_noisy_r200_seed1",
    )

    # Print concise headline table
    print(f"\nCompleted Step 3 in {payload['elapsed_s']:.1f}s. Headline (All users, % of optimum):")
    for ckey in ["road_500ms", "speed_5m", "speed_15m", "speed_30m"]:
        print(f"\n--- {res_3a[ckey]['label']} (n={res_3a[ckey]['n']}) ---")
        for mkey in ["baseline", "wider_mlp", "fourier_clean"]:
            t_rm = res_3a[ckey]["true_position_rm"][mkey]["all"]["rate_percent"]
            i2_st = res_3a[ckey]["modes"]["independent"]["2m"][mkey]["stale"]["all"]["rate_percent"]
            i2_kf = res_3a[ckey]["modes"]["independent"]["2m"][mkey]["cv_kalman"]["all"]["rate_percent"]
            c2_kf = res_3a[ckey]["modes"]["correlated"]["2m"][mkey]["cv_kalman"]["all"]["rate_percent"]
            c2_sn = res_3a[ckey]["modes"]["correlated"]["2m"][mkey]["road_snapped"]["all"]["rate_percent"]
            c5_sn = res_3a[ckey]["modes"]["correlated"]["5m"][mkey]["road_snapped"]["all"]["rate_percent"]
            print(
                f"  {mkey:14s} | TrueRM={t_rm:5.2f} | 2m Indep: stale={i2_st:5.2f} KF={i2_kf:5.2f} | "
                f"2m Corr: KF={c2_kf:5.2f} RoadSnap={c2_sn:5.2f} | 5m Corr RoadSnap={c5_sn:5.2f}"
            )


if __name__ == "__main__":
    main()
