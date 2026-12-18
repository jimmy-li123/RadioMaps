"""Step 1 (Checklist): SF beam ageing and lifetime analysis on locked Option A datasets.

Measures how rapidly RM beams decay with:
  - displacement (0, 2.5, 5, 7.5, 15, 30 m),
  - road-speed report age (10, 50, 100, 200, 500 ms), and
  - BS-to-UE geometric bearing change (deg),
stratified by LoS/NLoS, straight/turn, and near-BS (<100 m) vs far-BS (>=100 m).

Compares pure stale ageing (0 m GPS), noisy stale (2 m GNSS), straight-line CV
odometry (2 m GNSS, unknown turns), road-snapped extrapolation (2 m GNSS, known
route), and current true-position RM across baseline, wider_mlp, and fourier_clean.
Zero new Sionna ray tracing.
"""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.experiments import evaluate_mobility_sf_ideal as ideal
from scripts.experiments import evaluate_mobility_sf_noisy as noisy
from utils.metrics import add_fading, cal_SE, cal_opt_SE
from utils.tracking import gnss_correlated_noise

STATIC = ROOT / "outputs/static/sf_r200_seed1_n1000"
IDEAL = ROOT / "outputs/mobility/sf_ideal_r200_seed1"
SPEED = ROOT / "outputs/mobility/sf_speed_sweep_seed1"
OUT = ROOT / "outputs/mobility/sf_beam_ageing_seed1"

BS_XY = np.array([322.0, -257.0])
NEAR_BS_M = 100.0
GPS_SEEDS = [1, 2, 3]
LOC_STD_M = 2.0
TAU_S = 5.0
JITTER_M = 0.2
ODO_SPEED_STD = 0.2
REPORT_TIMES = np.array([-0.4, -0.3, -0.2, -0.1, 0.0])

# Map each speed-sweep distance to a representative (speed_ms, age_s)
SWEEP_CASES = [
    (2.5, 5.0, 0.5),
    (5.0, 5.0, 1.0),
    (7.5, 15.0, 0.5),
    (15.0, 15.0, 1.0),
    (30.0, 30.0, 1.0),
]


def bearing_change_deg(start_xy, end_xy):
    b0 = np.arctan2(start_xy[:, 1] - BS_XY[1], start_xy[:, 0] - BS_XY[0])
    b1 = np.arctan2(end_xy[:, 1] - BS_XY[1], end_xy[:, 0] - BS_XY[0])
    return np.abs((b1 - b0 + np.pi) % (2.0 * np.pi) - np.pi) * 180.0 / np.pi


def interp_lifetime(distances, losses, threshold_pp):
    """First distance (m) where rate loss vs true-pos RM crosses threshold_pp."""
    d = np.asarray(distances, dtype=float)
    y = np.asarray(losses, dtype=float)
    if y[0] >= threshold_pp:
        return 0.0
    for i in range(1, len(d)):
        if y[i] >= threshold_pp:
            if y[i] == y[i - 1]:
                return float(d[i])
            frac = (threshold_pp - y[i - 1]) / (y[i] - y[i - 1])
            return float(d[i - 1] + frac * (d[i] - d[i - 1]))
    return None  # > max distance (30 m)


def evaluate_cohort_methods(cohort, models, geoms, bounds, noise):
    """Evaluate stale_0m, stale_2m, cv_odo_2m, road_snap_2m, true_pos_rm on a cohort."""
    opt_se = cal_opt_SE(cohort["target_h"], noise)
    n = len(opt_se)
    age = cohort["age_s"]
    unit_dir = cohort["true_vel"] / np.maximum(cohort["true_speed"][:, None], 1e-12)

    preds = {
        "true_pos_rm": [cohort["end_xy"]],
        "stale_0m": [cohort["start_xy"]],
        "stale_2m": [],
        "cv_odo_2m": [],
        "road_snap_2m": [],
    }
    for seed in GPS_SEEDS:
        rng = np.random.default_rng([seed, 400, int(round(age * 10000))])
        errs = gnss_correlated_noise(REPORT_TIMES, n, LOC_STD_M, tau_s=TAU_S, jitter_std=JITTER_M, rng=rng)
        rep = cohort["true_history"][-1] + errs[-1]
        v_hat = np.maximum(cohort["true_speed"] + rng.normal(0.0, ODO_SPEED_STD, size=n), 0.0)
        preds["stale_2m"].append(rep)
        preds["cv_odo_2m"].append(rep + (v_hat[:, None] * unit_dir) * age)
        snapped = np.zeros((n, 2), dtype=float)
        for i in range(n):
            g = geoms[cohort["route_ids"][i]]
            snapped[i] = noisy.local_project_and_advance(rep[i], g, cohort["s0"][i], v_hat[i] * age)
        preds["road_snap_2m"].append(snapped)

    dist_bs = np.linalg.norm(cohort["start_xy"] - BS_XY, axis=-1)
    near = dist_bs < NEAR_BS_M
    masks = {
        "all": np.ones(n, dtype=bool),
        "LoS": cohort["los_end"],
        "NLoS": ~cohort["los_end"],
        "straight": ~cohort["turn"],
        "turn": cohort["turn"],
        "near_bs_lt100m": near,
        "far_bs_ge100m": ~near,
    }

    res = {}
    per_trial = {}
    for mkey, (_, net) in models.items():
        res[mkey] = {}
        per_trial[mkey] = {}
        for pname, xy_list in preds.items():
            se_list = []
            for xy in xy_list:
                se, _ = noisy.score_positions(net, xy, cohort, bounds, noise, opt_se)
                se_list.append(se)
            se_stack = np.stack(se_list, axis=0)  # (S, N)
            per_trial[mkey][pname] = se_stack.mean(axis=0)  # mean across seeds per trial
            m_out = {}
            for gname, mask in masks.items():
                if not np.any(mask):
                    continue
                opt_m = float(opt_se[mask].mean())
                pcts = [float(100.0 * se_stack[s, mask].mean() / opt_m) for s in range(len(se_list))]
                m_out[gname] = dict(
                    n=int(mask.sum()),
                    rate_percent=float(np.mean(pcts)),
                    mean_bps_hz=float(se_stack[:, mask].mean()),
                )
            res[mkey][pname] = m_out
        # Attach ageing loss (true_pos_rm - method, in pp)
        for pname in ["stale_0m", "stale_2m", "cv_odo_2m", "road_snap_2m"]:
            for gname in res[mkey][pname]:
                res[mkey][pname][gname]["loss_vs_true_pp"] = float(
                    res[mkey]["true_pos_rm"][gname]["rate_percent"] - res[mkey][pname][gname]["rate_percent"]
                )
    return res, per_trial, opt_se, bearing_change_deg(cohort["start_xy"], cohort["end_xy"])


def prepare_road_age_cohort(routes, geoms, scale, age_idx):
    with np.load(IDEAL / "positions.npz") as p:
        pos = {k: p[k] for k in p.files}
    with np.load(IDEAL / "channels.npz") as c:
        raw = c["csi"]
        los = c["los"]
    h_all = add_fading((raw / scale).astype(np.complex64), 0.1, seed=1)
    m = pos["mapping"]
    age = float(pos["ages_s"][age_idx])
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
        k = min(int(np.searchsorted([s[1] for s in segments], t0, side="right")), len(segments) - 1)
        s0_arr[i] = cumulative[k] + (t0 - segments[k][0]) / (segments[k][1] - segments[k][0]) * lengths[k]
        tangent = (ends[k] - starts[k]) / max(lengths[k], 1e-18)
        true_speed[i] = float(pos["speed"][i])
        true_vel[i] = true_speed[i] * tangent

    return dict(
        name=f"age_{int(round(age * 1000))}ms",
        age_s=age,
        route_ids=pos["route"].astype(int),
        start_xy=pos["xyz"][m[:, 0], :2],
        end_xy=pos["xyz"][m[:, age_idx + 1], :2],
        true_history=true_history,
        true_vel=true_vel,
        true_speed=true_speed,
        s0=s0_arr,
        target_h=h_all[m[:, age_idx + 1]],
        los_end=los[m[:, age_idx + 1]],
        turn=pos["turn"][:, age_idx].astype(bool),
    )


def plot_figures(sweep_res, age_res, lifetimes, angle_bins_res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dists = [0.0, 2.5, 5.0, 7.5, 15.0, 30.0]
    d_keys = ["0m", "2.5m", "5m", "7.5m", "15m", "30m"]

    def get_loss(mkey, pname, gname):
        vals = []
        for dk in d_keys:
            if dk == "0m":
                g_use = gname if gname in sweep_res["0m"][mkey][pname] else "all"
                vals.append(0.0 if pname == "stale_0m" else sweep_res["0m"][mkey][pname][g_use]["loss_vs_true_pp"])
            else:
                vals.append(sweep_res[dk][mkey][pname][gname]["loss_vs_true_pp"])
        return vals

    # Figure 1: 2x2 Beam Ageing Curves
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), constrained_layout=True)

    # (a) Fourier MLP: LoS vs NLoS vs Turn (Stale 0m vs CV Odo 2m vs Road-Snap 2m)
    ax = axes[0, 0]
    for gname, label, color in [("LoS", "LoS", "tab:blue"), ("NLoS", "NLoS", "tab:orange"), ("turn", "Turn", "tab:red")]:
        ax.plot(dists, get_loss("fourier_clean", "stale_0m", gname), marker="o", lw=2, color=color, label=f"{label} — Stale (0 m)")
        ax.plot(dists, get_loss("fourier_clean", "cv_odo_2m", gname), marker="s", lw=1.6, ls="--", color=color, alpha=0.8, label=f"{label} — CV odo (2 m)")
        ax.plot(dists, get_loss("fourier_clean", "road_snap_2m", gname), marker="^", lw=1.6, ls=":", color=color, label=f"{label} — Road-snap (2 m)")
    ax.axhline(5.0, color="0.4", ls="--", lw=1.0)
    ax.axhline(10.0, color="0.4", ls=":", lw=1.0)
    ax.set(xlabel="Route distance moved (m)", ylabel="Rate loss vs true-pos RM (pp)", title="(a) Beam ageing by regime (Fourier MLP)")
    ax.legend(fontsize=7.2, ncol=2)
    ax.grid(alpha=0.25)

    # (b) Near BS (<100 m) vs Far BS (>=100 m)
    ax = axes[0, 1]
    for gname, label, color in [("near_bs_lt100m", "Near BS (<100 m)", "tab:purple"), ("far_bs_ge100m", "Far BS (>=100 m)", "tab:green")]:
        ax.plot(dists, get_loss("fourier_clean", "stale_0m", gname), marker="o", lw=2, color=color, label=f"{label} — Stale (0 m)")
        ax.plot(dists, get_loss("fourier_clean", "cv_odo_2m", gname), marker="s", lw=1.7, ls="--", color=color, label=f"{label} — CV odo (2 m)")
        ax.plot(dists, get_loss("fourier_clean", "road_snap_2m", gname), marker="^", lw=1.7, ls=":", color=color, label=f"{label} — Road-snap (2 m)")
    ax.axhline(5.0, color="0.4", ls="--", lw=1.0, label="5 pp threshold")
    ax.set(xlabel="Route distance moved (m)", ylabel="Rate loss vs true-pos RM (pp)", title="(b) Near-BS vs Far-BS beam ageing (Fourier MLP)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # (c) Bearing-change binning (shows ~3.2 deg 32-element ULA main-lobe cliff)
    ax = axes[1, 0]
    b_labels = [b["label"] for b in angle_bins_res["fourier_clean"]]
    bx = np.arange(len(b_labels))
    for pname, plabel, color, mk in [
        ("stale_0m", "Stale (0 m)", "tab:red", "o"),
        ("cv_odo_2m", "CV odo (2 m)", "tab:orange", "s"),
        ("road_snap_2m", "Road-snap (2 m)", "tab:blue", "^"),
    ]:
        y = [b[pname]["loss_vs_true_pp"] for b in angle_bins_res["fourier_clean"]]
        ax.plot(bx, y, marker=mk, lw=2, color=color, label=plabel)
    ax.axhline(5.0, color="0.4", ls="--", lw=1.0)
    ax.set(xticks=bx, xticklabels=b_labels, xlabel="BS-to-UE geometric bearing change", ylabel="Rate loss vs true-pos RM (pp)", title="(c) Decay vs bearing change (pooled 2.5–30 m, Fourier MLP)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # (d) Road-speed report age (10–500 ms) comparing all 3 models (Stale 0 m vs Road-snap 2 m)
    ax = axes[1, 1]
    ages_ms = [10, 50, 100, 200, 500]
    for mkey, mlabel, color in [("baseline", "Baseline RM", "tab:gray"), ("wider_mlp", "Wider MLP", "tab:orange"), ("fourier_clean", "Fourier MLP", "tab:blue")]:
        y_st = [age_res[f"{a}ms"][mkey]["stale_0m"]["all"]["loss_vs_true_pp"] for a in ages_ms]
        y_rs = [age_res[f"{a}ms"][mkey]["road_snap_2m"]["all"]["loss_vs_true_pp"] for a in ages_ms]
        ax.plot(ages_ms, y_st, marker="o", lw=2, color=color, label=f"{mlabel} — Stale (0 m)")
        ax.plot(ages_ms, y_rs, marker="^", lw=1.6, ls="--", color=color, label=f"{mlabel} — Road-snap (2 m)")
    ax.set(xlabel="Report age at road limits (ms)", ylabel="Rate loss vs true-pos RM (pp)", title="(d) Road-speed ageing (10–500 ms, n=200)")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)

    fig.suptitle("SF Beam Ageing & Lifetime (Option A, 2 m Correlated GNSS, 3 seeds)")
    fig.savefig(OUT / "beam_ageing_curves.png", dpi=160)
    plt.close(fig)

    # Figure 2: 5 pp Beam Lifetime bar chart across regimes (Fourier MLP)
    regimes = ["all", "LoS", "NLoS", "straight", "turn", "near_bs_lt100m", "far_bs_ge100m"]
    r_labels = ["All", "LoS", "NLoS", "Straight", "Turn", "Near BS\n(<100 m)", "Far BS\n(>=100 m)"]
    fig, ax = plt.subplots(figsize=(10.5, 4.4), constrained_layout=True)
    x = np.arange(len(regimes))
    w = 0.26
    for shift, pname, plabel, color in [
        (-w, "stale_0m", "Stale (0 m GPS)", "tab:red"),
        (0.0, "cv_odo_2m", "CV odometry (2 m GNSS)", "tab:orange"),
        (w, "road_snap_2m", "Road-snapped (2 m GNSS)", "tab:blue"),
    ]:
        vals = []
        capped = []
        for r in regimes:
            v = lifetimes["fourier_clean"][pname][r]["loss_5pp_m"]
            if v is None:
                vals.append(30.0)
                capped.append(True)
            else:
                vals.append(v)
                capped.append(False)
        bars = ax.bar(x + shift, vals, width=w, color=color, label=plabel)
        for bar, is_cap, val in zip(bars, capped, vals):
            txt = ">30m" if is_cap else f"{val:.1f}m"
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.6, txt, ha="center", va="bottom", fontsize=7.5, rotation=0)
    ax.set(xticks=x, xticklabels=r_labels, ylabel="Beam lifetime before 5 pp loss (m)", ylim=(0, 35.5),
           title="SF Beam Lifetime (distance until 5 pp drop vs True-pos RM, Fourier MLP)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(OUT / "beam_lifetime_summary.png", dpi=160)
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
    geoms = noisy.build_route_geoms(routes)
    models = noisy.load_models()

    # 1. Speed-sweep displacement curve (0, 2.5, 5, 7.5, 15, 30 m)
    sweep_res = {}
    pooled_angles = []
    pooled_opt = []
    pooled_se = {m: {p: [] for p in ["true_pos_rm", "stale_0m", "cv_odo_2m", "road_snap_2m"]} for m in models}

    # 0 m anchor on the 200 road-speed starts
    c0 = prepare_road_age_cohort(routes, geoms, scale, 0)
    with np.load(IDEAL / "positions.npz") as p, np.load(IDEAL / "channels.npz") as c:
        h0_all = add_fading((c["csi"] / scale).astype(np.complex64), 0.1, seed=1)
        m0 = p["mapping"][:, 0]
        c0["age_s"] = 0.0
        c0["end_xy"] = c0["start_xy"]
        c0["target_h"] = h0_all[m0]
        c0["los_end"] = c["los"][m0]
        c0["turn"] = np.zeros(len(m0), dtype=bool)
    res0, _, _, _ = evaluate_cohort_methods(c0, models, geoms, bounds, noise)
    sweep_res["0m"] = res0

    for dist, spd, age in SWEEP_CASES:
        cohort = noisy.prepare_speed_sweep_cohort(routes, geoms, scale, spd, age)
        res_d, pt_d, opt_d, ang_d = evaluate_cohort_methods(cohort, models, geoms, bounds, noise)
        sweep_res[f"{dist:g}m"] = res_d
        pooled_angles.append(ang_d)
        pooled_opt.append(opt_d)
        for mkey in models:
            for pname in pooled_se[mkey]:
                pooled_se[mkey][pname].append(pt_d[mkey][pname])

    # 2. Road-speed report-age curve (10, 50, 100, 200, 500 ms)
    age_res = {}
    for idx, age_ms in enumerate([10, 50, 100, 200, 500]):
        c_age = prepare_road_age_cohort(routes, geoms, scale, idx)
        res_a, _, _, _ = evaluate_cohort_methods(c_age, models, geoms, bounds, noise)
        age_res[f"{age_ms}ms"] = res_a

    # 3. Bearing-change bins across pooled 2.5..30 m trials
    all_ang = np.concatenate(pooled_angles)
    all_opt = np.concatenate(pooled_opt)
    bin_edges = [(0.0, 1.0, "0–1°"), (1.0, 3.0, "1–3°"), (3.0, 6.0, "3–6°"), (6.0, 12.0, "6–12°"), (12.0, 180.0, ">12°")]
    angle_bins_res = {}
    for mkey in models:
        angle_bins_res[mkey] = []
        cat_se = {p: np.concatenate(pooled_se[mkey][p]) for p in pooled_se[mkey]}
        for lo, hi, lbl in bin_edges:
            mask = (all_ang >= lo) & (all_ang < hi)
            opt_m = float(all_opt[mask].mean())
            entry = dict(label=lbl, n=int(mask.sum()))
            true_pct = float(100.0 * cat_se["true_pos_rm"][mask].mean() / opt_m)
            entry["true_pos_rm"] = dict(rate_percent=true_pct)
            for pname in ["stale_0m", "cv_odo_2m", "road_snap_2m"]:
                pct = float(100.0 * cat_se[pname][mask].mean() / opt_m)
                entry[pname] = dict(rate_percent=pct, loss_vs_true_pp=true_pct - pct)
            angle_bins_res[mkey].append(entry)

    # 4. Beam-lifetime thresholds (2 pp, 5 pp, 10 pp loss vs True-pos RM)
    dists_num = [0.0, 2.5, 5.0, 7.5, 15.0, 30.0]
    d_keys = ["0m", "2.5m", "5m", "7.5m", "15m", "30m"]
    regimes = ["all", "LoS", "NLoS", "straight", "turn", "near_bs_lt100m", "far_bs_ge100m"]
    lifetimes = {}
    for mkey in models:
        lifetimes[mkey] = {}
        for pname in ["stale_0m", "stale_2m", "cv_odo_2m", "road_snap_2m"]:
            lifetimes[mkey][pname] = {}
            for r in regimes:
                losses = []
                for dk in d_keys:
                    if dk == "0m":
                        # 0 m anchor has no turns; use 0.0 for stale_0m and all-users loss for noisy 2m
                        if pname == "stale_0m":
                            losses.append(0.0)
                        else:
                            g_use = r if r in sweep_res["0m"][mkey][pname] else "all"
                            losses.append(sweep_res["0m"][mkey][pname][g_use]["loss_vs_true_pp"])
                    else:
                        losses.append(sweep_res[dk][mkey][pname][r]["loss_vs_true_pp"])
                lifetimes[mkey][pname][r] = dict(
                    loss_2pp_m=interp_lifetime(dists_num, losses, 2.0),
                    loss_5pp_m=interp_lifetime(dists_num, losses, 5.0),
                    loss_10pp_m=interp_lifetime(dists_num, losses, 10.0),
                    loss_at_30m_pp=float(losses[-1]),
                )

    payload = dict(
        purpose="SF beam ageing and lifetime analysis on locked Option A datasets",
        conditions=dict(
            scene="san_francisco (Option A same-road interpolation, 200 m radius)",
            gnss_mode="correlated Gauss-Markov (tau=5 s, jitter=0.2 m, loc_std=2.0 m, speed_std=0.2 m/s, 3 seeds)",
            fading_ratio=0.1,
            noise_power=noise,
        ),
        displacement_sweep=sweep_res,
        road_age_sweep=age_res,
        bearing_change_bins=angle_bins_res,
        lifetimes_m=lifetimes,
        elapsed_s=round(perf_counter() - t0, 2),
    )
    (OUT / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    plot_figures(sweep_res, age_res, lifetimes, angle_bins_res)

    print(f"Completed beam ageing analysis in {payload['elapsed_s']:.1f}s.")
    print("\n=== Fourier MLP Beam Lifetime (distance in m until 5 pp / 10 pp loss vs True-pos RM) ===")
    for r in regimes:
        s5 = lifetimes["fourier_clean"]["stale_0m"][r]["loss_5pp_m"]
        c5 = lifetimes["fourier_clean"]["cv_odo_2m"][r]["loss_5pp_m"]
        r5 = lifetimes["fourier_clean"]["road_snap_2m"][r]["loss_5pp_m"]
        s10 = lifetimes["fourier_clean"]["stale_0m"][r]["loss_10pp_m"]
        c10 = lifetimes["fourier_clean"]["cv_odo_2m"][r]["loss_10pp_m"]
        fmt = lambda v: ">30.0m" if v is None else f"{v:5.1f}m"
        print(f"  {r:15s} | 5pp: Stale={fmt(s5)} CVOdo={fmt(c5)} RoadSnap={fmt(r5)} | 10pp: Stale={fmt(s10)} CVOdo={fmt(c10)}")
    print("\n=== Bearing-change bins (Fourier MLP, loss vs True-pos RM in pp) ===")
    for b in angle_bins_res["fourier_clean"]:
        print(
            f"  {b['label']:6s} (n={b['n']:3d}) | Stale={b['stale_0m']['loss_vs_true_pp']:5.2f}pp | "
            f"CVOdo={b['cv_odo_2m']['loss_vs_true_pp']:5.2f}pp | RoadSnap={b['road_snap_2m']['loss_vs_true_pp']:5.2f}pp"
        )


if __name__ == "__main__":
    main()
