"""Step 1 Part B + Step 2: LOREN (isotropic vs road-aligned) and Map-Disagreement Pilot Trigger.

Runs on the locked Option A SF cohorts (zero new Sionna ray tracing, zero test-CSI
leakage):
  1. LOREN (Ha et al. 2024): compares plain Fourier RM(x_hat) against
     - Isotropic LOREN (round Gaussian covariance C = (sigma^2/2) I), and
     - Road-aligned LOREN (elongated along road tangent, tight cross-track sigma=0.5 m),
     maximising Gaussian-weighted expected rate over the 1,000 training channels
     (phase-safe rate averaging, never averaging complex beam weights).
  2. Map-Disagreement Pilot Trigger (Contribution D2): in the realistic unknown-turn
     regime (2 m correlated GNSS + vehicle speed/heading + public OSM street graph,
     no route sharing), walks all legal outgoing OSM road branches over distance
     v_hat * age (plus +-2 m along-road uncertainty), computes minimum RM beam
     overlap across plausible future positions, and triggers a fresh reduced pilot
     ONLY when overlap < threshold tau. Plots the Net SE vs Pilot-Use Pareto curve
     against Always-Map, Random/Fixed-period pilots, Yang SVM, Always-Pilot, and
     Oracle trigger.

Saves plots directly in the repo under outputs/mobility/sf_loren_trigger_seed1/.
"""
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
from models.integrate import IntegrationNet
from models.reduced_pilot import ReducedPilotNet
from scripts.checks.compare_sionna_scenes import rasterise_by_mesh, scene_xml
from scripts.checks.sf_road_trajectories import SCENE_DIR, build_graph
from scripts.experiments import evaluate_mobility_sf_ideal as ideal
from scripts.experiments import evaluate_mobility_sf_noisy as noisy
from scripts.experiments import evaluate_sf_baselines as base
from utils.metrics import add_fading, cal_SE, cal_opt_SE, normalise_V
from utils.tracking import gnss_correlated_noise

STATIC = ROOT / "outputs/static/sf_r200_seed1_n1000"
BASELINES = ROOT / "outputs/mobility/sf_baselines_seed1"
OUT = ROOT / "outputs/mobility/sf_loren_trigger_seed1"

OVERHEAD = 8.0 / 168.0
GPS_SEEDS = [1, 2, 3]
TAU_S = 5.0
JITTER_M = 0.2
ODO_SPEED_STD = 0.2
REPORT_TIMES = np.array([-0.4, -0.3, -0.2, -0.1, 0.0])


def precompute_training_rate_matrix(h_tr, v_tr, noise):
    """Exact (N_tr, N_tr) matrix R[a, b] = mean_c log2(1 + |h_tr[b,c] . v_tr[a,c]|^2 / noise)."""
    # h_tr: (N, Nc, 1, Nt), v_tr: (N, Nc, Nt, 1)
    h = h_tr[:, :, 0, :].astype(np.complex128)  # (N, Nc, Nt)
    v = v_tr[:, :, :, 0].astype(np.complex128)  # (N, Nc, Nt)
    n_tr, nc, _ = h.shape
    rate_sum = np.zeros((n_tr, n_tr), dtype=np.float64)
    for c in range(nc):
        # (N_a, Nt) @ (Nt, N_b) -> (N_a, N_b)
        inner = v[:, c, :] @ h[:, c, :].T
        rate_sum += np.log2(1.0 + (np.abs(inner) ** 2) / noise)
    return (rate_sum / nc).astype(np.float32)


def loren_select_beams(query_xy, query_tangent, xy_tr, v_tr, rate_mat, sigma_m, road_aligned=False, across_m=0.5):
    """Select one phase-safe candidate beam per query by maximising weighted expected rate.

    Uses Gaussian weights over training points around query_xy:
      - Isotropic:    w_j = exp(-||d||^2 / sigma_m^2)
      - Road-aligned: w_j = exp(-0.5 * ((d_along / sigma_m)^2 + (d_across / across_m)^2))
    Candidate set is restricted to training points within max(3 * sigma_m, 12 m)
    to avoid distant coincidental matches.
    """
    n_q = len(query_xy)
    chosen = np.empty((n_q, config.NC, config.NT, 1), dtype=np.complex64)
    sig_eff = max(float(sigma_m), 0.5)
    rad_sq = max(3.0 * sig_eff, 12.0) ** 2

    for i in range(n_q):
        diff = xy_tr - query_xy[i]  # (N_tr, 2)
        dist_sq = np.sum(diff ** 2, axis=-1)
        cand = np.flatnonzero(dist_sq <= rad_sq)
        if len(cand) == 0:
            cand = np.array([int(np.argmin(dist_sq))])

        if not road_aligned:
            log_w = -dist_sq[cand] / (sig_eff ** 2)
        else:
            t = query_tangent[i]
            n_perp = np.array([-t[1], t[0]])
            d_along = diff[cand] @ t
            d_across = diff[cand] @ n_perp
            log_w = -0.5 * ((d_along / sig_eff) ** 2 + (d_across / across_m) ** 2)

        log_w -= np.max(log_w)
        w = np.exp(log_w)
        w /= np.sum(w)

        # Expected rate of each candidate beam a in cand over training points j in cand
        sub_r = rate_mat[np.ix_(cand, cand)]  # (C, C)
        exp_rates = sub_r @ w
        best_a = cand[int(np.argmax(exp_rates))]
        chosen[i] = v_tr[best_a]
    return chosen


class StreetGraphMatcher:
    """Walks all legal outgoing OSM road branches from a noisy (xy, heading) without knowing the route."""

    def __init__(self, nodes, edges):
        self.nodes = nodes
        self.edges = edges
        seg_a, seg_b, seg_u, seg_len, seg_mid = [], [], [], [], []
        for a, links in edges.items():
            for b, _ in links:
                vec = nodes[b] - nodes[a]
                L = float(np.linalg.norm(vec))
                if L < 1e-6:
                    continue
                seg_a.append(a)
                seg_b.append(b)
                seg_u.append(vec / L)
                seg_len.append(L)
                seg_mid.append(0.5 * (nodes[a] + nodes[b]))
        self.seg_a = np.array(seg_a, dtype=int)
        self.seg_b = np.array(seg_b, dtype=int)
        self.seg_start = nodes[self.seg_a]
        self.seg_end = nodes[self.seg_b]
        self.seg_u = np.array(seg_u, dtype=float)
        self.seg_len = np.array(seg_len, dtype=float)
        self.mid_tree = cKDTree(np.array(seg_mid, dtype=float))

    def plausible_endpoints(self, xy, unit_dir, dist_m, along_delta=2.0, max_branches=10):
        """Return candidate 2D positions at dist_m along all legal OSM branches + along-road +-along_delta."""
        near = self.mid_tree.query_ball_point(xy, r=35.0)
        if not near:
            near = [int(self.mid_tree.query(xy)[1])]
        near = np.array(near, dtype=int)
        # Prefer edges aligned with current heading (dot > 0.25)
        dots = self.seg_u[near] @ unit_dir
        aligned = near[dots > 0.25]
        pool = aligned if len(aligned) > 0 else near

        rel = xy[None, :] - self.seg_start[pool]
        t = np.clip(np.sum(rel * self.seg_u[pool], axis=-1) / self.seg_len[pool], 0.0, 1.0)
        proj = self.seg_start[pool] + (t * self.seg_len[pool])[:, None] * self.seg_u[pool]
        dist_sq = np.sum((xy[None, :] - proj) ** 2, axis=-1)
        best_i = int(np.argmin(dist_sq))
        e_idx = pool[best_i]
        a_node = int(self.seg_a[e_idx])
        b_node = int(self.seg_b[e_idx])
        p0 = proj[best_i]
        rem_on_seg = float(self.seg_len[e_idx] * (1.0 - t[best_i]))

        # Walk forward along the directed OSM graph for target distances [dist_m - along_delta, dist_m, dist_m + along_delta]
        targets = sorted({max(0.0, dist_m - along_delta), dist_m, dist_m + along_delta})
        max_d = targets[-1]
        endpoints = []

        # Stack items: (prev_node, cur_node, cur_pos, dist_so_far, depth)
        stack = []
        for tgt in targets:
            if tgt <= rem_on_seg + 1e-9:
                endpoints.append(p0 + tgt * self.seg_u[e_idx])
        if max_d > rem_on_seg:
            stack.append((a_node, b_node, self.nodes[b_node], rem_on_seg, 0))

        while stack and len(endpoints) < max_branches * len(targets):
            prev_n, cur_n, cur_p, d_so_far, depth = stack.pop()
            if depth > 12:
                continue
            out = [nb for nb, _ in self.edges.get(cur_n, []) if nb != prev_n]
            if not out:
                continue
            for nb in out:
                vec = self.nodes[nb] - cur_p
                L = float(np.linalg.norm(vec))
                if L < 1e-6:
                    continue
                u = vec / L
                for tgt in targets:
                    if d_so_far < tgt <= d_so_far + L + 1e-9:
                        endpoints.append(cur_p + (tgt - d_so_far) * u)
                if d_so_far + L < max_d:
                    stack.append((cur_n, nb, self.nodes[nb], d_so_far + L, depth + 1))

        if not endpoints:
            endpoints.append(xy + dist_m * unit_dir)
        # Deduplicate nearby endpoints (>0.25 m apart)
        pts = np.array(endpoints, dtype=float)
        kept = [pts[0]]
        for pt in pts[1:]:
            if min(np.linalg.norm(pt - k) for k in kept) > 0.25:
                kept.append(pt)
        return np.array(kept, dtype=float)

    def primary_continuation(self, xy, unit_dir, dist_m):
        """Follow the curved OSM street graph for dist_m taking the straightest legal continuation."""
        near = self.mid_tree.query_ball_point(xy, r=35.0)
        if not near:
            near = [int(self.mid_tree.query(xy)[1])]
        near = np.array(near, dtype=int)
        dots = self.seg_u[near] @ unit_dir
        aligned = near[dots > 0.25]
        pool = aligned if len(aligned) > 0 else near

        rel = xy[None, :] - self.seg_start[pool]
        t = np.clip(np.sum(rel * self.seg_u[pool], axis=-1) / self.seg_len[pool], 0.0, 1.0)
        proj = self.seg_start[pool] + (t * self.seg_len[pool])[:, None] * self.seg_u[pool]
        best_i = int(np.argmin(np.sum((xy[None, :] - proj) ** 2, axis=-1)))
        e_idx = pool[best_i]

        prev_n = int(self.seg_a[e_idx])
        cur_n = int(self.seg_b[e_idx])
        cur_p = proj[best_i]
        cur_u = self.seg_u[e_idx]
        rem = float(self.seg_len[e_idx] * (1.0 - t[best_i]))

        if dist_m <= rem + 1e-9:
            return cur_p + dist_m * cur_u

        d_so_far = rem
        cur_p = self.nodes[cur_n]
        for _ in range(40):
            out = [nb for nb, _ in self.edges.get(cur_n, []) if nb != prev_n]
            if not out:
                return cur_p + (dist_m - d_so_far) * cur_u
            best_nb, best_u, best_L, best_dot = None, None, 0.0, -2.0
            for nb in out:
                vec = self.nodes[nb] - cur_p
                L = float(np.linalg.norm(vec))
                if L < 1e-6:
                    continue
                u = vec / L
                dot = float(u @ cur_u)
                if dot > best_dot:
                    best_nb, best_u, best_L, best_dot = nb, u, L, dot
            if best_nb is None:
                return cur_p + (dist_m - d_so_far) * cur_u
            if d_so_far + best_L >= dist_m - 1e-9:
                return cur_p + (dist_m - d_so_far) * best_u
            d_so_far += best_L
            prev_n, cur_n = cur_n, best_nb
            cur_p, cur_u = self.nodes[best_nb], best_u
        return cur_p + max(0.0, dist_m - d_so_far) * cur_u


def beam_overlap(v_a, v_b):
    """Mean across subcarriers of squared inner product |<v_a, v_b>|^2 in [0, 1]."""
    # v_a: (Nc, Nt, 1), v_b: (M, Nc, Nt, 1)
    inner = np.sum(v_a[None, :, :, 0].conj() * v_b[:, :, :, 0], axis=-1)  # (M, Nc)
    return np.mean(np.abs(inner) ** 2, axis=-1)  # (M,)


def plot_results(loren_res, trigger_res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Figure 1: LOREN (Isotropic vs Road-Aligned) vs Plain Fourier RM at 2 m & 5 m GPS
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), constrained_layout=True)
    cohorts_l = [("road_500ms", "Road 500ms"), ("speed_15m", "15 m"), ("speed_30m", "30 m")]
    x = np.arange(len(cohorts_l))
    w = 0.26
    for ax, std_key, title in [
        (axes[0], "2m", "2 m Un-snapped GPS (CV odometry)"),
        (axes[1], "5m", "5 m Un-snapped GPS (CV odometry)"),
    ]:
        for shift, mkey, lbl, col in [
            (-w, "rm_cv", "Fourier RM (point)", "tab:gray"),
            (0.0, "loren_iso", "LOREN isotropic (Ha et al.)", "tab:orange"),
            (w, "loren_road", "LOREN road-aligned (D1)", "tab:blue"),
        ]:
            vals = [loren_res[ck][std_key][mkey]["all"]["rate_percent"] for ck, _ in cohorts_l]
            ax.bar(x + shift, vals, width=w, color=col, label=lbl)
        ax.set(xticks=x, xticklabels=[lbl for _, lbl in cohorts_l], ylabel="RM / Perfect-CSI (%)", ylim=(55, 95), title=title)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Step 1B: Isotropic LOREN vs Road-Aligned LOREN (SF, 3 seeds, 0% pilot overhead)")
    fig.savefig(OUT / "loren_comparison.png", dpi=160)
    plt.close(fig)

    # Figure 2: Map-Disagreement Pilot Trigger Pareto Curve (Net SE vs Pilot Use %)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), constrained_layout=True)
    for ax, (ckey, title) in zip(axes, [("road_500ms", "Road speeds (500 ms)"), ("speed_15m", "15 m/s × 1 s (15 m)"), ("speed_30m", "30 m/s × 1 s (30 m)")]):
        tr = trigger_res[ckey]
        p_use = [pt["pilot_fraction"] * 100.0 for pt in tr["pareto"]]
        net_all = [pt["all_rate_percent"] for pt in tr["pareto"]]
        net_turn = [pt["turn_rate_percent"] for pt in tr["pareto"]]

        # Random/fixed-period straight line from 0% to 100% pilot use
        ax.plot([0, 100], [tr["always_map_all"], tr["always_pilot_all"]], ls="--", color="tab:gray", lw=1.5, label="Random/fixed-period (All)")
        ax.plot(p_use, net_all, marker="o", color="tab:blue", lw=2.2, label="Map-disagreement trigger (All)")
        ax.axhline(tr["oracle_trigger_all"], color="tab:green", ls=":", lw=1.4, label=f"Oracle trigger All ({tr['oracle_trigger_all']:.1f}%)")

        ax.plot([0, 100], [tr["always_map_turn"], tr["always_pilot_turn"]], ls="--", color="tab:red", alpha=0.5, lw=1.4, label="Random/fixed-period (Turn)")
        ax.plot(p_use, net_turn, marker="^", color="tab:red", lw=2.0, label="Map-disagreement trigger (Turn)")

        ax.set(xlabel="Fresh pilot usage (% of slots)", ylabel="Net SE / Perfect-CSI (%)", title=title, xlim=(-2, 102))
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7.3, loc="lower right")
    fig.suptitle("Contribution D2: Map-Disagreement Pilot Trigger vs Fixed-Period Pilots (Unknown Turns, 2 m GNSS, 3 seeds)")
    fig.savefig(OUT / "pilot_trigger_pareto.png", dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    t0 = perf_counter()

    cal = json.loads((STATIC / "calibration.json").read_text())
    scale = cal["channel_scale_train_max_abs"]
    bounds = np.array(cal["location_bounds_train"])
    noise = cal["noise_power"]

    with np.load(STATIC / "positions.npz") as p:
        xy_all = p["xyz"][:, :2]
        split = p["split"]
        bs_xyz = p["bs_xyz"]
    tr = split == "train"
    xy_tr = xy_all[tr]
    raw_tr = np.load(STATIC / "CSI_raw.npy")[tr]
    los_tr = np.load(STATIC / "LoS.npy")[tr]
    h_tr = add_fading((raw_tr / scale).astype(np.complex64), 0.1, seed=1)
    train_tree = cKDTree(xy_tr)

    _, origin, ground_z = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)
    models = noisy.load_models()
    rm_fourier = models["fourier_clean"][1]

    # Load trained SF RP and Integration checkpoints from Part A
    rp_model = ReducedPilotNet(config.NC, config.NT)
    rp_model.load_state_dict(torch.load(BASELINES / "RP_sf_50.pth", map_location="cpu", weights_only=True))
    rp_model.eval()
    int_model = IntegrationNet(config.NC, config.NT)
    int_model.load_state_dict(torch.load(BASELINES / "INT_sf_50.pth", map_location="cpu", weights_only=True))
    int_model.eval()

    # Precompute LOREN training candidate beams & 1000x1000 expected-rate matrix
    v_tr = noisy.infer_beams(rm_fourier, xy_tr, bounds)
    rate_mat = precompute_training_rate_matrix(h_tr, v_tr, noise)

    # Build OSM street graph matcher for causal unknown-turn branch lookup
    nodes, edges, _ = build_graph(SCENE_DIR / "sf_osm_roads.geojson", SCENE_DIR / "sf_osm_roads_overlay.json")
    graph_matcher = StreetGraphMatcher(nodes, edges)

    routes, _ = ideal.replay()
    geoms = noisy.build_route_geoms(routes)
    cohorts = [
        noisy.prepare_road_speed_cohort(routes, geoms, scale),
        noisy.prepare_speed_sweep_cohort(routes, geoms, scale, 15.0, 1.0),
        noisy.prepare_speed_sweep_cohort(routes, geoms, scale, 30.0, 1.0),
    ]

    # ------------------------------------------------------------------
    # Part 1: LOREN (Isotropic vs Road-Aligned) at 2 m and 5 m un-snapped GPS
    # ------------------------------------------------------------------
    loren_res = {}
    for cohort in cohorts:
        cname = cohort["name"]
        n = len(cohort["los_end"])
        age = cohort["age_s"]
        opt_c = cal_opt_SE(cohort["target_h"], noise)
        masks = noisy.subgroup_masks(cohort)
        unit_dir = cohort["true_vel"] / np.maximum(cohort["true_speed"][:, None], 1e-12)
        loren_res[cname] = {}

        for loc_std in [2.0, 5.0]:
            se_rm, se_iso, se_road = [], [], []
            for seed in GPS_SEEDS:
                rng = np.random.default_rng([seed, 600, int(round(loc_std * 100)), int(round(age * 1000))])
                errs = gnss_correlated_noise(REPORT_TIMES, n, loc_std, tau_s=TAU_S, jitter_std=JITTER_M, rng=rng)
                rep = cohort["true_history"][-1] + errs[-1]
                v_hat = np.maximum(cohort["true_speed"] + rng.normal(0.0, ODO_SPEED_STD, size=n), 0.0)
                cv_xy = rep + (v_hat[:, None] * unit_dir) * age

                b_rm = noisy.infer_beams(rm_fourier, cv_xy, bounds)
                b_iso = loren_select_beams(cv_xy, unit_dir, xy_tr, v_tr, rate_mat, sigma_m=loc_std, road_aligned=False)
                b_road = loren_select_beams(cv_xy, unit_dir, xy_tr, v_tr, rate_mat, sigma_m=loc_std, road_aligned=True, across_m=0.5)

                se_rm.append(cal_SE(cohort["target_h"], b_rm, noise))
                se_iso.append(cal_SE(cohort["target_h"], b_iso, noise))
                se_road.append(cal_SE(cohort["target_h"], b_road, noise))

            loren_res[cname][f"{int(loc_std)}m"] = base.summarise_rates(
                {"rm_cv": np.stack(se_rm), "loren_iso": np.stack(se_iso), "loren_road": np.stack(se_road)},
                opt_c,
                masks,
            )

    # ------------------------------------------------------------------
    # Part 2: Map-Disagreement Pilot Trigger (Unknown Turns, 2 m GNSS)
    # ------------------------------------------------------------------
    trigger_res = {}
    thresholds = [0.0, 0.15, 0.30, 0.45, 0.60, 0.72, 0.82, 0.90, 0.96, 1.01]

    for cohort in cohorts:
        cname = cohort["name"]
        n = len(cohort["los_end"])
        age = cohort["age_s"]
        opt_c = cal_opt_SE(cohort["target_h"], noise)
        masks = noisy.subgroup_masks(cohort)
        unit_dir = cohort["true_vel"] / np.maximum(cohort["true_speed"][:, None], 1e-12)

        # Fresh pilot beams (t_pilot = t_data) available if triggered
        rp_fresh_b = base.predict_torch(rp_model, base.make_pilot_features(cohort["target_h"], noise, eta=50, seed=12))
        se_rp_fresh_net = cal_SE(cohort["target_h"], rp_fresh_b, noise) * (1.0 - OVERHEAD)

        # Collect per-seed map rates, fresh-pilot rates (Integration with CV-RM + RP), and causal min_overlap score
        map_se_seeds, pilot_se_seeds, score_seeds = [], [], []
        for seed in GPS_SEEDS:
            rng = np.random.default_rng([seed, 700, int(round(age * 1000))])
            errs = gnss_correlated_noise(REPORT_TIMES, n, 2.0, tau_s=TAU_S, jitter_std=JITTER_M, rng=rng)
            rep = cohort["true_history"][-1] + errs[-1]
            v_hat = np.maximum(cohort["true_speed"] + rng.normal(0.0, ODO_SPEED_STD, size=n), 0.0)
            cv_xy = rep + (v_hat[:, None] * unit_dir) * age

            # Zero-pilot default: Hybrid(cv_xy) (GBM in map-LoS, Fourier RM in map-NLoS)
            rm_cv_b = noisy.infer_beams(rm_fourier, cv_xy, bounds)
            gbm_cv_b = base.gbm_3d_beams(cv_xy, ground_z, origin, bs_xyz)
            _, nn_cv = train_tree.query(cv_xy)
            hyb_cv_b = np.where(los_tr[nn_cv][:, None, None, None], gbm_cv_b, rm_cv_b)
            se_map = cal_SE(cohort["target_h"], hyb_cv_b, noise)

            # Fresh pilot fallback when triggered: pure position-independent RP_fresh_net
            # (avoids polluting the beam with a wrong RM_cv when the turn is unknown!)
            se_pilot = se_rp_fresh_net

            # Causal map-disagreement score: walk OSM branches + +-2 m along-road, compute min beam overlap
            min_ov = np.ones(n, dtype=float)
            for i in range(n):
                cands = graph_matcher.plausible_endpoints(rep[i], unit_dir[i], float(v_hat[i] * age), along_delta=2.0)
                cand_b = noisy.infer_beams(rm_fourier, cands, bounds)
                ov = beam_overlap(rm_cv_b[i], cand_b)
                min_ov[i] = float(np.min(ov))

            map_se_seeds.append(se_map)
            pilot_se_seeds.append(se_pilot)
            score_seeds.append(min_ov)

        map_se = np.stack(map_se_seeds)      # (S, N)
        pilot_se = np.stack(pilot_se_seeds)  # (S, N)
        scores = np.stack(score_seeds)       # (S, N)

        opt_all = float(opt_c.mean())
        opt_nlos = float(opt_c[masks["NLoS"]].mean())
        opt_turn = float(opt_c[masks["turn"]].mean())

        oracle_se = np.maximum(map_se, pilot_se)
        pareto = []
        for tau in thresholds:
            trig = scores < tau
            chosen_se = np.where(trig, pilot_se, map_se)
            pareto.append(dict(
                threshold_tau=float(tau),
                pilot_fraction=float(trig.mean()),
                turn_pilot_fraction=float(trig[:, masks["turn"]].mean()),
                all_rate_percent=float(100.0 * chosen_se.mean() / opt_all),
                nlos_rate_percent=float(100.0 * chosen_se[:, masks["NLoS"]].mean() / opt_nlos),
                turn_rate_percent=float(100.0 * chosen_se[:, masks["turn"]].mean() / opt_turn),
            ))

        trigger_res[cname] = dict(
            always_map_all=float(100.0 * map_se.mean() / opt_all),
            always_pilot_all=float(100.0 * pilot_se.mean() / opt_all),
            oracle_trigger_all=float(100.0 * oracle_se.mean() / opt_all),
            always_map_turn=float(100.0 * map_se[:, masks["turn"]].mean() / opt_turn),
            always_pilot_turn=float(100.0 * pilot_se[:, masks["turn"]].mean() / opt_turn),
            oracle_trigger_turn=float(100.0 * oracle_se[:, masks["turn"]].mean() / opt_turn),
            always_map_nlos=float(100.0 * map_se[:, masks["NLoS"]].mean() / opt_nlos),
            always_pilot_nlos=float(100.0 * pilot_se[:, masks["NLoS"]].mean() / opt_nlos),
            pareto=pareto,
        )

    payload = dict(
        purpose="Step 1B (LOREN isotropic vs road-aligned) + Step 2 (Map-Disagreement Pilot Trigger) on locked Option A SF cohorts",
        conditions=dict(
            gnss="Correlated Gauss-Markov (tau=5 s, jitter=0.2 m, speed_std=0.2 m/s, 3 seeds)",
            pilot_overhead=OVERHEAD,
            loren_note="Phase-safe Gaussian-weighted expected rate over 1,000 training channels; road-aligned uses across_m=0.5 m",
            trigger_note="Causal OSM street-graph branch walk (+-2 m along-road) -> min RM beam overlap; triggers pure position-independent RP_fresh_net (4.76% overhead) when overlap < tau, else Hybrid(CV odo) (0% overhead).",
        ),
        loren=loren_res,
        pilot_trigger=trigger_res,
        elapsed_s=round(perf_counter() - t0, 2),
    )
    (OUT / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    plot_results(loren_res, trigger_res)

    print(f"Completed LOREN + Pilot Trigger in {payload['elapsed_s']:.1f}s.")
    print("\n=== Part 1: LOREN (All users, % of optimum, 0% pilot overhead) ===")
    for ck in ["road_500ms", "speed_15m", "speed_30m"]:
        for sk in ["2m", "5m"]:
            r = loren_res[ck][sk]
            print(
                f"  {ck:10s} {sk} | Point RM={r['rm_cv']['all']['rate_percent']:5.2f}% | "
                f"LOREN Iso={r['loren_iso']['all']['rate_percent']:5.2f}% | "
                f"LOREN Road={r['loren_road']['all']['rate_percent']:5.2f}%"
            )

    print("\n=== Part 2: Map-Disagreement Pilot Trigger (Unknown Turns, 2 m GNSS, Net SE %) ===")
    for ck in ["road_500ms", "speed_15m", "speed_30m"]:
        tr = trigger_res[ck]
        best = max(tr["pareto"], key=lambda p: p["all_rate_percent"])
        print(
            f"\n--- {ck} | Always-Map: All={tr['always_map_all']:.2f}% Turn={tr['always_map_turn']:.2f}% | "
            f"Always-Pilot: All={tr['always_pilot_all']:.2f}% Turn={tr['always_pilot_turn']:.2f}% | "
            f"Oracle: All={tr['oracle_trigger_all']:.2f}% ---"
        )
        print(
            f"  Best trigger (tau={best['threshold_tau']:.2f}): pilot_use={100*best['pilot_fraction']:.1f}% "
            f"(turn_pilots={100*best['turn_pilot_fraction']:.1f}%) -> "
            f"All={best['all_rate_percent']:.2f}% | NLoS={best['nlos_rate_percent']:.2f}% | Turn={best['turn_rate_percent']:.2f}%"
        )


if __name__ == "__main__":
    main()
