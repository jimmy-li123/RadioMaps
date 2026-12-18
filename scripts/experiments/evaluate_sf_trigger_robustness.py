"""Upgrade 1: Map-Disagreement Trigger robustness sweep (GPS 1/2/5 m x eta 25/50/100%) + LoS/SNR guard.

Trains RP_sf_25.pth (2.38% overhead) and RP_sf_100.pth (9.52% overhead) on the
frozen 1,000 SF training split (reusing RP_sf_50.pth, 4.76% overhead), then
evaluates both the plain Map-Disagreement Trigger and the LoS-guarded Trigger
(suppressing noisy RP triggers when all plausible OSM branches are in map-NLoS)
across loc_std in {1, 2, 5} m correlated GNSS (3 seeds) on road_500ms, speed_15m,
and speed_30m.

Also exports outputs/mobility/sf_trigger_robustness_seed1/explorer.json with
32-antenna beam radiation patterns, OSM branch candidates, and trigger badges
for the upgraded SF explorer.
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
from models.reduced_pilot import ReducedPilotNet
from scripts.checks.compare_sionna_scenes import rasterise_by_mesh, scene_xml
from scripts.checks.sf_road_trajectories import SCENE_DIR, build_graph
from scripts.experiments import evaluate_mobility_sf_ideal as ideal
from scripts.experiments import evaluate_mobility_sf_noisy as noisy
from scripts.experiments import evaluate_sf_baselines as base
from scripts.experiments import evaluate_sf_loren_and_trigger as lt
from utils.metrics import add_fading, cal_SE, cal_opt_SE, normalise_V, train_model
from utils.sf_explorer_data import frame, write_bundle
from utils.tracking import gnss_correlated_noise

STATIC = ROOT / "outputs/static/sf_r200_seed1_n1000"
BASELINES = ROOT / "outputs/mobility/sf_baselines_seed1"
OUT = ROOT / "outputs/mobility/sf_trigger_robustness_seed1"

ETAS = [25, 50, 100]
OVERHEADS = {25: 4.0 / 168.0, 50: 8.0 / 168.0, 100: 16.0 / 168.0}
LOC_STDS = [1.0, 2.0, 5.0]
GPS_SEEDS = [1, 2, 3]
TAU_S = 5.0
JITTER_M = 0.2
ODO_SPEED_STD = 0.2
REPORT_TIMES = np.array([-0.4, -0.3, -0.2, -0.1, 0.0])
THRESHOLDS = [0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.01]


def array_pattern_2d(beam_weights, n_angles=181):
    """Compute normalised 2D horizontal array factor |a(theta)^H v|^2 for Sionna y-axis 1x32 ULA.

    Returns (angles_deg, gain_norm) where angles_deg spans [-180, 180] in scene xy
    coordinates (0 deg = +x, 90 deg = +y) and gain_norm is in [0, 1].
    """
    # Average beam across subcarriers for display (magnitude-weighted / tone 0)
    v = beam_weights[0, :, 0].astype(np.complex128)  # (32,)
    v = v / max(np.linalg.norm(v), 1e-12)
    angles_deg = np.linspace(-180.0, 180.0, n_angles)
    rad = np.deg2rad(angles_deg)
    u_y = np.sin(rad)  # unit vector y-component in horizontal plane
    n_ant = np.arange(config.NT)[None, :]
    # Sionna channel steering a(theta) has +2*pi*0.5*n*u_y (since matched v has -2*pi*0.5*n*u_y)
    a = np.exp(1j * 2.0 * np.pi * 0.5 * u_y[:, None] * n_ant) / np.sqrt(config.NT)
    gain = np.abs(a @ v) ** 2
    gain_norm = gain / max(float(gain.max()), 1e-12)
    return np.round(angles_deg, 1).tolist(), np.round(gain_norm, 3).tolist()


def train_or_load_rp(eta, channels, tr, va, noise):
    ckpt = BASELINES / "RP_sf_50.pth" if eta == 50 else OUT / f"RP_sf_{eta}.pth"
    model = ReducedPilotNet(config.NC, config.NT)
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        model.eval()
        return model
    print(f"=== Training SF ReducedPilotNet (eta={eta}%, {config.EPOCHS_RP} epochs) ===", flush=True)
    torch.manual_seed(1)
    np.random.seed(1)
    feats = base.make_pilot_features(channels, noise, eta=eta, seed=1)
    model, _ = train_model(
        model, feats[tr], channels[tr], feats[va], channels[va],
        noise=noise, epochs=config.EPOCHS_RP, batch_size=config.BATCH_SIZE,
        lr=config.LEARNING_RATE, save_path=ckpt, device="cpu",
    )
    model.eval()
    return model


def plot_results(results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), constrained_layout=True)
    cohorts = [("road_500ms", "Road speeds (500 ms)"), ("speed_15m", "15 m/s × 1 s (15 m)"), ("speed_30m", "30 m/s × 1 s (30 m)")]
    x = np.arange(len(LOC_STDS))
    w = 0.16

    for ax, (ck, title) in zip(axes, cohorts):
        y_map = [results[ck][f"{int(s)}m"]["always_map_all"] for s in LOC_STDS]
        ax.bar(x - 2 * w, y_map, w, color="tab:gray", label="Always-Map (0% pilot)")
        for idx, (eta, col) in enumerate([(25, "tab:green"), (50, "tab:blue"), (100, "tab:purple")]):
            y_plain = [results[ck][f"{int(s)}m"]["etas"][str(eta)]["best_plain"]["all_rate_percent"] for s in LOC_STDS]
            y_guard = [results[ck][f"{int(s)}m"]["etas"][str(eta)]["best_guarded"]["all_rate_percent"] for s in LOC_STDS]
            if eta == 50:
                ax.bar(x - w, y_plain, w, color="tab:orange", label="Plain trigger (eta=50%)")
                ax.bar(x, y_guard, w, color=col, label="LoS-guarded (eta=50%)")
            elif eta == 25:
                ax.bar(x + w, y_guard, w, color=col, label="LoS-guarded (eta=25%)")
            else:
                ax.bar(x + 2 * w, y_guard, w, color=col, label="LoS-guarded (eta=100%)")
        ax.set(xticks=x, xticklabels=[f"{int(s)} m" for s in LOC_STDS], xlabel="Correlated GNSS radial RMS",
               ylabel="Net SE / Perfect-CSI (%)", ylim=(70, 93), title=title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7.3, loc="lower left")
    fig.suptitle("Upgrade 1: Map-Disagreement Trigger across GPS Error (1–5 m) & Pilot Density (eta 25/50/100%)")
    fig.savefig(OUT / "trigger_gps_eta_sweep.png", dpi=160)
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
    va = split == "validation"
    xy_tr = xy_all[tr]
    los_tr = np.load(STATIC / "LoS.npy")[tr]
    channels_static = add_fading((np.load(STATIC / "CSI_raw.npy") / scale).astype(np.complex64), 0.1, seed=1)
    train_tree = cKDTree(xy_tr)

    _, origin, ground_z = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)
    rm_fourier = noisy.load_models()["fourier_clean"][1]
    rp_models = {eta: train_or_load_rp(eta, channels_static, tr, va, noise) for eta in ETAS}

    nodes, edges, _ = build_graph(SCENE_DIR / "sf_osm_roads.geojson", SCENE_DIR / "sf_osm_roads_overlay.json")
    graph_matcher = lt.StreetGraphMatcher(nodes, edges)
    routes, _ = ideal.replay()
    geoms = noisy.build_route_geoms(routes)
    cohorts = [
        noisy.prepare_road_speed_cohort(routes, geoms, scale),
        noisy.prepare_speed_sweep_cohort(routes, geoms, scale, 15.0, 1.0),
        noisy.prepare_speed_sweep_cohort(routes, geoms, scale, 30.0, 1.0),
    ]

    results = {}
    explorer_frames = []

    for cohort in cohorts:
        cname = cohort["name"]
        n = len(cohort["los_end"])
        age = cohort["age_s"]
        opt_c = cal_opt_SE(cohort["target_h"], noise)
        masks = noisy.subgroup_masks(cohort)
        unit_dir = cohort["true_vel"] / np.maximum(cohort["true_speed"][:, None], 1e-12)
        opt_all = float(opt_c.mean())
        opt_nlos = float(opt_c[masks["NLoS"]].mean())
        opt_turn = float(opt_c[masks["turn"]].mean())

        rp_fresh_beams = {}
        rp_fresh_net = {}
        for eta in ETAS:
            b = base.predict_torch(rp_models[eta], base.make_pilot_features(cohort["target_h"], noise, eta=eta, seed=12))
            rp_fresh_beams[eta] = b
            rp_fresh_net[eta] = cal_SE(cohort["target_h"], b, noise) * (1.0 - OVERHEADS[eta])

        rm_true_b = noisy.infer_beams(rm_fourier, cohort["end_xy"], bounds)
        se_true_rm = cal_SE(cohort["target_h"], rm_true_b, noise)

        results[cname] = {}
        for loc_std in LOC_STDS:
            map_se_s, score_s, any_los_s = [], [], []
            s1_vis = None

            for seed in GPS_SEEDS:
                rng = np.random.default_rng([seed, 800, int(round(loc_std * 100)), int(round(age * 1000))])
                errs = gnss_correlated_noise(REPORT_TIMES, n, loc_std, tau_s=TAU_S, jitter_std=JITTER_M, rng=rng)
                rep = cohort["true_history"][-1] + errs[-1]
                v_hat = np.maximum(cohort["true_speed"] + rng.normal(0.0, ODO_SPEED_STD, size=n), 0.0)
                cv_xy = rep + (v_hat[:, None] * unit_dir) * age

                rm_cv_b = noisy.infer_beams(rm_fourier, cv_xy, bounds)
                gbm_cv_b = base.gbm_3d_beams(cv_xy, ground_z, origin, bs_xyz)
                _, nn_cv = train_tree.query(cv_xy)
                map_los_cv = los_tr[nn_cv]
                hyb_cv_b = np.where(map_los_cv[:, None, None, None], gbm_cv_b, rm_cv_b)
                se_map = cal_SE(cohort["target_h"], hyb_cv_b, noise)

                min_ov = np.ones(n, dtype=float)
                any_branch_los = np.zeros(n, dtype=bool)
                cands_list = []
                for i in range(n):
                    cands = graph_matcher.plausible_endpoints(rep[i], unit_dir[i], float(v_hat[i] * age), along_delta=2.0)
                    cand_b = noisy.infer_beams(rm_fourier, cands, bounds)
                    min_ov[i] = float(np.min(lt.beam_overlap(rm_cv_b[i], cand_b)))
                    _, nn_c = train_tree.query(cands)
                    any_branch_los[i] = bool(np.any(los_tr[nn_c]) or map_los_cv[i])
                    if seed == 1 and np.isclose(loc_std, 2.0):
                        cands_list.append(cands)

                map_se_s.append(se_map)
                score_s.append(min_ov)
                any_los_s.append(any_branch_los)

                if seed == 1 and np.isclose(loc_std, 2.0):
                    s1_vis = dict(
                        rep=rep, cv_xy=cv_xy, hyb_b=hyb_cv_b, map_los=map_los_cv,
                        se_map=se_map, min_ov=min_ov, any_los=any_branch_los, cands=cands_list,
                    )

            map_se = np.stack(map_se_s)
            scores = np.stack(score_s)
            any_los = np.stack(any_los_s)

            std_entry = dict(
                always_map_all=float(100.0 * map_se.mean() / opt_all),
                always_map_nlos=float(100.0 * map_se[:, masks["NLoS"]].mean() / opt_nlos),
                always_map_turn=float(100.0 * map_se[:, masks["turn"]].mean() / opt_turn),
                etas={},
            )

            for eta in ETAS:
                p_se = np.broadcast_to(rp_fresh_net[eta][None, :], map_se.shape)
                plain_curve, guard_curve = [], []
                for tau in THRESHOLDS:
                    for is_guard, target_list in [(False, plain_curve), (True, guard_curve)]:
                        trig = (scores < tau) & any_los if is_guard else (scores < tau)
                        ch = np.where(trig, p_se, map_se)
                        target_list.append(dict(
                            tau=float(tau),
                            pilot_fraction=float(trig.mean()),
                            all_rate_percent=float(100.0 * ch.mean() / opt_all),
                            nlos_rate_percent=float(100.0 * ch[:, masks["NLoS"]].mean() / opt_nlos),
                            turn_rate_percent=float(100.0 * ch[:, masks["turn"]].mean() / opt_turn),
                        ))
                std_entry["etas"][str(eta)] = dict(
                    always_pilot_all=float(100.0 * p_se.mean() / opt_all),
                    best_plain=max(plain_curve, key=lambda d: d["all_rate_percent"]),
                    best_guarded=max(guard_curve, key=lambda d: d["all_rate_percent"]),
                    plain_curve=plain_curve,
                    guarded_curve=guard_curve,
                )

            results[cname][f"{int(loc_std)}m"] = std_entry

            # Export rich explorer frames at 2 m GNSS (eta=50%, LoS-guarded tau=0.30)
            if np.isclose(loc_std, 2.0) and s1_vis is not None:
                tau_vis = 0.30
                rp50_se = rp_fresh_net[50]
                rp50_b = rp_fresh_beams[50]
                for i in range(n):
                    fired = bool((s1_vis["min_ov"][i] < tau_vis) and s1_vis["any_los"][i])
                    if fired:
                        active_method = "PILOT TRIGGERED (RP 50%)"
                        active_beam = rp50_b[i]
                        trig_se = float(rp50_se[i])
                    elif s1_vis["map_los"][i]:
                        active_method = "3D GBM (LoS, 0% pilot)"
                        active_beam = s1_vis["hyb_b"][i]
                        trig_se = float(s1_vis["se_map"][i])
                    else:
                        active_method = "Fourier RM (NLoS, 0% pilot)"
                        active_beam = s1_vis["hyb_b"][i]
                        trig_se = float(s1_vis["se_map"][i])

                    ang_deg, gain_norm = array_pattern_2d(active_beam)
                    f = frame(
                        int(cohort["anchors"][i]),
                        int(cohort["route_ids"][i]),
                        float(cohort["true_speed"][i]),
                        float(age * 1000.0),
                        cohort["start_xy"][i],
                        cohort["end_xy"][i],
                        {
                            "Always-Map (Hybrid CV)": float(s1_vis["se_map"][i]),
                            "Map-Disagreement Trigger": trig_se,
                            "Always-Pilot (RP 50% net)": float(rp50_se[i]),
                            "Static RM (true location)": float(se_true_rm[i]),
                        },
                        float(opt_c[i]),
                        bool(cohort["los_end"][i]),
                        turn=bool(cohort["turn"][i]),
                        active_method=active_method,
                        min_beam_overlap=round(float(s1_vis["min_ov"][i]), 3),
                        pilot_triggered=fired,
                        branch_candidates=np.round(s1_vis["cands"][i], 2).tolist(),
                        beam_pattern_deg=ang_deg,
                        beam_pattern_gain=gain_norm,
                        detail=f"{active_method} | overlap={s1_vis['min_ov'][i]:.2f} (tau={tau_vis:.2f})",
                    )
                    f["positions"] = {
                        "Stale report": s1_vis["rep"][i].tolist(),
                        "Predicted": s1_vis["cv_xy"][i].tolist(),
                    }
                    explorer_frames.append(f)

    payload = dict(
        purpose="Upgrade 1: Map-Disagreement Trigger robustness across GPS 1/2/5 m and eta 25/50/100%, with LoS/SNR guard",
        overheads=OVERHEADS,
        results=results,
        elapsed_s=round(perf_counter() - t0, 2),
    )
    (OUT / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    plot_results(results)

    write_bundle(
        OUT,
        "Map-Disagreement Trigger (2m GNSS)",
        explorer_frames,
        "Oracle (perfect current CSI)",
        "LoS-guarded Map-Disagreement Pilot Trigger (2 m correlated GNSS, unknown turns, eta=50% RP fallback, tau=0.30). Displays OSM branch candidates, live 32-antenna beam lobe, and active method.",
        bundle_id="mobility/sf_trigger_robustness_seed1",
    )

    print(f"\nCompleted Upgrade 1 in {payload['elapsed_s']:.1f}s.")
    for ck in ["road_500ms", "speed_15m", "speed_30m"]:
        print(f"\n=== {ck} ===")
        for s in LOC_STDS:
            e = results[ck][f"{int(s)}m"]
            p50 = e["etas"]["50"]["best_plain"]
            g50 = e["etas"]["50"]["best_guarded"]
            g25 = e["etas"]["25"]["best_guarded"]
            g100 = e["etas"]["100"]["best_guarded"]
            print(
                f"  GPS {int(s)}m | Map={e['always_map_all']:5.2f}% (NLoS {e['always_map_nlos']:5.2f}%) | "
                f"Plain50={p50['all_rate_percent']:5.2f}% ({100*p50['pilot_fraction']:4.1f}%p, NLoS {p50['nlos_rate_percent']:5.2f}%) | "
                f"Guard50={g50['all_rate_percent']:5.2f}% ({100*g50['pilot_fraction']:4.1f}%p, NLoS {g50['nlos_rate_percent']:5.2f}%) | "
                f"Guard25={g25['all_rate_percent']:5.2f}% | Guard100={g100['all_rate_percent']:5.2f}%"
            )


if __name__ == "__main__":
    main()
