"""Step 1 Part A (Checklist): SF baselines with pilot overhead on locked Option A cohorts.

Trains Yang et al.'s ReducedPilotNet (eta=50%), IntegrationNet (fusing RP +
Fourier MLP RM), and RBF SVM selector on the frozen 1,000 SF training points
with the exact frozen physical receiver noise floor (zero leakage). Evaluates
them alongside 3D GBM, map-switched Hybrid (GBM LoS / RM NLoS), CKM (1-NN MRT),
and Fourier/Wider/Baseline RMs on:
  1. Static held-out SF (n = 300, exact locations), and
  2. Dynamic Option A SF (road 500 ms, 5 m, 15 m, 30 m; 2 m correlated GNSS,
     3 seeds), explicitly distinguishing stale pilots (t_pilot = t_0) from fresh
     pilots (t_pilot = t_data), all net of the 8/168 = 4.76% pilot overhead.

Zero new Sionna ray tracing. Saves plots and explorer.json directly in the repo.
"""
import json
import sys
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config
from models.integrate import IntegrationNet
from models.reduced_pilot import ReducedPilotNet
from scripts.checks.compare_sionna_scenes import rasterise_by_mesh, scene_xml
from scripts.checks.munich_overlay import to_index
from scripts.experiments import evaluate_mobility_sf_ideal as ideal
from scripts.experiments import evaluate_mobility_sf_noisy as noisy
from utils.data_helpers import mask_pilots, pilot_cell_indices
from utils.metrics import add_fading, cal_SE, cal_opt_SE, normalise_V, train_model
from utils.sf_explorer_data import frame, write_bundle
from utils.tracking import gnss_correlated_noise

STATIC = ROOT / "outputs/static/sf_r200_seed1_n1000"
IDEAL = ROOT / "outputs/mobility/sf_ideal_r200_seed1"
SPEED = ROOT / "outputs/mobility/sf_speed_sweep_seed1"
OUT = ROOT / "outputs/mobility/sf_baselines_seed1"

ETA = 50
OVERHEAD = 8.0 / 168.0  # 4.7619% for eta=50% (8 pilot REs / 168 total REs)
GPS_SEEDS = [1, 2, 3]
LOC_STD_M = 2.0
TAU_S = 5.0
JITTER_M = 0.2
ODO_SPEED_STD = 0.2
REPORT_TIMES = np.array([-0.4, -0.3, -0.2, -0.1, 0.0])


def make_pilot_features(csi_fading, noise_power, eta=ETA, seed=1):
    """Build Frobenius-normalised masked pilot features using frozen physical noise_power."""
    ant_idx, sub_idx, _, _ = pilot_cell_indices(eta)
    csi_pilot = csi_fading[:, sub_idx, 0, ant_idx]
    rng = np.random.default_rng(seed)
    noise_std = np.sqrt(noise_power / 2.0)
    csi_pilot = csi_pilot + noise_std * (
        rng.standard_normal(csi_pilot.shape) + 1j * rng.standard_normal(csi_pilot.shape)
    )
    csi_pilot = mask_pilots(csi_pilot, eta)
    norm = np.linalg.norm(csi_pilot, axis=-1, keepdims=True)
    norm = np.where(norm == 0, 1e-12, norm)
    rp_grid = (csi_pilot / norm)[:, None, :].repeat(config.NC, axis=1)
    return np.concatenate([np.real(rp_grid)[..., None], np.imag(rp_grid)[..., None]], axis=-1).astype(np.float32)


def predict_torch(model, features, batch_size=256):
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(features), batch_size):
            b = torch.as_tensor(features[i : i + batch_size], dtype=torch.float32)
            out.append(model(b).numpy())
    return normalise_V(np.concatenate(out, axis=0))


def make_integration_input(rp_beams, rm_beams):
    return np.concatenate(
        [np.real(rp_beams), np.imag(rp_beams), np.real(rm_beams), np.imag(rm_beams)], axis=-1
    ).astype(np.float32)


def gbm_3d_beams(xy, ground_z, origin, bs_xyz):
    """Exact 3D ULA steering vector for Sionna PlanarArray(1x32, y-axis, orientation=[0,0,0])."""
    idx = to_index(xy, origin)
    ix = np.clip(idx[:, 0], 0, ground_z.shape[1] - 1)
    iy = np.clip(idx[:, 1], 0, ground_z.shape[0] - 1)
    z = ground_z[iy, ix] + 1.5
    xyz = np.column_stack([xy, z])
    dxyz = xyz - bs_xyz[None, :]
    u = dxyz / np.maximum(np.linalg.norm(dxyz, axis=-1, keepdims=True), 1e-12)
    n_ant = np.arange(config.NT)[None, None, :, None]
    phase = -2.0 * np.pi * 0.5 * n_ant * u[:, 1][:, None, None, None]
    v = np.exp(1j * phase).astype(np.complex64)
    return normalise_V(np.broadcast_to(v, (len(xy), config.NC, config.NT, 1)).copy())


def ckm_1nn_beams(query_xy, train_tree, train_mrt):
    """Phase-safe 1-NN Channel Knowledge Map (nearest training point's MRT beam)."""
    _, nn_idx = train_tree.query(query_xy)
    return train_mrt[nn_idx]


def summarise_rates(rates_dict, opt_se, masks):
    out = {}
    for mname, r in rates_dict.items():
        # r can be (N,) or (S, N)
        arr = r[None, :] if r.ndim == 1 else r
        m_res = {}
        for gname, mask in masks.items():
            if not np.any(mask):
                continue
            opt_m = float(opt_se[mask].mean())
            pcts = [float(100.0 * arr[s, mask].mean() / opt_m) for s in range(arr.shape[0])]
            m_res[gname] = dict(
                n=int(mask.sum()),
                rate_percent=float(np.mean(pcts)),
                mean_bps_hz=float(arr[:, mask].mean()),
                p10_bps_hz=float(np.mean([np.percentile(arr[s, mask], 10) for s in range(arr.shape[0])])),
            )
        out[mname] = m_res
    return out


def plot_results(static_res, mob_res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Figure 1: Static SF baselines (net of pilot overhead)
    methods_s = [
        ("RM_baseline", "Yang RM\n(legacy)"),
        ("RM_fourier", "Fourier RM\n(0% pilot)"),
        ("GBM", "3D GBM\n(0% pilot)"),
        ("Hybrid", "Hybrid\n(0% pilot)"),
        ("CKM_1NN", "CKM 1-NN\n(0% pilot)"),
        ("RP_net", "Yang RP\n(net)"),
        ("Integration_net", "Integration\n(net)"),
        ("SVM_net", "SVM sel.\n(net)"),
    ]
    fig, ax = plt.subplots(figsize=(11.5, 4.5), constrained_layout=True)
    x = np.arange(len(methods_s))
    w = 0.26
    ax.bar(x - w, [static_res[k]["overall"]["rate_percent"] for k, _ in methods_s], w, label="Overall (n=300)")
    ax.bar(x, [static_res[k]["LoS"]["rate_percent"] for k, _ in methods_s], w, label="LoS (n=133)")
    ax.bar(x + w, [static_res[k]["NLoS"]["rate_percent"] for k, _ in methods_s], w, label="NLoS (n=167)")
    ax.set(xticks=x, xticklabels=[lbl for _, lbl in methods_s], ylabel="Net SE / Perfect-CSI (%)", ylim=(0, 105),
           title="Static Held-Out SF Baselines (exact location, net of 4.76% pilot overhead)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(OUT / "static_baselines_sf.png", dpi=160)
    plt.close(fig)

    # Figure 2: Dynamic SF baselines at 2 m correlated GNSS (Road 500ms, 15m, 30m — All, NLoS, Turn)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), constrained_layout=True)
    cohorts_plot = [("road_500ms", "Road speeds (500 ms)"), ("speed_15m", "15 m/s × 1 s (15 m)"), ("speed_30m", "30 m/s × 1 s (30 m)")]
    mob_methods = [
        ("RM_fourier_road_snap", "Fourier RM\n(road-snap)"),
        ("RM_fourier_cv_odo", "Fourier RM\n(CV odo)"),
        ("GBM_road_snap", "3D GBM\n(road-snap)"),
        ("Hybrid_road_snap", "Hybrid\n(road-snap)"),
        ("CKM_road_snap", "CKM 1-NN\n(road-snap)"),
        ("RP_stale_net", "RP stale\n(net)"),
        ("Int_stale_net", "Int. stale\n(net)"),
        ("SVM_fresh_net", "SVM fresh\n(net)"),
        ("Int_fresh_net", "Int. fresh\n(net)"),
    ]
    mx = np.arange(len(mob_methods))
    w = 0.27
    for ax, (ckey, title) in zip(axes, cohorts_plot):
        ax.bar(mx - w, [mob_res[ckey][k]["all"]["rate_percent"] for k, _ in mob_methods], w, label="All")
        ax.bar(mx, [mob_res[ckey][k]["NLoS"]["rate_percent"] for k, _ in mob_methods], w, label="NLoS")
        ax.bar(mx + w, [mob_res[ckey][k]["turn"]["rate_percent"] for k, _ in mob_methods], w, label="Turn")
        ax.set(xticks=mx, xticklabels=[lbl for _, lbl in mob_methods], ylabel="Net SE / Perfect-CSI (%)", ylim=(0, 102), title=title)
        ax.tick_params(axis="x", labelsize=7.5, rotation=30)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8.5, loc="lower right")
    fig.suptitle("Dynamic SF Baselines at 2 m Correlated GNSS (net of 4.76% pilot overhead, 3 seeds)")
    fig.savefig(OUT / "mobility_baselines_sf.png", dpi=160)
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
        xy = p["xyz"][:, :2]
        split = p["split"]
        bs_xyz = p["bs_xyz"]
    tr = split == "train"
    va = split == "validation"
    te = split == "test"

    raw = np.load(STATIC / "CSI_raw.npy")
    los = np.load(STATIC / "LoS.npy")
    channels = add_fading((raw / scale).astype(np.complex64), 0.1, seed=1)
    x_norm = ((xy - bounds[0]) / (bounds[1] - bounds[0])).astype(np.float32)

    _, origin, ground_z = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)
    models = noisy.load_models()
    rm_base = models["baseline"][1]
    rm_fourier = models["fourier_clean"][1]

    # Precompute CKM 1-NN training MRT beams and training LoS map (no test leakage!)
    train_tree = cKDTree(xy[tr])
    train_los = los[tr]
    h_tr_c128 = channels[tr, :, 0, :].astype(np.complex128)
    train_mrt = normalise_V(h_tr_c128.conj().astype(np.complex64)[..., None])

    # 1. Train ReducedPilotNet (eta=50%) on frozen 1,000 SF train split
    print("=== Training SF ReducedPilotNet (eta=50%, 100 epochs) ===", flush=True)
    torch.manual_seed(1)
    np.random.seed(1)
    pilot_feats = make_pilot_features(channels, noise, eta=ETA, seed=1)
    rp_model = ReducedPilotNet(config.NC, config.NT)
    rp_model, _ = train_model(
        rp_model, pilot_feats[tr], channels[tr], pilot_feats[va], channels[va],
        noise=noise, epochs=config.EPOCHS_RP, batch_size=config.BATCH_SIZE,
        lr=config.LEARNING_RATE, save_path=OUT / "RP_sf_50.pth", device="cpu",
    )
    rp_beams_all = predict_torch(rp_model, pilot_feats)

    # 2. Train IntegrationNet fusing RP + Fourier RM on frozen 1,000 SF train split
    print("=== Training SF IntegrationNet (RP + Fourier RM, 200 epochs) ===", flush=True)
    torch.manual_seed(1)
    np.random.seed(1)
    rm_fourier_all = noisy.infer_beams(rm_fourier, xy, bounds)
    int_feats = make_integration_input(rp_beams_all, rm_fourier_all)
    int_model = IntegrationNet(config.NC, config.NT)
    int_model, _ = train_model(
        int_model, int_feats[tr], channels[tr], int_feats[va], channels[va],
        noise=noise, epochs=config.EPOCHS_INT, batch_size=config.BATCH_SIZE,
        lr=config.LEARNING_RATE, save_path=OUT / "INT_sf_50.pth", device="cpu",
    )
    int_beams_all = predict_torch(int_model, int_feats)

    # 3. Train RBF SVM selector (RM=0 vs Integration_net=1) on training split only
    se_rm_tr = cal_SE(channels[tr], rm_fourier_all[tr], noise)
    se_int_tr = cal_SE(channels[tr], int_beams_all[tr], noise) * (1.0 - OVERHEAD)
    svm_y_tr = (se_int_tr > se_rm_tr).astype(int)
    svm = SVC(kernel="rbf", C=10.0, gamma="scale")
    svm.fit(x_norm[tr], svm_y_tr)
    joblib.dump(svm, OUT / "SVM_sf_50.joblib")
    print(f"  SVM train pilot-use rate: {100.0 * svm_y_tr.mean():.1f}%", flush=True)

    # 4. Evaluate static held-out SF (n = 300)
    opt_te = cal_opt_SE(channels[te], noise)
    rm_base_te = noisy.infer_beams(rm_base, xy[te], bounds)
    gbm_te = gbm_3d_beams(xy[te], ground_z, origin, bs_xyz)
    ckm_te = ckm_1nn_beams(xy[te], train_tree, train_mrt)
    _, nn_te = train_tree.query(xy[te])
    map_los_te = train_los[nn_te]
    hybrid_te = np.where(map_los_te[:, None, None, None], gbm_te, rm_fourier_all[te])
    svm_choice_te = svm.predict(x_norm[te])

    se_rm_f_te = cal_SE(channels[te], rm_fourier_all[te], noise)
    se_int_net_te = cal_SE(channels[te], int_beams_all[te], noise) * (1.0 - OVERHEAD)
    static_rates = {
        "RM_baseline": cal_SE(channels[te], rm_base_te, noise),
        "RM_fourier": se_rm_f_te,
        "GBM": cal_SE(channels[te], gbm_te, noise),
        "Hybrid": cal_SE(channels[te], hybrid_te, noise),
        "CKM_1NN": cal_SE(channels[te], ckm_te, noise),
        "RP_raw": cal_SE(channels[te], rp_beams_all[te], noise),
        "RP_net": cal_SE(channels[te], rp_beams_all[te], noise) * (1.0 - OVERHEAD),
        "Integration_raw": cal_SE(channels[te], int_beams_all[te], noise),
        "Integration_net": se_int_net_te,
        "SVM_net": np.where(svm_choice_te == 0, se_rm_f_te, se_int_net_te),
    }
    static_masks = {"overall": np.ones(te.sum(), dtype=bool), "LoS": los[te], "NLoS": ~los[te]}
    static_res = summarise_rates(static_rates, opt_te, static_masks)
    static_res["SVM_pilot_fraction"] = float(svm_choice_te.mean())

    # 5. Evaluate dynamic Option A cohorts at 2 m correlated GNSS (3 seeds)
    routes, _ = ideal.replay()
    geoms = noisy.build_route_geoms(routes)
    cohorts = [
        noisy.prepare_road_speed_cohort(routes, geoms, scale),
        noisy.prepare_speed_sweep_cohort(routes, geoms, scale, 5.0, 1.0),
        noisy.prepare_speed_sweep_cohort(routes, geoms, scale, 15.0, 1.0),
        noisy.prepare_speed_sweep_cohort(routes, geoms, scale, 30.0, 1.0),
    ]

    # Load start channels for stale-pilot evaluation (t_pilot = t_0)
    with np.load(IDEAL / "positions.npz") as p, np.load(IDEAL / "channels.npz") as c:
        h_ideal_all = add_fading((c["csi"] / scale).astype(np.complex64), 0.1, seed=1)
        ideal_start_h = h_ideal_all[p["mapping"][:, 0]]
    with np.load(SPEED / "positions.npz") as p, np.load(SPEED / "channels.npz") as c:
        h_speed_all = add_fading((c["csi"] / scale).astype(np.complex64), 0.1, seed=1)
        speed_map = p["mapping"]

    mob_res = {}
    explorer_frames = []

    for cohort in cohorts:
        cname = cohort["name"]
        n = len(cohort["los_end"])
        age = cohort["age_s"]
        opt_c = cal_opt_SE(cohort["target_h"], noise)
        masks = noisy.subgroup_masks(cohort)
        unit_dir = cohort["true_vel"] / np.maximum(cohort["true_speed"][:, None], 1e-12)

        start_h = ideal_start_h if cname == "road_500ms" else h_speed_all[speed_map[cohort["anchors"], 0]]
        rp_stale_beams = predict_torch(rp_model, make_pilot_features(start_h, noise, eta=ETA, seed=11))
        rp_fresh_beams = predict_torch(rp_model, make_pilot_features(cohort["target_h"], noise, eta=ETA, seed=12))

        rm_true_beams = noisy.infer_beams(rm_fourier, cohort["end_xy"], bounds)
        se_true_rm = cal_SE(cohort["target_h"], rm_true_beams, noise)

        method_keys = [
            "RM_fourier_true", "RM_fourier_stale", "RM_fourier_cv_odo", "RM_fourier_road_snap",
            "GBM_road_snap", "Hybrid_road_snap", "CKM_road_snap",
            "RP_stale_net", "RP_fresh_net",
            "Int_stale_net", "Int_fresh_net",
            "SVM_stale_net", "SVM_fresh_net",
        ]
        se_seeds = {k: [] for k in method_keys}
        svm_pilot_fracs = []
        s1_cache = {}

        for seed in GPS_SEEDS:
            rng = np.random.default_rng([seed, 500, int(round(age * 10000))])
            errs = gnss_correlated_noise(REPORT_TIMES, n, LOC_STD_M, tau_s=TAU_S, jitter_std=JITTER_M, rng=rng)
            rep = cohort["true_history"][-1] + errs[-1]
            v_hat = np.maximum(cohort["true_speed"] + rng.normal(0.0, ODO_SPEED_STD, size=n), 0.0)
            cv_xy = rep + (v_hat[:, None] * unit_dir) * age
            snap_xy = np.zeros((n, 2), dtype=float)
            for i in range(n):
                snap_xy[i] = noisy.local_project_and_advance(rep[i], geoms[cohort["route_ids"][i]], cohort["s0"][i], v_hat[i] * age)

            rm_stale_b = noisy.infer_beams(rm_fourier, rep, bounds)
            rm_cv_b = noisy.infer_beams(rm_fourier, cv_xy, bounds)
            rm_snap_b = noisy.infer_beams(rm_fourier, snap_xy, bounds)

            gbm_snap_b = gbm_3d_beams(snap_xy, ground_z, origin, bs_xyz)
            ckm_snap_b = ckm_1nn_beams(snap_xy, train_tree, train_mrt)
            _, nn_snap = train_tree.query(snap_xy)
            hybrid_snap_b = np.where(train_los[nn_snap][:, None, None, None], gbm_snap_b, rm_snap_b)

            # Integration + SVM using road-snapped RM + stale or fresh pilots
            int_stale_b = predict_torch(int_model, make_integration_input(rp_stale_beams, rm_snap_b))
            int_fresh_b = predict_torch(int_model, make_integration_input(rp_fresh_beams, rm_snap_b))
            x_snap_norm = ((snap_xy - bounds[0]) / (bounds[1] - bounds[0])).astype(np.float32)
            svm_ch = svm.predict(x_snap_norm)
            svm_pilot_fracs.append(float(svm_ch.mean()))

            se_rm_snap = cal_SE(cohort["target_h"], rm_snap_b, noise)
            se_int_stale_net = cal_SE(cohort["target_h"], int_stale_b, noise) * (1.0 - OVERHEAD)
            se_int_fresh_net = cal_SE(cohort["target_h"], int_fresh_b, noise) * (1.0 - OVERHEAD)

            cur = {
                "RM_fourier_true": se_true_rm,
                "RM_fourier_stale": cal_SE(cohort["target_h"], rm_stale_b, noise),
                "RM_fourier_cv_odo": cal_SE(cohort["target_h"], rm_cv_b, noise),
                "RM_fourier_road_snap": se_rm_snap,
                "GBM_road_snap": cal_SE(cohort["target_h"], gbm_snap_b, noise),
                "Hybrid_road_snap": cal_SE(cohort["target_h"], hybrid_snap_b, noise),
                "CKM_road_snap": cal_SE(cohort["target_h"], ckm_snap_b, noise),
                "RP_stale_net": cal_SE(cohort["target_h"], rp_stale_beams, noise) * (1.0 - OVERHEAD),
                "RP_fresh_net": cal_SE(cohort["target_h"], rp_fresh_beams, noise) * (1.0 - OVERHEAD),
                "Int_stale_net": se_int_stale_net,
                "Int_fresh_net": se_int_fresh_net,
                "SVM_stale_net": np.where(svm_ch == 0, se_rm_snap, se_int_stale_net),
                "SVM_fresh_net": np.where(svm_ch == 0, se_rm_snap, se_int_fresh_net),
            }
            for k, v in cur.items():
                assert np.isfinite(v).all() and (v <= opt_c + 1e-4).all(), f"Bound violation {k}"
                se_seeds[k].append(v)
            if seed == 1:
                s1_cache = dict(cur=cur, rep=rep, snap_xy=snap_xy)

        mob_res[cname] = summarise_rates({k: np.stack(v, axis=0) for k, v in se_seeds.items()}, opt_c, masks)
        mob_res[cname]["SVM_pilot_fraction"] = float(np.mean(svm_pilot_fracs))

        # Export seed-1 frames to SF explorer
        for i in range(n):
            f = frame(
                int(cohort["anchors"][i]),
                int(cohort["route_ids"][i]),
                float(cohort["true_speed"][i]),
                float(age * 1000.0),
                cohort["start_xy"][i],
                cohort["end_xy"][i],
                {
                    "Stale RM": float(s1_cache["cur"]["RM_fourier_stale"][i]),
                    "Predicted RM": float(s1_cache["cur"]["RM_fourier_road_snap"][i]),
                    "Static RM (true location)": float(se_true_rm[i]),
                    "Hybrid (road-snap)": float(s1_cache["cur"]["Hybrid_road_snap"][i]),
                    "RP stale (net)": float(s1_cache["cur"]["RP_stale_net"][i]),
                    "Int. fresh (net)": float(s1_cache["cur"]["Int_fresh_net"][i]),
                },
                float(opt_c[i]),
                bool(cohort["los_end"][i]),
                turn=bool(cohort["turn"][i]),
                detail=f"{cohort['label']}; 2 m correlated GNSS; pilot overhead 4.76%",
            )
            f["positions"] = {
                "Stale report": s1_cache["rep"][i].tolist(),
                "Predicted": s1_cache["snap_xy"][i].tolist(),
            }
            explorer_frames.append(f)

    payload = dict(
        purpose="Step 1 Part A: SF baselines with pilot overhead on locked Option A cohorts",
        conditions=dict(
            eta_percent=ETA,
            pilot_overhead=OVERHEAD,
            gnss="2 m radial RMS correlated Gauss-Markov (tau=5 s, jitter=0.2 m, speed_std=0.2 m/s, 3 seeds)",
            noise_power=noise,
            fading_ratio=0.1,
            gbm_note="Exact 3D Sionna ULA steering along y-axis (sgn=-1), verified 95.70% LoS on raw channels",
            ckm_note="Phase-safe 1-NN training-point MRT beam",
            hybrid_note="Uses nearest training point LoS label (no test-label leakage) to choose GBM in LoS else Fourier RM",
        ),
        static=static_res,
        mobility=mob_res,
        elapsed_s=round(perf_counter() - t0, 2),
    )
    (OUT / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    plot_results(static_res, mob_res)

    write_bundle(
        OUT,
        "SF baselines + pilots (2m GNSS)",
        explorer_frames,
        "Oracle (perfect current CSI)",
        "Option A SF baselines at 2 m correlated GNSS (seed 1). Compares Fourier RM, Hybrid (GBM LoS/RM NLoS), stale RP (net), and fresh Integration (net of 4.76% pilot overhead).",
        bundle_id="mobility/sf_baselines_seed1",
    )

    print(f"\nCompleted SF baselines in {payload['elapsed_s']:.1f}s.")
    print("\n=== Static Held-Out SF (n=300, net of 4.76% pilot overhead) ===")
    for k in ["RM_baseline", "RM_fourier", "GBM", "Hybrid", "CKM_1NN", "RP_net", "Integration_net", "SVM_net"]:
        r = static_res[k]
        print(f"  {k:16s} | All={r['overall']['rate_percent']:5.2f}% | LoS={r['LoS']['rate_percent']:5.2f}% | NLoS={r['NLoS']['rate_percent']:5.2f}%")

    print("\n=== Dynamic SF at 2 m Correlated GNSS (All / NLoS / Turn, % of optimum) ===")
    for ckey in ["road_500ms", "speed_15m", "speed_30m"]:
        print(f"\n--- {ckey} (SVM pilot use: {100*mob_res[ckey]['SVM_pilot_fraction']:.1f}%) ---")
        for k in ["RM_fourier_stale", "RM_fourier_cv_odo", "RM_fourier_road_snap", "GBM_road_snap", "Hybrid_road_snap", "CKM_road_snap", "RP_stale_net", "Int_stale_net", "RP_fresh_net", "Int_fresh_net", "SVM_fresh_net"]:
            r = mob_res[ckey][k]
            print(f"  {k:22s} | All={r['all']['rate_percent']:5.2f}% | NLoS={r['NLoS']['rate_percent']:5.2f}% | Turn={r['turn']['rate_percent']:5.2f}%")


if __name__ == "__main__":
    main()
