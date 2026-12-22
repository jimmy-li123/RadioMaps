"""
scripts/experiments/sweep_sample_sizes.py

Benchmarks the effect of training sample size (N_train) on:
- Radio Map (RM) spectral efficiency (% of optimal, LoS vs NLoS)
- Ground truth decision split (RM vs Pilot-assisted)
- SVM selector decisions and accuracy
"""

import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from utils.metrics import (
    load_dataset,
    eliminate_block,
    add_fading,
    add_noise,
    cal_SE,
    cal_opt_SE,
    compute,
    normalise_V,
    train_model
)
from utils.data_helpers import (
    split_indices,
    prepare_loc_features,
    load_loc_bounds,
    prepare_pilot_features,
    prepare_integration_features,
    generate_svm_labels,
    load_pretrained_model,
    get_model_paths
)
from models.radio_map import RadioMapNet
from models.reduced_pilot import ReducedPilotNet
from models.integrate import IntegrationNet

def run_sample_sweep():
    dataset = "sydney"
    snr = config.DEFAULT_SNR
    loc_std = config.DEFAULT_LOC_STD
    fading_ratio = config.DEFAULT_FADING_RATIO
    eta = config.DEFAULT_ETA
    device = config.DEVICE
    epochs = 200
    Nc = config.NC
    Nt = config.NT

    print("=" * 70)
    print(f"RUNNING SAMPLE SIZE SWEEP ON {dataset.upper()} (SNR={snr}dB, loc_std={loc_std}m)")
    print("=" * 70)

    # 1. Load data
    UEloc, CSI, LoS = load_dataset(dataset)
    UEloc, CSI = eliminate_block(UEloc, CSI)
    CSI_fading = add_fading(CSI, fading_ratio)
    CSI_noise = add_noise(CSI_fading, snr).astype(np.complex64)
    x_loc = prepare_loc_features(UEloc, loc_std, bounds=load_loc_bounds(dataset))
    x_pilot = prepare_pilot_features(CSI_fading, snr, eta)

    # Fixed test split
    train_idx_full, val_idx, test_idx = split_indices(len(UEloc))
    CSI_train_full = CSI_fading[train_idx_full]
    CSI_test = CSI_fading[test_idx]
    LoS_test = LoS[test_idx]

    power = (np.linalg.norm(CSI_train_full))**2 / np.prod(CSI_train_full.shape)
    noise = power / (10 ** (snr / 10))
    opt_SE = cal_opt_SE(CSI_test, noise)
    mean_opt_SE = np.mean(opt_SE)

    # Pretrained Reduced Pilot model (standalone benchmark)
    model_rp = load_pretrained_model(ReducedPilotNet, "RP", dataset, eta=eta, device=device)
    model_rp.eval()
    with torch.no_grad():
        t_pilot_test = torch.as_tensor(x_pilot[test_idx], dtype=torch.float32).to(device)
        v_rp_test = normalise_V(model_rp(t_pilot_test).cpu().numpy())
    rp_SE_raw = cal_SE(CSI_test, v_rp_test, noise)
    rp_SE_net = rp_SE_raw * (1.0 - config.PILOT_OVERHEAD_RATIO)
    rp2opt_net = np.mean(rp_SE_net) / mean_opt_SE * 100

    print(f"Theoretical Upper Bound: {mean_opt_SE:.3f} bps/Hz (100.0%)")
    print(f"Reduced Pilots (eta=50%): {np.mean(rp_SE_net):.3f} bps/Hz ({rp2opt_net:.2f}% net)\n")

    sample_sizes = [100, 250, 500, 1000, 2500, 5000, None]
    results = []

    for n_samples in sample_sizes:
        label_str = f"N={n_samples}" if n_samples is not None else "Full (19.5k)"
        print(f"\n--- Evaluating Radio Map & SVM with {label_str} ---")

        train_idx, val_idx, test_idx = split_indices(len(UEloc), n_train=n_samples)
        n_actual = len(train_idx)

        # Train Radio Map
        model_rm = RadioMapNet(Nc, Nt).to(device)
        save_path, history_path = get_model_paths("RM", dataset, n_train=n_samples)

        class ArgsMock:
            def __init__(self):
                self.epochs = epochs
                self.batch_size = config.BATCH_SIZE
                self.lr = config.LEARNING_RATE
        args_mock = ArgsMock()

        # Retrain to get clean performance for this sample size
        model_rm, _ = train_model(
            model=model_rm,
            x_train=x_loc[train_idx],
            y_train=CSI_noise[train_idx],
            x_val=x_loc[val_idx],
            y_val=CSI_noise[val_idx],
            noise=noise,
            args=args_mock,
            save_path=save_path,
            device=device
        )

        model_rm.eval()
        with torch.no_grad():
            t_loc_train = torch.as_tensor(x_loc[train_idx], dtype=torch.float32).to(device)
            t_loc_test = torch.as_tensor(x_loc[test_idx], dtype=torch.float32).to(device)
            v_rm_train = normalise_V(model_rm(t_loc_train).cpu().numpy())
            v_rm_test = normalise_V(model_rm(t_loc_test).cpu().numpy())

        rm_SE_train = cal_SE(CSI_fading[train_idx], v_rm_train, noise)
        rm_SE_test = cal_SE(CSI_test, v_rm_test, noise)
        rm2opt_test = np.mean(rm_SE_test) / mean_opt_SE * 100

        # LoS and NLoS breakdown
        rm_LoS_SE, rm_NLoS_SE = compute(rm_SE_test, LoS_test)
        opt_LoS_SE, opt_NLoS_SE = compute(opt_SE, LoS_test)
        rm_los_pct = (rm_LoS_SE / opt_LoS_SE) * 100 if opt_LoS_SE > 0 else 0
        rm_nlos_pct = (rm_NLoS_SE / opt_NLoS_SE) * 100 if opt_NLoS_SE > 0 else 0

        # Ground truth labels against Reduced Pilots (0 = RM is better, 1 = RP is better)
        # Note: RP has 4.76% pilot overhead penalty, RM has 0%
        with torch.no_grad():
            t_pilot_train = torch.as_tensor(x_pilot[train_idx], dtype=torch.float32).to(device)
            v_rp_train = normalise_V(model_rp(t_pilot_train).cpu().numpy())
        train_rp_SE = cal_SE(CSI_fading[train_idx], v_rp_train, noise) * (1.0 - config.PILOT_OVERHEAD_RATIO)
        train_labels = (train_rp_SE > rm_SE_train).astype(np.int64)
        test_labels = (rp_SE_net > rm_SE_test).astype(np.int64)

        gt_rp_pct = np.mean(test_labels == 1) * 100
        gt_rm_pct = np.mean(test_labels == 0) * 100

        # Train fast SVM classifier
        svm = SVC(C=10, gamma='scale', kernel='rbf')
        svm.fit(x_loc[train_idx], train_labels)

        pred_labels = svm.predict(x_loc[test_idx])
        pred_accuracy = np.mean(pred_labels == test_labels) * 100
        pred_rm_pct = np.mean(pred_labels == 0) * 100
        pred_rp_pct = np.mean(pred_labels == 1) * 100

        # Hybrid SE achieved
        hybrid_SE = np.where(pred_labels == 0, rm_SE_test, rp_SE_net)
        hybrid2opt = np.mean(hybrid_SE) / mean_opt_SE * 100
        best_SE = np.maximum(rm_SE_test, rp_SE_net)
        best2opt = np.mean(best_SE) / mean_opt_SE * 100

        row = {
            "n_samples": n_actual,
            "label": label_str,
            "rm_net_pct": rm2opt_test,
            "rm_los_pct": rm_los_pct,
            "rm_nlos_pct": rm_nlos_pct,
            "gt_rm_pct": gt_rm_pct,
            "gt_rp_pct": gt_rp_pct,
            "svm_acc": pred_accuracy,
            "pred_rm_pct": pred_rm_pct,
            "pred_rp_pct": pred_rp_pct,
            "hybrid2opt": hybrid2opt,
            "best2opt": best2opt
        }
        results.append(row)

    print("\n" + "=" * 90)
    print("SWEEP SUMMARY RESULTS TABLE")
    print("=" * 90)
    header = f"{'N_train':<12} | {'RM Net %':<10} | {'RM LoS %':<10} | {'RM NLoS %':<10} | {'GT (RM/RP)':<14} | {'SVM Decisions':<16} | {'Hybrid %':<10} | {'Best %':<10}"
    print(header)
    print("-" * len(header))
    for r in results:
        gt_str = f"{r['gt_rm_pct']:.1f}% / {r['gt_rp_pct']:.1f}%"
        dec_str = f"{r['pred_rm_pct']:.1f}% RM / {r['pred_rp_pct']:.1f}% RP"
        print(f"{r['label']:<12} | {r['rm_net_pct']:<10.2f} | {r['rm_los_pct']:<10.2f} | {r['rm_nlos_pct']:<10.2f} | {gt_str:<14} | {dec_str:<16} | {r['hybrid2opt']:<10.2f} | {r['best2opt']:<10.2f}")
    print("=" * 90)

if __name__ == "__main__":
    run_sample_sweep()
