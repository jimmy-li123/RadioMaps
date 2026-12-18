# SVM selects zero-pilot RM or pilot-assisted RM/RP integration.
# TODO add plot label

import sys
import argparse
from pathlib import Path
import numpy as np
import torch
import json
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
    
import config
from utils.metrics import *
from models.radio_map import RadioMapNet
from models.reduced_pilot import ReducedPilotNet
from models.integrate import IntegrationNet

def main():
    parser = get_base_parser(description="Train and evaluate SVM selection between RM and integration")
    parser.add_argument("--tune", action="store_true", help="Run hyperparameter grid search for SVM.")
    parser.add_argument("--plot", action="store_true", help="Plot spatial decision map.")
    args = parser.parse_args()

    dataset = args.dataset
    loc_std = args.loc_std
    fading_ratio = args.fading_ratio
    SNR = args.snr
    eta = args.eta
    device = config.DEVICE

    # Load Arrays
    UEloc, CSI, LoS, BSloc = load_dataset(dataset, return_bsloc=True)
    UEloc, CSI = eliminate_block(UEloc, CSI)
    CSI_fading = add_fading(CSI, fading_ratio)
    
    x_loc = prepare_loc_features(UEloc, loc_std, bounds=load_loc_bounds(dataset))
    x_pilot = prepare_pilot_features(CSI_fading, SNR, eta)
    
    train_idx, _, test_idx = split_indices(len(UEloc), n_train=args.n_train)
    CSI_train, CSI_test = CSI_fading[train_idx], CSI_fading[test_idx]
    LoS_test = LoS[test_idx]
    
    power = (np.linalg.norm(CSI_fading[train_idx]))**2 / np.prod(CSI_fading[train_idx].shape)
    noise = power / (10 ** (SNR / 10))

    # Load pretrained models
    model_rm = load_pretrained_model(RadioMapNet, "RM", dataset, n_train=args.n_train, device=device)
    model_rp = load_pretrained_model(ReducedPilotNet, "RP", dataset, eta=eta, n_train=args.n_train, device=device)
    model_int = load_pretrained_model(IntegrationNet, "INT", dataset, eta=eta, n_train=args.n_train, device=device)

    x_train_int = prepare_integration_features(model_rm, model_rp, x_loc[train_idx], x_pilot[train_idx], device)
    x_test_int = prepare_integration_features(model_rm, model_rp, x_loc[test_idx], x_pilot[test_idx], device)

    model_rm.eval(), model_int.eval()
    with torch.no_grad():
        # Radio Map
        t_loc_train = torch.as_tensor(x_loc[train_idx], dtype=torch.float32).to(device)
        t_loc_test = torch.as_tensor(x_loc[test_idx], dtype=torch.float32).to(device)

        V_rm_train = normalise_V(model_rm(t_loc_train).cpu().numpy())
        V_rm_test = normalise_V(model_rm(t_loc_test).cpu().numpy())
        
        # Integration
        t_int_train = torch.as_tensor(x_train_int, dtype=torch.float32).to(device)
        t_int_test = torch.as_tensor(x_test_int, dtype=torch.float32).to(device)
 
        V_int_train = normalise_V(model_int(t_int_train).cpu().numpy())
        V_int_test = normalise_V(model_int(t_int_test).cpu().numpy())
    
    rm_SE_train = cal_SE(CSI_train, V_rm_train, noise)
    rm_SE_test = cal_SE(CSI_test, V_rm_test, noise)
    int_SE_net_train = cal_SE(CSI_train, V_int_train, noise) * (1-0.0476)
    int_SE_net_test = cal_SE(CSI_test, V_int_test, noise) * (1-0.0476)
    
    opt_SE = cal_opt_SE(CSI_test, noise)

    train_label, _ = generate_svm_labels(rm_SE_train, int_SE_net_train)
    test_label, best_SE_test = generate_svm_labels(rm_SE_test, int_SE_net_test)

    # Check if SVM model is already computed
    config.SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    svm_tag = f"SVM_{dataset}"
    if args.n_train is not None and args.n_train > 0:
        svm_tag += f"_n{int(args.n_train)}"
    if eta in (25, 75):
        svm_tag += f"_eta{eta}_sharedcells"
    svm_path = config.SAVED_MODELS_DIR / f"{svm_tag}.joblib"

    if svm_path.exists() and not args.force_train and not args.tune:
        rel_path = svm_path.relative_to(PROJECT_ROOT) if svm_path.is_relative_to(PROJECT_ROOT) else svm_path
        print(f"Found pre-trained SVM model at: {rel_path} (use --force-train to retrain)...")
        svm = joblib.load(svm_path)
    else:
        if args.tune:
            from sklearn.model_selection import GridSearchCV
            print("Running GridSearchCV for SVM hyperparameters...")
            grid = GridSearchCV(SVC(class_weight='balanced'), config.PARAM_GRID_MIN, cv=5, n_jobs=-1, verbose=1)
            grid.fit(x_loc[train_idx], train_label)
            svm = grid.best_estimator_
            print(f"Best parameters: {grid.best_params_}")
        else:
            print("Training SVM with fast default parameters (C=10, gamma='scale', class_weight='balanced')...")
            svm = SVC(C=10, gamma='scale', kernel='rbf', class_weight='balanced')
            svm.fit(x_loc[train_idx], train_label)

        joblib.dump(svm, svm_path)
        rel_path = svm_path.relative_to(PROJECT_ROOT) if svm_path.is_relative_to(PROJECT_ROOT) else svm_path
        print(f"Training complete: saved SVM model to {rel_path}")

    # Evaluate on test set
    pred_label = svm.predict(x_loc[test_idx])
    svm_SE_test = np.where(pred_label == 0, rm_SE_test, int_SE_net_test)

    # Benchmark ratios (% of optimal)
    svm2opt = np.mean(svm_SE_test) / np.mean(opt_SE) * 100
    best2opt = np.mean(best_SE_test) / np.mean(opt_SE) * 100
    rm2opt = np.mean(rm_SE_test) / np.mean(opt_SE) * 100
    int2opt = np.mean(int_SE_net_test) / np.mean(opt_SE) * 100

    # LoS and NLoS breakdown
    svm_LoS_SE, svm_NLoS_SE = compute(svm_SE_test, LoS_test)
    opt_LoS_SE, opt_NLoS_SE = compute(opt_SE, LoS_test)
    svm2opt_LoS = (svm_LoS_SE / opt_LoS_SE) * 100 if opt_LoS_SE > 0 else 0.0
    svm2opt_NLoS = (svm_NLoS_SE / opt_NLoS_SE) * 100 if opt_NLoS_SE > 0 else 0.0

    # Classifier statistics
    accuracy = np.mean(pred_label == test_label) * 100
    rm_pct = np.mean(pred_label == 0) * 100
    int_pct = np.mean(pred_label == 1) * 100

    print("=" * 50)
    print(f"SVM Hybrid Selector Results ({dataset.upper()} @ SNR={SNR}dB)")
    print("=" * 50)
    print(f"Classification Accuracy:      {accuracy:.2f}%")
    print(f"Decisions:                    {rm_pct:.1f}% Radio Map | {int_pct:.1f}% IntegrationNet")
    print(f"Radio Map (Net):              {rm2opt:.3f} %")
    print(f"IntegrationNet (Net):         {int2opt:.3f} %")
    print(f"SVM Hybrid (Net):             {svm2opt:.3f} %")
    print(f"Oracle (Best RM/INT):         {best2opt:.3f} %")
    print("-" * 50)
    print(f"SVM Net LoS:                  {svm2opt_LoS:.3f} %")
    print(f"SVM Net NLoS:                 {svm2opt_NLoS:.3f} %")
    print(f"Mean SVM SE:                  {np.mean(svm_SE_test):.3f} bps/Hz")
    print(f"Optimal SE:                   {np.mean(opt_SE):.3f} bps/Hz")

    # Optional plot
    if args.plot:
        import matplotlib.pyplot as plt
        plot_dir = config.OUTPUTS_DIR / "static" / "plots"
        plot_dir.mkdir(parents=True, exist_ok=True)
        plot_tag = f"svm_decisions_{dataset}"
        if args.n_train is not None and args.n_train > 0:
            plot_tag += f"_n{int(args.n_train)}"
        plot_path = plot_dir / f"{plot_tag}.png"

        # Calculate normalized BS coordinates if BSloc is available
        bs_norm_x, bs_norm_y = None, None
        if BSloc is not None:
            x_min, x_max = np.min(UEloc[:, 0]), np.max(UEloc[:, 0])
            y_min, y_max = np.min(UEloc[:, 1]), np.max(UEloc[:, 1])
            bs_norm_x = (BSloc[0, 0] - x_min) / (x_max - x_min + 1e-12)
            bs_norm_y = (BSloc[0, 1] - y_min) / (y_max - y_min + 1e-12)

        plt.figure(figsize=(12, 5))

        # Ground truth
        plt.subplot(1, 2, 1)
        plt.scatter(x_loc[test_idx][test_label == 0, 0], x_loc[test_idx][test_label == 0, 1], c='#1f77b4', s=10, alpha=0.6, label='Radio Map (Best)')
        plt.scatter(x_loc[test_idx][test_label == 1, 0], x_loc[test_idx][test_label == 1, 1], c='#ff7f0e', s=10, alpha=0.6, label='IntegrationNet (Best)')
        if bs_norm_x is not None:
            plt.scatter(bs_norm_x, bs_norm_y, marker='o', c='#ffea00', s=150, edgecolors='black', linewidths=2.0, zorder=10, label='Base Station')
        plt.title("Ground Truth Optimal Decision")
        plt.xlabel("Normalized X")
        plt.ylabel("Normalized Y")
        plt.legend(loc="upper right")
        plt.grid(True, alpha=0.3)

        # SVM Prediction
        plt.subplot(1, 2, 2)
        plt.scatter(x_loc[test_idx][pred_label == 0, 0], x_loc[test_idx][pred_label == 0, 1], c='#1f77b4', s=10, alpha=0.6, label='Predicted Radio Map')
        plt.scatter(x_loc[test_idx][pred_label == 1, 0], x_loc[test_idx][pred_label == 1, 1], c='#ff7f0e', s=10, alpha=0.6, label='Predicted IntegrationNet')
        if bs_norm_x is not None:
            plt.scatter(bs_norm_x, bs_norm_y, marker='o', c='#ffea00', s=150, edgecolors='black', linewidths=2.0, zorder=10, label='Base Station')
        plt.title(f"SVM Predicted Decision (Acc: {accuracy:.1f}%)")
        plt.xlabel("Normalized X")
        plt.ylabel("Normalized Y")
        plt.legend(loc="upper right")
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(plot_path, dpi=300)
        plt.close()
        rel_plot = plot_path.relative_to(PROJECT_ROOT) if plot_path.is_relative_to(PROJECT_ROOT) else plot_path
        print(f"Saved decision map plot to: {rel_plot}")

        # Also generate bird's-eye overlay if available
        try:
            from scripts.experiments.plot_birds_eye import plot_sydney_birds_eye, plot_o1_birds_eye
            if dataset == "sydney":
                plot_sydney_birds_eye(n_train=args.n_train)
            elif dataset == "o1":
                plot_o1_birds_eye()
        except Exception as e:
            print(f"Note: Bird's-eye overlay generation skipped: {e}")

if __name__ == "__main__":
    main()

"""
==================================================
SVM Hybrid Selector Results (SYDNEY @ SNR=15.0dB)
==================================================
Classification Accuracy:      87.70%
Decisions:                    58.3% Radio Map | 41.7% IntegrationNet
Radio Map (Net):              83.492 %
IntegrationNet (Net):         89.529 %
SVM Hybrid (Net):             91.114 %
Oracle (Best RM/INT):         91.927 %
--------------------------------------------------
SVM Net LoS:                  92.937 %
SVM Net NLoS:                 63.214 %
Mean SVM SE:                  7.219 bps/Hz
Optimal SE:                   7.923 bps/Hz
"""
