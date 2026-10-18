# Channel Knowledge Map method
# Uses a database of location measurements

import sys
from pathlib import Path
import numpy as np
import math
from scipy.spatial.distance import cdist

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from utils.metrics import *
from utils.data_helpers import subcarrier_frequency_offsets

def main():
    args = parse_args(description="Evaluate Channel Knowledge Map (CKM) baseline")

    loc_std = args.loc_std
    fading_ratio = args.fading_ratio
    SNR = args.snr
    Nc  = config.NC
    Nt  = config.NT
    d   = config.ANTENNA_SPACING

    # Load data arrays
    UEloc, CSI, LoS, AoD = load_dataset(args.dataset, return_aod=True)

    CSI_fading = add_fading(CSI, fading_ratio)

    # Dividing training and test set with consistent split and optional subsampling
    train_idx, _, test_idx = split_indices(len(UEloc), n_train=args.n_train)
    x_train, x_test = UEloc[train_idx], UEloc[test_idx]
    y_train, y_test = CSI_fading[train_idx], CSI_fading[test_idx]
    AoD_train, AoD_test = AoD[train_idx], AoD[test_idx]
    LoS_train, LoS_test = LoS[train_idx], LoS[test_idx]
    N_train, N_test = len(train_idx), len(test_idx)

    # Adding position error to test data
    x_test = add_error(UEloc, loc_std)[test_idx]

    # Calculate distance by IDW (inverse distance weighting)
    dist = cdist(x_test, x_train, metric='euclidean')   # (N, n_dist)

    # k-Nearest Neighbours (k=3) + IDW
    k = 3
    k_idx = np.argpartition(dist, kth=k, axis=1)[:, :k] # Sorts rows in O(N) time by grabbing smallest k distances at once
    k_dist = np.take_along_axis(dist, k_idx, axis=1)   # extracts elements from an array - k_dist[i, j] = arr[i, indices(i, j)]

    weights = 1 / (k_dist + 1e-12)
    weights = weights / np.sum(weights, axis=1, keepdims=True)

    # Circular angle interpolation - averages angles across nearest neighbours without boundary wrapping
    k_AoD = AoD_train[k_idx]
    sin_interp = np.sum(weights * np.sin(np.deg2rad(k_AoD)), axis=1)
    cos_interp = np.sum(weights * np.cos(np.deg2rad(k_AoD)), axis=1)
    AoD_interp = np.arctan2(sin_interp, cos_interp)

    theta = AoD_interp[:, None, None, None]
    frequency_offsets = subcarrier_frequency_offsets(args.dataset)
    lamda = (c / (f + frequency_offsets))[None, :, None, None]
    antenna_index = np.arange(Nt)[None, None, :, None]
    phase = (-2 * np.pi * antenna_index * d * np.sin(theta) / lamda)

    V_CKM = normalise_V(np.exp(1j * phase).astype(np.complex64))

    power = (np.linalg.norm(y_train))**2 / np.prod(y_train.shape)
    noise = power / (10 ** (SNR / 10))

    ## Calculate spectral efficiency and optimum
    CKM_SE = cal_SE(y_test, V_CKM, noise)
    opt_SE = cal_opt_SE(y_test, noise)

    # Calculate ratio
    CKM2opt = np.mean(CKM_SE) / np.mean(opt_SE) * 100                                           
                                                                                                            
    # Compute LoS and NLoS metrics                                                                       
    CKM_LoS_SE, CKM_NLoS_SE = compute(CKM_SE, LoS_test)                                                  
    opt_LoS_SE, opt_NLoS_SE = compute(opt_SE, LoS_test)                                                  
                                                                                                            
    CKM2opt_LoS = (CKM_LoS_SE / opt_LoS_SE) * 100 if opt_LoS_SE > 0 else 0.0                             
    CKM2opt_NLoS = (CKM_NLoS_SE / opt_NLoS_SE) * 100 if opt_NLoS_SE > 0 else 0.0  

    # Print result
    print(f"=== CKM Baseline ({args.dataset}) ===")
    print('CKM2opt: ', np.round(CKM2opt, 3), '%')
    print('CKM LoS: ', np.round(CKM2opt_LoS, 3), '%')
    print('CKM NLoS:', np.round(CKM2opt_NLoS, 3), '%')

if __name__ == '__main__':
    main()

"""
=== CKM Baseline (sydney) ===
CKM2opt:  88.942 %
CKM LoS:  90.066 %
CKM NLoS: 71.742 %
"""