"""Two-Timescale Self-Healing Online Radio Map (MGAP Failsafe Recycling).

Zero new Sionna ray tracing (100% CPU, ~2 min total). Evaluates two strictly
causal scenarios on San Francisco 3.5 GHz (1x32 ULA, realistic sigma = 2 m GPS,
independent fast fading, and physical receiver noise):

  Experiment 1 — Unseen Street Bootstrapping (Vallejo & Powell St, n = 272):
    - Leak-free split: initial Fourier RM and RP 100% trained strictly on the
      1,028 non-held-out SF streets (excluding Vallejo & Powell St).
    - Vallejo & Powell St split 80% Traffic (n=218) / 20% Held-Out Exam (n=54).
    - Recycles Failsafe 3's triggered RP 100% snapshots into a sparse 2 m x 2 m
      3x3 Gaussian EWMA covariance grid (OnlineEWMAField), comparing:
        * Flavour A: Raw single-snapshot noisy pilot covariance (H_hat^H H_hat)
        * Flavour B: RP 100%-denoised beam covariance (p_est * v_RP v_RP^H)
      across graduation thresholds W_min in {1, 3, 5, 10}.
    - Periodic nightly Fourier RM consolidation via unified CovSELoss (1 real
      EWMA cell replaces Sionna replay once W >= W_min; 15% of car pilot visits
      held out as a real-world validation deploy gate).
    - Verifies: causal online net SE, pilot rate collapse (~80% -> <2%),
      consolidated Fourier RM standalone on the 20% Held-Out Exam spots, and
      ~0% catastrophic forgetting on already-mapped SF streets.

  Experiment 2 — Permanent Scaffolding + EWMA Recovery + Sim-to-Real Replacement
                 (BOTH LoS and NLoS mapped street spots):
    - Phase 1 (Passes  1-10): Normal operation (initialises R_cell & S_cell).
    - Phase 2 (Passes 11-30): Permanent scaffolding physically projects out the
      dominant incoming angle (3D GBM LoS ray for LoS; strongest ULA spatial
      DFT peak for NLoS), preserving real surviving off-angle Sionna bounces.
    - Phase 3 (Passes 31-70): Scaffolding removed (original channel restored).
    - Proves all 3 mechanisms via direct ablations:
        1. Full Two-Timescale System (EWMA + S_cell + Staleness Probe + RM)
        2. No EWMA (equal-weight averaging forever)
        3. No Staleness Probe (p_max = 0 -> stuck after scaffolding clears)
        4. No S_cell Update (fixed SNR baseline -> permanent false Failsafe 2)

Usage:
  arch -arm64 .venv/bin/python scripts/experiments/evaluate_sf_self_healing.py
"""
from __future__ import annotations

import copy
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config
from models.reduced_pilot import ReducedPilotNet
from scripts.checks.sf_los_map import los_with_terrain, rasterise_by_mesh
from scripts.checks.sf_osm_roads import scene_xml
from scripts.experiments import (
    check_sf_rigour_and_physics as rigour,
    evaluate_sf_baselines as base,
    evaluate_sf_mmwave_28ghz as mm28,
    evaluate_sf_ood_and_adaptive_gnss as ood_mod,
    evaluate_sf_trigger_robustness as trig,
)
from scripts.experiments.ablate_sf_radio_map import FourierRadioMapNet
from utils.metrics import add_fading, cal_SE, cal_opt_SE, normalise_V

STATIC = ROOT / "outputs/static/sf_r200_seed1_n1000"
OUT = ROOT / "outputs/static/sf_self_healing"
WEB_OUT = ROOT / "web/data/self_healing.json"
OVERHEAD_100 = 16.0 / 168.0  # 9.5238% for 32-antenna RP 100%
GPS_SIGMA_M = 2.0
CELL_SIZE_M = 2.0
SPATIAL_SIGMA_M = 2.0
R_OOD_M = 8.0


# ---------------------------------------------------------------------------
# Unified Covariance SE Loss & Online 3x3 Gaussian EWMA Field
# ---------------------------------------------------------------------------
class CovSELoss(nn.Module):
    """Unsupervised SE loss against denoised (32x32) transmit covariances R_cell.

    For unit beam v_c (Nt, 1) and Hermitian PSD R_cell = E[H^H H],
    Re(v_c^H R_cell v_c) = E[|H v_c|^2] >= 0.
    Works identically for real EWMA cells and clean Sionna replay cells.
    """

    def __init__(self, noise: float):
        super().__init__()
        self.noise = float(noise)

    def forward(self, R_batch: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        # R_batch: (B, Nt, Nt) complex64; V: (B, Nc, Nt, 1) complex64
        v_mag = torch.linalg.vector_norm(V, dim=-2, keepdim=True).clamp_min(1e-12)
        v_norm = V / v_mag
        v_s = v_norm.squeeze(-1)  # (B, Nc, Nt)
        # rv[b, c, i] = sum_j R[b, i, j] * v[b, c, j]
        rv = torch.einsum("bij,bcj->bci", R_batch, v_s)
        gain = torch.real(torch.sum(torch.conj(v_s) * rv, dim=-1)).clamp_min(0.0)  # (B, Nc)
        rate = torch.log2(1.0 + gain / self.noise)
        return -torch.mean(rate)


@dataclass
class CellState:
    R: np.ndarray      # (Nt, Nt) complex128 EWMA numerator
    S: float           # expected post-BF SNR (dB) EWMA numerator
    W: float           # effective sample weight EWMA denominator
    t_last: float      # pass/time index of last pilot update
    dirty: bool = True # unconsolidated since last Fourier RM retrain


class OnlineEWMAField:
    """Sparse 2 m x 2 m spatial hash with exact EWMA forgetting and 3x3 Gaussian query."""

    def __init__(
        self,
        cell_size: float = CELL_SIZE_M,
        spatial_sigma: float = SPATIAL_SIGMA_M,
        tau_mem: float | None = 5.0,
        nt: int = config.NT,
    ):
        self.cell_size = float(cell_size)
        self.spatial_sigma = float(spatial_sigma)
        self.tau_mem = tau_mem  # None => equal-weight averaging (no forgetting ablation)
        self.nt = int(nt)
        self.cells: dict[tuple[int, int], CellState] = {}

    def key(self, xy: np.ndarray) -> tuple[int, int]:
        return (int(np.floor(xy[0] / self.cell_size)), int(np.floor(xy[1] / self.cell_size)))

    def center(self, k: tuple[int, int]) -> np.ndarray:
        return np.array([(k[0] + 0.5) * self.cell_size, (k[1] + 0.5) * self.cell_size], dtype=np.float64)

    def update(
        self,
        xy: np.ndarray,
        R_obs: np.ndarray,
        snr_db: float,
        t_now: float,
        weight: float = 1.0,
        mark_dirty: bool = True,
    ):
        k = self.key(xy)
        R_obs = np.asarray(R_obs, dtype=np.complex128)
        st = self.cells.get(k)
        if st is None:
            self.cells[k] = CellState(
                R=weight * R_obs,
                S=weight * float(snr_db),
                W=float(weight),
                t_last=float(t_now),
                dirty=bool(mark_dirty),
            )
        else:
            dt = max(0.0, float(t_now) - st.t_last)
            decay = 1.0 if self.tau_mem is None else float(np.exp(-dt / self.tau_mem))
            st.R = decay * st.R + weight * R_obs
            st.S = decay * st.S + weight * float(snr_db)
            st.W = decay * st.W + float(weight)
            st.t_last = float(t_now)
            if mark_dirty:
                st.dirty = True

    def reset_neighborhood(
        self,
        xy: np.ndarray,
        R_obs: np.ndarray,
        snr_db: float,
        t_now: float,
        revert_to_base: bool = False,
    ):
        """Flush stale dirty scaffolding entries in the 3x3 stencil after a large positive SNR jump."""
        ix, iy = self.key(xy)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                k = (ix + dx, iy + dy)
                st = self.cells.get(k)
                if st is not None and st.dirty:
                    del self.cells[k]
        self.update(xy, R_obs, snr_db, t_now=t_now, weight=1.0)
        if revert_to_base:
            self.cells[self.key(xy)].dirty = False

    def query(self, xy: np.ndarray, t_now: float):
        """3x3 Gaussian blend around xy.

        Returns (R_avg, expected_snr_db, W_eff, any_dirty, min_age).
        """
        ix, iy = self.key(xy)
        inv_2sig2 = 1.0 / (2.0 * self.spatial_sigma ** 2)
        R_sum = np.zeros((self.nt, self.nt), dtype=np.complex128)
        S_sum = 0.0
        W_sum = 0.0
        any_dirty = False
        min_age = float("inf")
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                k = (ix + dx, iy + dy)
                st = self.cells.get(k)
                if st is None or st.W <= 0.0:
                    continue
                c = self.center(k)
                d2 = float((xy[0] - c[0]) ** 2 + (xy[1] - c[1]) ** 2)
                g = float(np.exp(-d2 * inv_2sig2))
                age = max(0.0, float(t_now) - st.t_last)
                decay = 1.0 if self.tau_mem is None else float(np.exp(-age / self.tau_mem))
                gw = g * decay
                R_sum += gw * st.R
                S_sum += gw * st.S
                W_sum += gw * st.W
                if st.dirty:
                    any_dirty = True
                if age < min_age:
                    min_age = age
        if W_sum <= 1e-12:
            return None, None, 0.0, False, float("inf")
        return R_sum / W_sum, S_sum / W_sum, W_sum, any_dirty, min_age

    def mark_consolidated(self, w_min: float, t_now: float = 0.0):
        for k, st in self.cells.items():
            _, _, w_eff, _, _ = self.query(self.center(k), t_now=t_now)
            if w_eff >= w_min:
                st.dirty = False

    def export_training_cells(self, w_min: float, t_now: float = 0.0):
        """Return (xy_centers, R_avgs, keys) for all cells whose 3x3 W_eff >= w_min.

        Uses the 3x3 Gaussian-blended covariance at each graduated cell centre so
        export matches the exact graduation rule and pools across 2 m GPS jitter.
        """
        xys, Rs, ks = [], [], []
        for k in list(self.cells.keys()):
            c = self.center(k)
            R_avg, _, w_eff, _, _ = self.query(c, t_now=t_now)
            if R_avg is not None and w_eff >= w_min:
                xys.append(c)
                Rs.append(R_avg.astype(np.complex64))
                ks.append(k)
        if not xys:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0, self.nt, self.nt), dtype=np.complex64), []
        return np.asarray(xys, dtype=np.float32), np.asarray(Rs, dtype=np.complex64), ks


def top_eig_beam(R_mat: np.ndarray, nc: int = config.NC) -> np.ndarray:
    """Dominant eigenvector of Hermitian (Nt, Nt) covariance -> (1, Nc, Nt, 1) unit beam."""
    R_h = 0.5 * (R_mat + R_mat.conj().T)
    _, evecs = np.linalg.eigh(R_h)
    v = evecs[:, -1].astype(np.complex64)
    v = v / (np.linalg.norm(v) + 1e-12)
    return np.broadcast_to(v[None, None, :, None], (1, nc, len(v), 1)).copy()


def eig_concentration_pct(R_mat: np.ndarray | None) -> float:
    """Percentage of covariance energy in the top eigenvalue (100 * lambda_1 / sum(lambda))."""
    if R_mat is None:
        return 0.0
    R_h = 0.5 * (R_mat + R_mat.conj().T)
    evals = np.maximum(np.linalg.eigvalsh(R_h), 0.0)
    tot = float(np.sum(evals))
    return float(100.0 * float(evals[-1]) / tot) if tot > 1e-30 else 0.0


def beam_peak_deg(v_1: np.ndarray, target_xy: np.ndarray, bs_xy: np.ndarray) -> float:
    """Dominant array-pattern azimuth angle in degrees toward target hemisphere."""
    ang_d, g_n = trig.array_pattern_2d(v_1[0])
    cone = ood_mod._cone_from_pattern(np.asarray(ang_d), np.asarray(g_n), target_xy, bs_xy)
    return float(cone[0]) if cone is not None else 0.0


def beam_snr_db(h_1: np.ndarray, v_1: np.ndarray, noise: float) -> float:
    # h_1: (1, Nc, 1, Nt), v_1: (1, Nc, Nt, 1)
    hv = np.matmul(h_1.astype(np.complex128), v_1.astype(np.complex128))
    p = float(np.mean(np.abs(hv) ** 2))
    return 10.0 * np.log10(max(p, 1e-30) / noise)


def h_to_cov(h_arr: np.ndarray) -> np.ndarray:
    """Convert clean channels (N, Nc, 1, Nt) -> mean Hermitian covariance (N, Nt, Nt)."""
    h_s = h_arr[:, :, 0, :]  # (N, Nc, Nt)
    # R[n, i, j] = mean_c conj(h[n, c, i]) * h[n, c, j]
    return np.einsum("nci,ncj->nij", np.conj(h_s), h_s) / float(h_s.shape[1])


def sample_noisy_pilot(h_1: np.ndarray, noise: float, rp100_model, rng: np.random.Generator):
    """Generate realistic single-snapshot RP 100% pilot observation + denoised beam.

    Returns:
      v_rp: (1, Nc, Nt, 1) unit beam from leak-free RP 100% network
      R_raw: (Nt, Nt) raw noisy pilot covariance H_hat^H H_hat (Flavour A)
      R_rp:  (Nt, Nt) RP-denoised power-scaled covariance p_est * v_RP v_RP^H (Flavour B)
      snr_rp_db: measured causal post-beamforming SNR (dB)
    """
    # Exact RP 100% noisy feature draw matching evaluate_sf_baselines.py
    pseed = int(rng.integers(0, 2**31 - 1))
    feat = base.make_pilot_features(h_1, noise, eta=100, seed=pseed)
    v_rp = base.predict_torch(rp100_model, feat)  # (1, Nc, Nt, 1)

    # Single-subcarrier (c=6) noisy 32-antenna pilot vector (zero multi-subcarrier inflation!)
    ns = np.sqrt(noise / 2.0)
    h_true_mid = h_1[0, 6, 0, :].astype(np.complex128)
    h_hat = h_true_mid + ns * (rng.standard_normal(config.NT) + 1j * rng.standard_normal(config.NT))
    R_raw = np.outer(np.conj(h_hat), h_hat)  # (Nt, Nt)

    # Denoised beam vector (at c=6) & causal measured signal power
    v_mid = v_rp[0, 6, :, 0].astype(np.complex128)
    p_meas_total = float(np.abs(np.dot(h_hat, v_mid)) ** 2)
    p_est = max(p_meas_total - noise, 0.25 * noise)
    R_rp = p_est * np.outer(v_mid, np.conj(v_mid))
    snr_rp_db = 10.0 * np.log10(max(p_est, 1e-30) / noise)
    return v_rp, R_raw, R_rp, snr_rp_db


def consolidate_fourier_rm(
    base_rm: FourierRadioMapNet,
    sionna_xy: np.ndarray,
    sionna_R: np.ndarray,
    train_field: OnlineEWMAField,
    val_field: OnlineEWMAField | None,
    bounds: np.ndarray,
    noise: float,
    w_min: float,
    fallback_val_xy: np.ndarray,
    fallback_val_R: np.ndarray,
    epochs: int = 180,
    lr: float = 5e-4,
    seed: int = 1,
    t_now: float | None = None,
):
    """Nightly 3 AM consolidation: real EWMA cells replace Sionna cells once W >= w_min.

    Validates candidate weights against real held-out car validation cells (val_field)
    plus mapped street validation before deploying (strict real-world MLOps gate).
    """
    if t_now is None:
        t_now = max((st.t_last for st in train_field.cells.values()), default=0.0)
    real_xy, real_R, real_keys = train_field.export_training_cells(w_min, t_now=t_now)
    real_key_set = set(real_keys)

    # Replace any Sionna point sitting inside a graduated real 2 m cell (1 cell = 1 vote)
    keep_sim = []
    for i in range(len(sionna_xy)):
        if train_field.key(sionna_xy[i]) not in real_key_set:
            keep_sim.append(i)
    keep_sim = np.asarray(keep_sim, dtype=int)

    sim_xy_kept = sionna_xy[keep_sim] if len(keep_sim) else np.zeros((0, 2), dtype=np.float32)
    sim_R_kept = sionna_R[keep_sim] if len(keep_sim) else np.zeros((0, config.NT, config.NT), dtype=np.complex64)

    all_xy = np.vstack([sim_xy_kept, real_xy]).astype(np.float32)
    all_R = np.concatenate([sim_R_kept, real_R], axis=0).astype(np.complex64)
    real_fraction = float(len(real_xy) / max(len(all_xy), 1))

    # Validation sets: separate mapped-road protection + real held-out car validation cells
    b_lo = torch.as_tensor(bounds[0], dtype=torch.float32)
    b_span = torch.as_tensor(bounds[1] - bounds[0], dtype=torch.float32)
    x_tr_raw = torch.as_tensor(all_xy, dtype=torch.float32)
    R_tr_t = torch.as_tensor(all_R, dtype=torch.complex64)

    x_map_va = (torch.as_tensor(fallback_val_xy, dtype=torch.float32) - b_lo) / b_span
    R_map_va = torch.as_tensor(fallback_val_R, dtype=torch.complex64)

    n_real_val = 0
    x_real_va, R_real_va = None, None
    if val_field is not None:
        v_t = max((st.t_last for st in val_field.cells.values()), default=t_now)
        v_xy, v_R, _ = val_field.export_training_cells(w_min=0.5, t_now=max(t_now, v_t))
        if len(v_xy) > 0:
            x_real_va = (torch.as_tensor(v_xy, dtype=torch.float32) - b_lo) / b_span
            R_real_va = torch.as_tensor(v_R, dtype=torch.complex64)
            n_real_val = len(v_xy)

    loss_fn = CovSELoss(noise)

    def eval_gate(m):
        m.eval()
        with torch.no_grad():
            l_map = float(loss_fn(R_map_va, m(x_map_va)).item())
            l_real = float(loss_fn(R_real_va, m(x_real_va)).item()) if x_real_va is not None else l_map
        # Combined objective: 50% existing mapped roads + 50% newly healed real-car validation
        return 0.5 * l_map + 0.5 * l_real, -l_map, -l_real

    old_obj, old_map_se, old_real_se = eval_gate(base_rm)

    cand = copy.deepcopy(base_rm)
    torch.manual_seed(seed)
    opt = torch.optim.Adam(cand.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    n = len(all_xy)
    sigma_j = GPS_SIGMA_M / np.sqrt(2.0)

    best_obj = old_obj
    best_map_se = old_map_se
    best_real_se = old_real_se
    best_state = copy.deepcopy(base_rm.state_dict())
    accepted = False

    for _ in range(epochs):
        cand.train()
        perm = torch.randperm(n)
        for i in range(0, n, 128):
            idx = perm[i : i + 128]
            xy_j = x_tr_raw[idx] + torch.randn((len(idx), 2), dtype=torch.float32) * (sigma_j * 0.5)
            xb = (xy_j - b_lo) / b_span
            opt.zero_grad()
            loss = loss_fn(R_tr_t[idx], cand(xb))
            loss.backward()
            opt.step()
        sched.step()
        obj, m_se, r_se = eval_gate(cand)
        # Deploy gate: must improve combined real+mapped validation without hurting old roads >0.10 bps/Hz
        if obj < best_obj and (old_map_se - m_se) <= 0.10:
            best_obj = obj
            best_map_se = m_se
            best_real_se = r_se
            best_state = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}
            accepted = True

    cand.load_state_dict(best_state)
    cand.eval()
    if accepted:
        train_field.mark_consolidated(w_min, t_now=t_now)
    return cand, dict(
        accepted=accepted,
        n_real_cells=len(real_xy),
        n_sim_cells=len(sim_xy_kept),
        n_real_val_cells=n_real_val,
        real_fraction=round(real_fraction, 4),
        old_val_se=round(old_real_se, 4),
        new_val_se=round(best_real_se, 4),
        old_mapped_se=round(old_map_se, 4),
        new_mapped_se=round(best_map_se, 4),
    )


def infer_rm(model: FourierRadioMapNet, xy: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    xn = ((xy - bounds[0]) / (bounds[1] - bounds[0])).astype(np.float32)
    model.eval()
    with torch.no_grad():
        v = model(torch.as_tensor(xn, dtype=torch.float32)).numpy()
    return normalise_V(v)


def block_dominant_angle(h_arr: np.ndarray, los_mask: np.ndarray, gbm_beams: np.ndarray) -> np.ndarray:
    """Physically project out ONLY the single strongest incoming ULA direction.

    - For LoS points: projects out the exact 3D GBM direct-LoS steering vector a_LoS.
    - For NLoS points: projects out the single strongest spatial DFT angular peak
      a(u_peak) across a 361-angle ULA dictionary, preserving secondary reflections
      at all other angles!
    """
    nt = config.NT
    u_grid = np.linspace(-1.0, 1.0, 361)
    n_idx = np.arange(nt, dtype=np.float64)[:, None]
    # A[:, m] = steering vector for direction cosine u_m (unit norm, transmit convention)
    A = np.exp(-1j * np.pi * n_idx * u_grid[None, :]) / np.sqrt(nt)  # (Nt, 361)

    h_blk = h_arr.copy()
    for i in range(len(h_arr)):
        h_i = h_arr[i, :, 0, :].astype(np.complex128)  # (Nc, Nt)
        if los_mask[i]:
            # gbm_beams[i, 0, :, 0] is v_LoS = conj(a_LoS); direct channel direction is conj(v_LoS)
            a_dom = np.conj(gbm_beams[i, 0, :, 0].astype(np.complex128))
            a_dom = a_dom / (np.linalg.norm(a_dom) + 1e-12)
        else:
            # Find dominant ULA spatial peak across the 12 subcarriers
            # Power along beam A[:, m]: mean_c |h_i[c] @ A[:, m]|^2
            resp = np.mean(np.abs(h_i @ A) ** 2, axis=0)
            m_pk = int(np.argmax(resp))
            # Optimal channel row direction is conj(A[:, m_pk])
            a_dom = np.conj(A[:, m_pk])
            a_dom = a_dom / (np.linalg.norm(a_dom) + 1e-12)
        # Orthogonal projection: h_blocked = h - (h . conj(a_dom)) a_dom
        # Wait: inner product <h, a_dom> = sum_n h_n * conj(a_dom_n)
        coeff = h_i @ np.conj(a_dom)  # (Nc,)
        h_proj = h_i - coeff[:, None] * a_dom[None, :]
        h_blk[i, :, 0, :] = h_proj.astype(np.complex64)
    return h_blk


# ---------------------------------------------------------------------------
# Load Leak-Free Dataset & Cached Initial Models
# ---------------------------------------------------------------------------
def load_or_train_base():
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(STATIC / "positions.npz") as p:
        xy = p["xyz"][:, :2]
        bs_xyz = p["bs_xyz"]
    raw_csi = np.load(STATIC / "CSI_raw.npy")
    los = np.load(STATIC / "LoS.npy").astype(bool)
    heights, origin, ground = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)

    # Exact leak-free held-out street split (Vallejo & Powell St, n=272)
    street_names = rigour.assign_street_names(xy)
    unique_names, counts = np.unique(street_names, return_counts=True)
    heldout_streets = []
    te_mask = np.zeros(len(xy), dtype=bool)
    for idx in np.argsort(-counts):
        name, cnt = str(unique_names[idx]), int(counts[idx])
        if name.startswith("unnamed_") or cnt > 160 or cnt < 45:
            continue
        m_st = street_names == name
        if los[m_st].sum() >= 5 and (~los[m_st]).sum() >= 5:
            heldout_streets.append(name)
            te_mask |= m_st
            if te_mask.sum() >= 250:
                break

    rem = np.flatnonzero(~te_mask)
    rem_perm = np.random.default_rng(42).permutation(rem)
    n_va = min(200, len(rem_perm) // 6)
    va_mask = np.zeros(len(xy), dtype=bool)
    va_mask[rem_perm[:n_va]] = True
    tr_mask = np.zeros(len(xy), dtype=bool)
    tr_mask[rem_perm[n_va:]] = True

    scale = float(np.max(np.abs(raw_csi[tr_mask])))
    h_clean_all = (raw_csi / scale).astype(np.complex64)
    h_all = add_fading(h_clean_all, 0.1, seed=1)
    noise = float(np.mean(np.abs(h_all[tr_mask]) ** 2) / (10.0 ** (15.0 / 10.0)))
    bounds = np.vstack([xy[tr_mask].min(axis=0), xy[tr_mask].max(axis=0)])
    x_norm = ((xy - bounds[0]) / (bounds[1] - bounds[0])).astype(np.float32)

    rm_ckpt = OUT / "base_fourier_rm.pth"
    rp_ckpt = OUT / "base_rp100.pth"

    m_four = FourierRadioMapNet(config.NC, config.NT)
    rp100 = ReducedPilotNet(config.NC, config.NT)
    if rm_ckpt.exists() and rp_ckpt.exists():
        m_four.load_state_dict(torch.load(rm_ckpt, map_location="cpu", weights_only=True))
        rp100.load_state_dict(torch.load(rp_ckpt, map_location="cpu", weights_only=True))
        m_four.eval()
        rp100.eval()
        print("Loaded cached leak-free initial Fourier RM & RP 100%.", flush=True)
    else:
        t0 = perf_counter()
        m_four, _, dt_rm = mm28._train_torch_rm(
            m_four,
            torch.as_tensor(x_norm[tr_mask], dtype=torch.float32),
            torch.as_tensor(h_all[tr_mask], dtype=torch.complex64),
            torch.as_tensor(x_norm[va_mask], dtype=torch.float32),
            torch.as_tensor(h_all[va_mask], dtype=torch.complex64),
            noise,
            gps_jitter_m=GPS_SIGMA_M,
            xy_tr_raw=torch.as_tensor(xy[tr_mask], dtype=torch.float32),
            bounds=bounds,
            bs_xyz=bs_xyz,
        )
        rp100 = ood_mod._train_rp(h_all[tr_mask], h_all[va_mask], noise, eta=100)
        torch.save(m_four.state_dict(), rm_ckpt)
        torch.save(rp100.state_dict(), rp_ckpt)
        print(f"Trained & cached leak-free base Fourier RM ({dt_rm:.1f}s) + RP 100% ({perf_counter()-t0:.1f}s total).", flush=True)

    geom_los_all = los_with_terrain(bs_xyz, xy, ground + heights, ground, origin).astype(bool)
    gbm_all = base.gbm_3d_beams(xy, ground, origin, bs_xyz)

    return dict(
        xy=xy, bs_xyz=bs_xyz, ground=ground, heights=heights, origin=origin,
        h_clean_all=h_clean_all, h_all=h_all, los=los, geom_los_all=geom_los_all, gbm_all=gbm_all,
        tr_mask=tr_mask, va_mask=va_mask, te_mask=te_mask, heldout_streets=heldout_streets,
        noise=noise, bounds=bounds, base_rm=m_four, rp100=rp100,
    )


# ---------------------------------------------------------------------------
# Experiment 1 — Unseen Street Bootstrapping (Vallejo & Powell St)
# ---------------------------------------------------------------------------
def run_experiment_1(ctx: dict):
    print("\n=== Experiment 1: Unseen Street Bootstrapping (Vallejo & Powell St) ===", flush=True)
    xy = ctx["xy"]
    te_idx = np.flatnonzero(ctx["te_mask"])
    tr_idx = np.flatnonzero(ctx["tr_mask"])
    va_idx = np.flatnonzero(ctx["va_mask"])
    los = ctx["los"]
    geom_los_all = ctx["geom_los_all"]
    noise = ctx["noise"]
    bounds = ctx["bounds"]
    base_rm = ctx["base_rm"]
    rp100 = ctx["rp100"]

    # Stratified 80% Traffic / 20% Held-Out Exam split on Vallejo & Powell St
    rng_sp = np.random.default_rng(7)
    te_los_idx = te_idx[los[te_idx]]
    te_nlos_idx = te_idx[~los[te_idx]]
    rng_sp.shuffle(te_los_idx)
    rng_sp.shuffle(te_nlos_idx)
    n_exam_los = max(2, int(round(0.20 * len(te_los_idx))))
    n_exam_nlos = max(5, int(round(0.20 * len(te_nlos_idx))))
    exam_idx = np.concatenate([te_los_idx[:n_exam_los], te_nlos_idx[:n_exam_nlos]])
    traf_idx = np.concatenate([te_los_idx[n_exam_los:], te_nlos_idx[n_exam_nlos:]])

    print(
        f"  Streets={ctx['heldout_streets']} | Traffic={len(traf_idx)} (NLoS={int((~los[traf_idx]).sum())}) "
        f"| Held-Out Exam={len(exam_idx)} (NLoS={int((~los[exam_idx]).sum())}) | Mapped Val={len(va_idx)}",
        flush=True,
    )

    # Precompute distances to original surveyed training roads & static baselines
    tr_tree = cKDTree(xy[tr_idx])
    d_train_traf = tr_tree.query(xy[traf_idx])[0]

    def eval_hybrid_standalone(rm_model, idx_arr, gps_seed: int | None = None):
        pts = xy[idx_arr].copy()
        if gps_seed is not None:
            r = np.random.default_rng(gps_seed)
            pts = pts + r.normal(0.0, GPS_SIGMA_M / np.sqrt(2.0), pts.shape)
        h_eval = ctx["h_all"][idx_arr]
        opt = cal_opt_SE(h_eval, noise)
        b_rm = infer_rm(rm_model, pts, bounds)
        b_gbm = base.gbm_3d_beams(pts, ctx["ground"], ctx["origin"], ctx["bs_xyz"])
        gl = los_with_terrain(ctx["bs_xyz"], pts, ctx["ground"] + ctx["heights"], ctx["ground"], ctx["origin"]).astype(bool)
        b_hyb = np.where(gl[:, None, None, None], b_gbm, b_rm)
        se_rm = cal_SE(h_eval, b_rm, noise)
        se_hyb = cal_SE(h_eval, b_hyb, noise)
        m_nlos = ~los[idx_arr]
        return dict(
            rm_all=round(float(100.0 * se_rm.mean() / opt.mean()), 2),
            rm_nlos=round(float(100.0 * se_rm[m_nlos].mean() / opt[m_nlos].mean()), 2),
            hyb_all=round(float(100.0 * se_hyb.mean() / opt.mean()), 2),
            hyb_nlos=round(float(100.0 * se_hyb[m_nlos].mean() / opt[m_nlos].mean()), 2),
        )

    # Static baselines on Traffic & Exam sets (under realistic 2 m GPS noise)
    base_exam_clean = eval_hybrid_standalone(base_rm, exam_idx, gps_seed=None)
    base_exam_2m = eval_hybrid_standalone(base_rm, exam_idx, gps_seed=501)
    base_mapped_2m = eval_hybrid_standalone(base_rm, va_idx, gps_seed=502)

    h_traf_ref = ctx["h_all"][traf_idx]
    opt_traf_ref = cal_opt_SE(h_traf_ref, noise)
    b_rp_traf = base.predict_torch(rp100, base.make_pilot_features(h_traf_ref, noise, eta=100, seed=12))
    se_rp100_traf = cal_SE(h_traf_ref, b_rp_traf, noise) * (1.0 - OVERHEAD_100)
    b_gbm_traf = ctx["gbm_all"][traf_idx]
    gl_traf = geom_los_all[traf_idx]
    b_rm_traf = infer_rm(base_rm, xy[traf_idx], bounds)
    b_hyb_traf = np.where(gl_traf[:, None, None, None], b_gbm_traf, b_rm_traf)
    se_hyb_traf = cal_SE(h_traf_ref, b_hyb_traf, noise)
    ood_fired = (~gl_traf) & (d_train_traf > R_OOD_M)
    se_fs3_static = np.where(ood_fired, se_rp100_traf, se_hyb_traf)

    baselines = dict(
        fourier_unhealed_exam_clean=base_exam_clean,
        fourier_unhealed_exam_2m=base_exam_2m,
        mapped_sf_initial_2m=base_mapped_2m,
        always_rp100_traffic_all=round(float(100.0 * se_rp100_traf.mean() / opt_traf_ref.mean()), 2),
        always_rp100_traffic_nlos=round(float(100.0 * se_rp100_traf[~los[traf_idx]].mean() / opt_traf_ref[~los[traf_idx]].mean()), 2),
        fs3_static_no_healing_all=round(float(100.0 * se_fs3_static.mean() / opt_traf_ref.mean()), 2),
        fs3_static_no_healing_nlos=round(float(100.0 * se_fs3_static[~los[traf_idx]].mean() / opt_traf_ref[~los[traf_idx]].mean()), 2),
        fs3_static_pilot_pct=round(float(100.0 * ood_fired.mean()), 2),
    )
    print(f"  Static Baselines (Traffic): Always-RP100={baselines['always_rp100_traffic_all']:.2f}% (NLoS {baselines['always_rp100_traffic_nlos']:.2f}%) | "
          f"FS3 Static={baselines['fs3_static_no_healing_all']:.2f}% ({baselines['fs3_static_pilot_pct']:.1f}%p)", flush=True)
    print(f"  Unhealed Exam (2m GPS): RM={base_exam_2m['rm_all']:.2f}% (NLoS {base_exam_2m['rm_nlos']:.2f}%), "
          f"Hybrid={base_exam_2m['hyb_all']:.2f}% | Mapped SF={base_mapped_2m['hyb_all']:.2f}%", flush=True)

    # Pre-generate 20 causal passes of fresh fading + fresh 2 m GPS on Traffic spots
    # (shared across all flavours/W_min for exact apples-to-apples comparison!)
    n_passes = 20
    pass_data = []
    for p in range(n_passes):
        rng_p = np.random.default_rng(10_000 + p * 97)
        perm = rng_p.permutation(len(traf_idx))
        idx_p = traf_idx[perm]
        h_p = add_fading(ctx["h_clean_all"][idx_p], 0.1, seed=20_000 + p)
        opt_p = cal_opt_SE(h_p, noise)
        gps_p = xy[idx_p] + rng_p.normal(0.0, GPS_SIGMA_M / np.sqrt(2.0), (len(idx_p), 2))
        gl_p = los_with_terrain(ctx["bs_xyz"], gps_p, ctx["ground"] + ctx["heights"], ctx["ground"], ctx["origin"]).astype(bool)
        gbm_p = base.gbm_3d_beams(gps_p, ctx["ground"], ctx["origin"], ctx["bs_xyz"])
        d_tr_p = tr_tree.query(gps_p)[0]
        pass_data.append(dict(idx=idx_p, h=h_p, opt=opt_p, gps=gps_p, gl=gl_p, gbm=gbm_p, d_tr=d_tr_p, nlos=~los[idx_p]))

    # --- Part 1A: Fast Sweep comparing Flavour A (raw) vs Flavour B (RP-denoised) & W_min ---
    sweep_results = {}
    for flavour in ("raw_pilot_cov", "rp_denoised_cov"):
        sweep_results[flavour] = {}
        for w_min in (1, 3, 5, 10):
            field = OnlineEWMAField(tau_mem=8.0)  # slow forgetting during cold-start sweep
            graduated_cells: set[tuple[int, int]] = set()
            rng_sim = np.random.default_rng(333)
            pass_curves = []
            for p in range(n_passes):
                pd = pass_data[p]
                se_arr = np.zeros(len(pd["idx"]))
                pil_arr = np.zeros(len(pd["idx"]), dtype=bool)
                for i in range(len(pd["idx"])):
                    gps_i = pd["gps"][i]
                    h_i = pd["h"][i : i + 1]
                    c_key = field.key(gps_i)
                    if pd["gl"][i]:
                        # Geometric LoS: 0%-pilot 3D GBM even on brand-new street
                        se_arr[i] = float(cal_SE(h_i, pd["gbm"][i : i + 1], noise)[0])
                        continue
                    R_q, _, W_eff, _, age = field.query(gps_i, t_now=float(p))
                    if W_eff >= w_min:
                        graduated_cells.add(c_key)
                    is_grad = (c_key in graduated_cells) or (W_eff >= w_min)
                    need_ood = (pd["d_tr"][i] > R_OOD_M) and (not is_grad)
                    # Small staleness probe once graduated
                    p_probe = 0.0 if need_ood else 0.03 * (1.0 - np.exp(-min(age, 100.0) / 25.0))
                    fire_pilot = need_ood or (rng_sim.random() < p_probe)
                    if fire_pilot:
                        v_rp, R_raw, R_rp, snr_rp = sample_noisy_pilot(h_i, noise, rp100, rng_sim)
                        se_arr[i] = float(cal_SE(h_i, v_rp, noise)[0]) * (1.0 - OVERHEAD_100)
                        pil_arr[i] = True
                        # STRICTLY AFTER SCORING Car i -> update field
                        R_obs = R_raw if flavour == "raw_pilot_cov" else R_rp
                        field.update(gps_i, R_obs, snr_rp, t_now=float(p))
                        _, _, w_after, _, _ = field.query(gps_i, t_now=float(p))
                        if w_after >= w_min:
                            graduated_cells.add(c_key)
                    else:
                        if R_q is not None and is_grad:
                            v_buf = top_eig_beam(R_q)
                            se_arr[i] = float(cal_SE(h_i, v_buf, noise)[0])
                        else:
                            v_rm = infer_rm(base_rm, gps_i[None, :], bounds)
                            se_arr[i] = float(cal_SE(h_i, v_rm, noise)[0])
                m_nl = pd["nlos"]
                pass_curves.append(dict(
                    pass_idx=p + 1,
                    all_pct=round(float(100.0 * se_arr.mean() / pd["opt"].mean()), 2),
                    nlos_pct=round(float(100.0 * se_arr[m_nl].mean() / pd["opt"][m_nl].mean()), 2),
                    pilot_pct=round(float(100.0 * pil_arr.mean()), 2),
                ))
            sweep_results[flavour][f"W{w_min}"] = pass_curves
            p1, p5, p10, p20 = pass_curves[0], pass_curves[4], pass_curves[9], pass_curves[19]
            print(
                f"  [{flavour:15s} | W_min={w_min:2d}] "
                f"P1={p1['all_pct']:5.2f}% ({p1['pilot_pct']:4.1f}%p) -> "
                f"P5={p5['all_pct']:5.2f}% ({p5['pilot_pct']:4.1f}%p) -> "
                f"P10={p10['all_pct']:5.2f}% ({p10['pilot_pct']:4.1f}%p) -> "
                f"P20={p20['all_pct']:5.2f}% ({p20['pilot_pct']:4.1f}%p) | NLoS P20={p20['nlos_pct']:5.2f}%",
                flush=True,
            )

    # --- Part 1B: Full Two-Timescale System (Fast EWMA Buffer + Periodic Nightly Fourier RM) ---
    # Pick best flavour & W_min=3 (and run BOTH raw & RP-denoised full consolidation at Passes 2, 5, 10, 20!)
    sionna_xy = xy[tr_idx].astype(np.float32)
    sionna_R = h_to_cov(ctx["h_all"][tr_idx]).astype(np.complex64)
    va_xy = xy[va_idx].astype(np.float32)
    va_R = h_to_cov(ctx["h_all"][va_idx]).astype(np.complex64)

    consolidate_at = {2, 5, 10, 20}
    day_of_pass = lambda p1: 0 if p1 == 0 else (1 if p1 <= 2 else (2 if p1 <= 5 else (3 if p1 <= 10 else 4)))
    two_timescale = {}
    web_exp1_passes = []

    for flavour, w_min in (("raw_pilot_cov", 3), ("rp_denoised_cov", 3)):
        print(f"\n  Running Full Two-Timescale Consolidation ({flavour}, W_min={w_min})...", flush=True)
        train_field = OnlineEWMAField(tau_mem=8.0)
        val_field = OnlineEWMAField(tau_mem=8.0)
        graduated_keys: set[tuple[int, int]] = set()
        mapped_keys: set[tuple[int, int]] = set()
        cur_rm = copy.deepcopy(base_rm)
        rng_sim = np.random.default_rng(777)
        capture_web = (flavour == "raw_pilot_cov")

        online_curve = []
        rm_checkpoints = [dict(
            after_pass=0,
            exam_clean=base_exam_clean,
            exam_2m=base_exam_2m,
            mapped_2m=base_mapped_2m,
            gate=dict(accepted=True, n_real_cells=0, n_sim_cells=len(sionna_xy), real_fraction=0.0),
        )]

        # Pass 0 (Day 0 — before any traffic on Vallejo & Powell St) for Web Explorer
        if capture_web:
            p0_cells = {}
            for i_t in range(len(traf_idx)):
                g_idx = traf_idx[i_t]
                c_key = train_field.key(xy[g_idx])
                if c_key in p0_cells:
                    continue
                is_gl = bool(gl_traf[i_t])
                se_p0 = 100.0 * float(se_hyb_traf[i_t]) / max(float(opt_traf_ref[i_t]), 1e-6)
                v0_b = b_hyb_traf[i_t : i_t + 1]
                bdeg = beam_peak_deg(v0_b, xy[g_idx], ctx["bs_xyz"][:2])
                p0_cells[c_key] = [
                    c_key[0], c_key[1], 3 if is_gl else 0,
                    0.0, 0.0, 0.0, 99.0, 0, round(min(100.0, se_p0), 1), 0.0, round(bdeg, 1), int(los[g_idx]),
                ]
            web_exp1_passes.append(dict(
                p=0, day=0, retrain=False, retrain_info=None,
                all_pct=base_exam_2m["hyb_all"], nlos_pct=base_exam_2m["rm_nlos"], pilot_pct=0.0,
                sources=dict(gbm=int(gl_traf.sum()), pilot=0, fast_buf=0, fourier_rm=int((~gl_traf).sum())),
                hits=[], cells=list(p0_cells.values()),
                exam_hyb_pct=base_exam_2m["hyb_all"], exam_nlos_pct=base_exam_2m["rm_nlos"],
                mapped_sf_pct=base_mapped_2m["hyb_all"], n_real_cells=0,
            ))

        last_exam_hyb = base_exam_2m["hyb_all"]
        last_exam_nlos = base_exam_2m["rm_nlos"]
        last_mapped = base_mapped_2m["hyb_all"]
        last_n_real = 0

        for p in range(n_passes):
            pd = pass_data[p]
            se_arr = np.zeros(len(pd["idx"]))
            pil_arr = np.zeros(len(pd["idx"]), dtype=bool)
            src_counts = dict(gbm=0, pilot=0, fast_buf=0, fourier_rm=0)
            pass_hits = []
            pass_cell_obs = {}  # c_key -> (src_code, se_pct_list, beam_deg, los_flag)

            for i in range(len(pd["idx"])):
                gps_i = pd["gps"][i]
                h_i = pd["h"][i : i + 1]
                opt_i = max(float(pd["opt"][i]), 1e-6)
                c_key = train_field.key(gps_i)
                los_i = int(not pd["nlos"][i])

                if pd["gl"][i]:
                    v_used = pd["gbm"][i : i + 1]
                    se_i = float(cal_SE(h_i, v_used, noise)[0])
                    se_arr[i] = se_i
                    src_counts["gbm"] += 1
                    src_code = 3
                else:
                    R_q, _, W_eff, any_dirty, age = train_field.query(gps_i, t_now=float(p))
                    if W_eff >= w_min:
                        graduated_keys.add(c_key)
                    is_mapped_cell = c_key in mapped_keys
                    is_grad_cell = is_mapped_cell or (c_key in graduated_keys) or (W_eff >= w_min)
                    need_ood = (pd["d_tr"][i] > R_OOD_M) and (not is_grad_cell)
                    p_probe = 0.0 if need_ood else 0.02 * (1.0 - np.exp(-min(age, 100.0) / 25.0))
                    fire_pilot = need_ood or (rng_sim.random() < p_probe)

                    if fire_pilot:
                        v_rp, R_raw, R_rp, snr_rp = sample_noisy_pilot(h_i, noise, rp100, rng_sim)
                        v_used = v_rp
                        se_i = float(cal_SE(h_i, v_rp, noise)[0]) * (1.0 - OVERHEAD_100)
                        se_arr[i] = se_i
                        pil_arr[i] = True
                        src_counts["pilot"] += 1
                        src_code = 0
                        R_obs = R_raw if flavour == "raw_pilot_cov" else R_rp
                        is_val_car = rng_sim.random() < 0.15
                        if is_val_car:
                            val_field.update(gps_i, R_obs, snr_rp, t_now=float(p))
                        else:
                            train_field.update(gps_i, R_obs, snr_rp, t_now=float(p))
                            _, _, w_after, _, _ = train_field.query(gps_i, t_now=float(p))
                            if w_after >= w_min:
                                graduated_keys.add(c_key)
                        if capture_web:
                            pass_hits.append([round(float(gps_i[0]), 1), round(float(gps_i[1]), 1), int(is_val_car)])
                    elif any_dirty and R_q is not None and is_grad_cell:
                        v_used = top_eig_beam(R_q)
                        se_i = float(cal_SE(h_i, v_used, noise)[0])
                        se_arr[i] = se_i
                        src_counts["fast_buf"] += 1
                        src_code = 1
                    else:
                        v_used = infer_rm(cur_rm, gps_i[None, :], bounds)
                        se_i = float(cal_SE(h_i, v_used, noise)[0])
                        se_arr[i] = se_i
                        src_counts["fourier_rm"] += 1
                        src_code = 2

                if capture_web:
                    se_pct_i = min(100.0, 100.0 * se_i / opt_i)
                    bdeg = beam_peak_deg(v_used, gps_i, ctx["bs_xyz"][:2])
                    rec = pass_cell_obs.get(c_key)
                    if rec is None:
                        pass_cell_obs[c_key] = [src_code, [se_pct_i], bdeg, los_i]
                    else:
                        rec[0] = src_code
                        rec[1].append(se_pct_i)
                        rec[2] = bdeg

            m_nl = pd["nlos"]
            p_all_pct = round(float(100.0 * se_arr.mean() / pd["opt"].mean()), 2)
            p_nlos_pct = round(float(100.0 * se_arr[m_nl].mean() / pd["opt"][m_nl].mean()), 2)
            p_pil_pct = round(float(100.0 * pil_arr.mean()), 2)
            online_curve.append(dict(
                pass_idx=p + 1,
                all_pct=p_all_pct,
                nlos_pct=p_nlos_pct,
                pilot_pct=p_pil_pct,
                sources=src_counts,
            ))

            retrain_now = (p + 1) in consolidate_at
            retrain_info = None
            if retrain_now:
                # Consolidate all graduated cells (export at w_min=0.05 for already-graduated keys via snapshot field)
                snap_field = OnlineEWMAField(tau_mem=None)
                for k_c, st_c in train_field.cells.items():
                    ctr_c = train_field.center(k_c)
                    R_c, S_c, W_c, _, _ = train_field.query(ctr_c, t_now=float(p))
                    if R_c is not None and (W_c >= w_min or k_c in graduated_keys or k_c in mapped_keys):
                        graduated_keys.add(k_c)
                        snap_field.update(ctr_c, R_c, float(S_c or 0.0), t_now=float(p), weight=float(w_min))
                cur_rm, gate_info = consolidate_fourier_rm(
                    cur_rm, sionna_xy, sionna_R, snap_field, val_field,
                    bounds, noise, w_min=float(w_min),
                    fallback_val_xy=va_xy, fallback_val_R=va_R,
                    epochs=180, lr=5e-4, seed=100 + p, t_now=float(p),
                )
                if gate_info["accepted"]:
                    mapped_keys.update(snap_field.cells.keys())
                    for k_m in snap_field.cells.keys():
                        if k_m in train_field.cells:
                            train_field.cells[k_m].dirty = False
                ex_clean = eval_hybrid_standalone(cur_rm, exam_idx, gps_seed=None)
                ex_2m = eval_hybrid_standalone(cur_rm, exam_idx, gps_seed=501)
                mp_2m = eval_hybrid_standalone(cur_rm, va_idx, gps_seed=502)
                rm_checkpoints.append(dict(
                    after_pass=p + 1, exam_clean=ex_clean, exam_2m=ex_2m, mapped_2m=mp_2m, gate=gate_info,
                ))
                last_exam_hyb = ex_2m["hyb_all"]
                last_exam_nlos = ex_2m["rm_nlos"]
                last_mapped = mp_2m["hyb_all"]
                last_n_real = gate_info["n_real_cells"]
                retrain_info = dict(
                    accepted=gate_info["accepted"],
                    n_real_cells=gate_info["n_real_cells"],
                    n_real_val_cells=gate_info["n_real_val_cells"],
                    exam_hyb_pct=ex_2m["hyb_all"],
                    exam_nlos_pct=ex_2m["rm_nlos"],
                    mapped_sf_pct=mp_2m["hyb_all"],
                )
                print(
                    f"    [3 AM Retrain @ Pass {p+1:2d}] Accepted={gate_info['accepted']} | "
                    f"RealCells={gate_info['n_real_cells']} | "
                    f"Exam(2m GPS) RM={ex_2m['rm_all']:5.2f}% (NLoS {ex_2m['rm_nlos']:5.2f}%), "
                    f"Hyb={ex_2m['hyb_all']:5.2f}% | Old Mapped SF={mp_2m['hyb_all']:5.2f}%",
                    flush=True,
                )

            if capture_web:
                # Snapshot EVERY cell seen on Vallejo & Powell St with 100% consistent post-pass live state!
                all_keys = set(train_field.cells.keys()) | set(pass_cell_obs.keys())
                snap_cells = []
                for ck in sorted(all_keys):
                    ctr = train_field.center(ck)
                    st = train_field.cells.get(ck)
                    R_q, S_q, W_eff, any_dirty, age = train_field.query(ctr, t_now=float(p))
                    w_own = round(float(st.W), 2) if st is not None else 0.0
                    s_db = round(float(S_q), 1) if S_q is not None else 0.0
                    age_v = round(float(min(age, 99.0)), 1) if np.isfinite(age) else 99.0
                    obs = pass_cell_obs.get(ck)
                    lf = obs[3] if obs is not None else 0
                    se_m = round(float(np.mean(obs[1])), 1) if obs is not None else p_all_pct
                    # Determine exact live serving system READY for the next car (always consistent with W_eff!)
                    if lf == 1:
                        src_c = 3  # 3D GBM Direct LoS (0% pilots)
                    elif ck in mapped_keys and not any_dirty:
                        src_c = 2  # Consolidated Fourier RM (absorbed at 3 AM retrain!)
                    elif (ck in graduated_keys or W_eff >= w_min) and any_dirty:
                        src_c = 1  # Same-Day 3x3 EWMA Buffer (graduated, pending 3 AM retrain)
                    elif ck in graduated_keys or W_eff >= w_min:
                        src_c = 2  # Consolidated Fourier RM (absorbed at 3 AM retrain!)
                    else:
                        src_c = 0  # Failsafe 3 -> RP 100% (still collecting pilots)
                    if obs is not None:
                        bdeg = obs[2]
                    else:
                        bdeg = beam_peak_deg(top_eig_beam(R_q), ctr, ctx["bs_xyz"][:2]) if R_q is not None else 0.0
                    snap_cells.append([
                        ck[0], ck[1], int(src_c), w_own, round(float(W_eff), 2), s_db,
                        age_v, int(any_dirty), se_m, round(eig_concentration_pct(R_q), 1), round(float(bdeg), 1), int(lf),
                    ])
                web_exp1_passes.append(dict(
                    p=p + 1, day=day_of_pass(p + 1), retrain=retrain_now, retrain_info=retrain_info,
                    all_pct=p_all_pct, nlos_pct=p_nlos_pct, pilot_pct=p_pil_pct,
                    sources=src_counts, hits=pass_hits, cells=snap_cells,
                    exam_hyb_pct=last_exam_hyb, exam_nlos_pct=last_exam_nlos,
                    mapped_sf_pct=last_mapped, n_real_cells=last_n_real,
                ))

        two_timescale[flavour] = dict(w_min=w_min, online_curve=online_curve, rm_checkpoints=rm_checkpoints)

    web_exp1 = dict(
        streets=ctx["heldout_streets"],
        cell_size_m=CELL_SIZE_M,
        spatial_sigma_m=SPATIAL_SIGMA_M,
        tau_mem=8.0,
        w_min=3.0,
        mean_oracle_bps=round(float(opt_traf_ref.mean()), 3),
        exam_oracle_bps=round(float(cal_opt_SE(ctx["h_all"][exam_idx], noise).mean()), 3),
        mapped_oracle_bps=round(float(cal_opt_SE(ctx["h_all"][va_idx], noise).mean()), 3),
        baselines=baselines,
        exam_pts=[[round(float(xy[k, 0]), 1), round(float(xy[k, 1]), 1), int(los[k])] for k in exam_idx],
        passes=web_exp1_passes,
    )
    return dict(baselines=baselines, sweep=sweep_results, two_timescale=two_timescale), web_exp1


# ---------------------------------------------------------------------------
# Experiment 2 — Permanent Scaffolding + EWMA + S_cell + Staleness Probe (LoS & NLoS)
# ---------------------------------------------------------------------------
def run_experiment_2(ctx: dict):
    print("\n=== Experiment 2: Permanent Scaffolding + EWMA + S_cell + Staleness Probe (LoS & NLoS) ===", flush=True)
    xy = ctx["xy"]
    tr_idx = np.flatnonzero(ctx["tr_mask"])
    va_idx = np.flatnonzero(ctx["va_mask"])
    los = ctx["los"]
    noise = ctx["noise"]
    bounds = ctx["bounds"]
    base_rm = ctx["base_rm"]
    rp100 = ctx["rp100"]

    # Physically block ONLY the dominant angle on all mapped validation spots, then select
    # spots (both LoS & NLoS) that genuinely suffer >5 dB drop under old beam YET retain
    # meaningful surviving secondary reflections (Oracle SE >= 1.5 bps/Hz after blocking).
    h_va_orig = ctx["h_clean_all"][va_idx]
    gbm_va = ctx["gbm_all"][va_idx]
    los_va = los[va_idx]
    h_va_blk = block_dominant_angle(h_va_orig, los_va, gbm_va)

    b_rm_va = infer_rm(base_rm, xy[va_idx], bounds)
    b_old_va = np.where(ctx["geom_los_all"][va_idx][:, None, None, None], gbm_va, b_rm_va)

    cand_los, cand_nlos = [], []
    for k in range(len(va_idx)):
        h0 = h_va_orig[k : k + 1]
        hb = h_va_blk[k : k + 1]
        opt_b = float(cal_opt_SE(hb, noise)[0])
        snr_before = beam_snr_db(h0, b_old_va[k : k + 1], noise)
        snr_after_old = beam_snr_db(hb, b_old_va[k : k + 1], noise)
        drop_db = snr_before - snr_after_old
        if drop_db >= 6.0 and opt_b >= 1.5:
            if los_va[k]:
                cand_los.append(k)
            else:
                cand_nlos.append(k)

    # Take up to 25 LoS + 25 NLoS mapped street spots
    sel_los = np.asarray(cand_los[:25], dtype=int)
    sel_nlos = np.asarray(cand_nlos[:25], dtype=int)
    sel_local = np.concatenate([sel_los, sel_nlos])
    sel_global = va_idx[sel_local]
    sel_is_los = los_va[sel_local]
    h_orig_sel = h_va_orig[sel_local]
    h_blk_sel = h_va_blk[sel_local]
    print(f"  Selected {len(sel_global)} mapped canyon spots ({int(sel_is_los.sum())} LoS + {int((~sel_is_los).sum())} NLoS) "
          f"with >=6 dB scaffolding drop & surviving secondary bounces.", flush=True)

    # Timeline: Passes 1..10 Normal | Passes 11..40 Permanent Scaffolding | Passes 41..70 Scaffolding Removed
    n_passes = 70
    scaff_start, scaff_end = 10, 40  # 0-indexed: passes 10..39 (1-indexed 11..40) are blocked

    # Pre-generate 70 causal passes (shared across all ablations!)
    p2_data = []
    for p in range(n_passes):
        is_blk = scaff_start <= p < scaff_end
        rng_p = np.random.default_rng(50_000 + p * 73)
        h_base_p = h_blk_sel if is_blk else h_orig_sel
        h_p = add_fading(h_base_p, 0.1, seed=60_000 + p)
        opt_p = cal_opt_SE(h_p, noise)
        gps_p = xy[sel_global] + rng_p.normal(0.0, GPS_SIGMA_M / np.sqrt(2.0), (len(sel_global), 2))
        gbm_p = base.gbm_3d_beams(gps_p, ctx["ground"], ctx["origin"], ctx["bs_xyz"])
        gl_p = los_with_terrain(ctx["bs_xyz"], gps_p, ctx["ground"] + ctx["heights"], ctx["ground"], ctx["origin"]).astype(bool)
        p2_data.append(dict(is_blk=is_blk, h=h_p, opt=opt_p, gps=gps_p, gbm=gbm_p, gl=gl_p))

    def run_variant(name: str, tau_mem: float | None, p_max_probe: float, update_s_cell: bool, use_healing: bool):
        field = OnlineEWMAField(tau_mem=tau_mem)
        fixed_snr_field = OnlineEWMAField(tau_mem=None)  # frozen pre-scaffolding S_cell baseline
        rng_v = np.random.default_rng(909)
        # Pre-seed mapped street with realistic pre-construction history (10 prior real passes)
        # Strictly using the deployed Hybrid map's normal beam/SNR (zero oracle channel leakage!)
        for i in range(len(sel_global)):
            xy_i = xy[sel_global[i]]
            h0_i = h_orig_sel[i : i + 1]
            v0_i = gbm_va[sel_local[i] : sel_local[i] + 1] if sel_is_los[i] else b_rm_va[sel_local[i] : sel_local[i] + 1]
            s0_i = beam_snr_db(h0_i, v0_i, noise)
            p0_i = float(noise * (10.0 ** (s0_i / 10.0)))
            v0_mid = v0_i[0, 6, :, 0].astype(np.complex128)
            R0_i = p0_i * np.outer(v0_mid, np.conj(v0_mid))
            field.update(xy_i, R0_i, s0_i, t_now=-1.0, weight=10.0)
            fixed_snr_field.update(xy_i, R0_i, s0_i, t_now=-1.0, weight=10.0)
        field.mark_consolidated(w_min=1.0, t_now=0.0)
        curves = []
        web_passes = []

        for p in range(n_passes):
            pd = p2_data[p]
            n = len(sel_global)
            se_arr = np.zeros(n)
            pil_arr = np.zeros(n, dtype=bool)
            fs2_arr = np.zeros(n, dtype=bool)
            pass_hits = []
            pass_cells = []

            for i in range(n):
                gps_i = pd["gps"][i]
                h_i = pd["h"][i : i + 1]
                opt_i = max(float(pd["opt"][i]), 1e-6)
                ck = field.key(xy[sel_global[i]])

                # Default pre-scaffolding map beam (3D GBM on LoS, Fourier RM on NLoS)
                if pd["gl"][i]:
                    v_default = pd["gbm"][i : i + 1]
                else:
                    v_default = infer_rm(base_rm, gps_i[None, :], bounds)

                R_q, S_q, W_eff, any_dirty, age = field.query(gps_i, t_now=float(p))
                _, S_q_fixed, _, _, _ = fixed_snr_field.query(gps_i, t_now=float(p))

                # Serving beam: healed EWMA covariance stays active once updated (dirty) —
                # never erase a healed cell during silent 0%-pilot operation just because W_eff decayed!
                if use_healing and any_dirty and R_q is not None:
                    v_serve = top_eig_beam(R_q)
                    base_src = 1
                else:
                    v_serve = v_default
                    base_src = 3 if pd["gl"][i] else 2

                # Expected SNR baseline for Failsafe 2 (always 3x3 smoothed; never revert S_cell to frozen baseline!)
                if update_s_cell and S_q is not None:
                    exp_snr = S_q
                else:
                    exp_snr = S_q_fixed

                # 1. Check Staleness Verification Probe (scheduled before TX)
                # Overridden (dirty) cells probe faster to detect cleared obstacles; clean cells probe rarely.
                p_cap = p_max_probe if any_dirty else min(p_max_probe, 0.02)
                p_probe = (p_cap * (1.0 - np.exp(-min(age, 100.0) / 8.0))) if p_cap > 0.0 else 0.0
                probe_fired = rng_v.random() < p_probe

                if probe_fired:
                    v_rp, R_raw, R_rp, snr_rp = sample_noisy_pilot(h_i, noise, rp100, rng_v)
                    v_used = v_rp
                    se_i = float(cal_SE(h_i, v_rp, noise)[0]) * (1.0 - OVERHEAD_100)
                    se_arr[i] = se_i
                    pil_arr[i] = True
                    src_c = 4  # Staleness probe pilot
                    pass_hits.append([round(float(gps_i[0]), 1), round(float(gps_i[1]), 1), 2])
                    if use_healing:
                        # Check base-map compatibility strictly from the noisy pilot covariance R_raw (zero oracle leakage!)
                        # Symmetric to FS2 (4.5 dB): base map is healthy when within 4.5 dB of live pilot SNR.
                        v_def_mid = v_default[0, v_default.shape[1] // 2, :, 0].astype(np.complex128)
                        p_def_est = float(np.real(np.vdot(v_def_mid, R_raw @ v_def_mid)))
                        snr_base_est = 10.0 * np.log10(max(p_def_est, 1e-30) / noise)
                        base_healthy = (snr_rp - snr_base_est) <= 4.5

                        if tau_mem is not None and any_dirty and (
                            (exp_snr is not None and (snr_rp - exp_snr) > 4.5) or base_healthy
                        ):
                            # Obstacle cleared (large positive jump or base map matches live pilot again) -> fast reset!
                            field.reset_neighborhood(
                                gps_i, R_raw, snr_base_est if base_healthy else snr_rp,
                                t_now=float(p), revert_to_base=base_healthy,
                            )
                            # Under 2 m GPS jitter, also clear older dirty fringe cells within 2*sigma (4 m) so no zombie override lingers
                            if base_healthy:
                                cix, ciy = field.key(gps_i)
                                for dx2 in range(-2, 3):
                                    for dy2 in range(-2, 3):
                                        k2 = (cix + dx2, ciy + dy2)
                                        st2 = field.cells.get(k2)
                                        if st2 is not None and st2.dirty and st2.t_last < float(p):
                                            del field.cells[k2]
                        elif not any_dirty and base_healthy:
                            # Clean cell verified still healthy -> refresh timestamp/SNR without poisoning dirty=True!
                            field.update(gps_i, R_raw, snr_base_est, t_now=float(p), mark_dirty=False)
                        else:
                            field.update(gps_i, R_raw, snr_rp, t_now=float(p))
                else:
                    # 2. Normal 0%-pilot attempt -> check live serving SNR against cell's expected SNR (Failsafe 2!)
                    live_snr = beam_snr_db(h_i, v_serve, noise)
                    fs2_triggered = (exp_snr is not None) and ((exp_snr - live_snr) > 4.5)
                    if fs2_triggered:
                        v_rp, R_raw, R_rp, snr_rp = sample_noisy_pilot(h_i, noise, rp100, rng_v)
                        v_used = v_rp
                        se_i = float(cal_SE(h_i, v_rp, noise)[0]) * (1.0 - OVERHEAD_100)
                        se_arr[i] = se_i
                        pil_arr[i] = True
                        fs2_arr[i] = True
                        src_c = 0  # Failsafe 2 RP 100%
                        pass_hits.append([round(float(gps_i[0]), 1), round(float(gps_i[1]), 1), 0])
                        if use_healing:
                            field.update(gps_i, R_raw, snr_rp, t_now=float(p))
                    else:
                        v_used = v_serve
                        se_i = float(cal_SE(h_i, v_serve, noise)[0])
                        se_arr[i] = se_i
                        src_c = base_src

                # Compact cell record anchored at the canyon spot's 2 m cell
                st_c = field.cells.get(ck)
                R_c, S_c, W_c, d_c, a_c = field.query(field.center(ck), t_now=float(p))
                w_own = round(float(st_c.W), 2) if st_c is not None else 0.0
                s_val = round(float(exp_snr if exp_snr is not None else (S_c or 0.0)), 1)
                a_val = round(float(min(a_c, 99.0)), 1) if np.isfinite(a_c) else 99.0
                bdeg = beam_peak_deg(v_used, xy[sel_global[i]], ctx["bs_xyz"][:2])
                pass_cells.append([
                    ck[0], ck[1], int(src_c), w_own, round(float(W_c), 2), s_val,
                    a_val, int(d_c), round(min(100.0, 100.0 * se_i / opt_i), 1),
                    round(eig_concentration_pct(R_c), 1), round(float(bdeg), 1), int(sel_is_los[i]),
                ])

            m_l = sel_is_los
            m_n = ~sel_is_los
            c_rec = dict(
                pass_idx=p + 1,
                is_blocked=pd["is_blk"],
                all_pct=round(float(100.0 * se_arr.mean() / pd["opt"].mean()), 2),
                los_pct=round(float(100.0 * se_arr[m_l].mean() / pd["opt"][m_l].mean()), 2),
                nlos_pct=round(float(100.0 * se_arr[m_n].mean() / pd["opt"][m_n].mean()), 2),
                pilot_pct=round(float(100.0 * pil_arr.mean()), 2),
                fs2_pct=round(float(100.0 * fs2_arr.mean()), 2),
            )
            curves.append(c_rec)
            web_passes.append(dict(p=p + 1, is_blocked=pd["is_blk"], hits=pass_hits, cells=pass_cells))

        def phase_avg(p0, p1):
            sl = curves[p0:p1]
            return dict(
                all_pct=round(float(np.mean([c["all_pct"] for c in sl])), 2),
                los_pct=round(float(np.mean([c["los_pct"] for c in sl])), 2),
                nlos_pct=round(float(np.mean([c["nlos_pct"] for c in sl])), 2),
                pilot_pct=round(float(np.mean([c["pilot_pct"] for c in sl])), 2),
                fs2_pct=round(float(np.mean([c["fs2_pct"] for c in sl])), 2),
            )

        summary = dict(
            phase1_normal=phase_avg(0, scaff_start),
            phase2_early_scaff=phase_avg(scaff_start, scaff_start + 5),
            phase2_healed_scaff=phase_avg(scaff_start + 10, scaff_end),
            phase3_recovered=phase_avg(scaff_end + 15, n_passes),
            curves=curves,
        )
        print(
            f"  [{name:26s}] Normal={summary['phase1_normal']['all_pct']:5.1f}% | "
            f"HealedScaff={summary['phase2_healed_scaff']['all_pct']:5.1f}% ({summary['phase2_healed_scaff']['pilot_pct']:4.1f}%p, FS2={summary['phase2_healed_scaff']['fs2_pct']:4.1f}%) | "
            f"PostClear={summary['phase3_recovered']['all_pct']:5.1f}% (LoS {summary['phase3_recovered']['los_pct']:5.1f}%, NLoS {summary['phase3_recovered']['nlos_pct']:5.1f}%)",
            flush=True,
        )
        return summary, web_passes

    v_full, wp_full = run_variant("Full (EWMA+S_cell+Probe)", tau_mem=4.0, p_max_probe=0.14, update_s_cell=True, use_healing=True)
    v_no_ewma, wp_no_ewma = run_variant("No EWMA (Equal Avg)", tau_mem=None, p_max_probe=0.14, update_s_cell=True, use_healing=True)
    v_no_probe, wp_no_probe = run_variant("No Staleness Probe (p=0)", tau_mem=4.0, p_max_probe=0.0, update_s_cell=True, use_healing=True)
    v_no_scell, wp_no_scell = run_variant("No S_cell (Fixed SNR)", tau_mem=4.0, p_max_probe=0.14, update_s_cell=False, use_healing=True)
    v_static, wp_static = run_variant("Static Map (No Healing)", tau_mem=4.0, p_max_probe=0.0, update_s_cell=False, use_healing=False)

    variants = dict(
        full_self_healing=v_full,
        no_ewma=v_no_ewma,
        no_staleness_probe=v_no_probe,
        no_s_cell=v_no_scell,
        static_no_healing=v_static,
    )
    web_exp2 = dict(
        n_spots=int(len(sel_global)),
        n_los=int(sel_is_los.sum()),
        n_nlos=int((~sel_is_los).sum()),
        cell_size_m=CELL_SIZE_M,
        spatial_sigma_m=SPATIAL_SIGMA_M,
        tau_mem=4.0,
        mean_oracle_normal_bps=round(float(np.mean([pd["opt"].mean() for pd in p2_data[:scaff_start]])), 3),
        mean_oracle_scaff_bps=round(float(np.mean([pd["opt"].mean() for pd in p2_data[scaff_start:scaff_end]])), 3),
        scaffolding_passes=[scaff_start + 1, scaff_end],
        variant_meta=dict(
            full_self_healing="Full System · EWMA + S_cell + Probe",
            no_s_cell="No S_cell · Fixed SNR",
            no_ewma="No EWMA · Equal Avg",
            no_staleness_probe="No Staleness Probe",
            static_no_healing="Static Map · FS2 Only",
        ),
        curves={k: [
            [c["pass_idx"], c["all_pct"], c["los_pct"], c["nlos_pct"], c["pilot_pct"], c["fs2_pct"]]
            for c in v["curves"]
        ] for k, v in variants.items()},
        summaries={k: {pk: v[pk] for pk in ("phase1_normal", "phase2_healed_scaff", "phase3_recovered")} for k, v in variants.items()},
        passes_by_variant=dict(
            full_self_healing=wp_full,
            no_s_cell=wp_no_scell,
            no_ewma=wp_no_ewma,
            no_staleness_probe=wp_no_probe,
            static_no_healing=wp_static,
        ),
    )
    return dict(
        n_spots=int(len(sel_global)),
        n_los=int(sel_is_los.sum()),
        n_nlos=int((~sel_is_los).sum()),
        scaffolding_passes=[scaff_start + 1, scaff_end],
        variants=variants,
    ), web_exp2


# ---------------------------------------------------------------------------
# Publication-Quality 3-Panel Overview Figure
# ---------------------------------------------------------------------------
def plot_overview(exp1: dict, exp2: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)

    # --- Panel A: Exp 1 Online Causal Healing & Pilot Collapse on Vallejo & Powell St ---
    ax = axes[0]
    tt_raw = exp1["two_timescale"]["raw_pilot_cov"]
    tt_rp = exp1["two_timescale"]["rp_denoised_cov"]
    passes = [c["pass_idx"] for c in tt_raw["online_curve"]]
    se_raw = [c["all_pct"] for c in tt_raw["online_curve"]]
    pil_raw = [c["pilot_pct"] for c in tt_raw["online_curve"]]
    se_rp = [c["all_pct"] for c in tt_rp["online_curve"]]

    ax.axhline(exp1["baselines"]["always_rp100_traffic_all"], color="#64748b", ls="--", lw=1.3, label=f"Always-Pilot RP 100% ({exp1['baselines']['always_rp100_traffic_all']:.1f}%)")
    ax.axhline(exp1["baselines"]["fourier_unhealed_exam_2m"]["rm_all"], color="#ef4444", ls=":", lw=1.4, label=f"Unhealed Fourier RM ({exp1['baselines']['fourier_unhealed_exam_2m']['rm_all']:.1f}%)")
    ax.plot(passes, se_raw, "-o", ms=4.5, lw=2.2, color="#2563eb", label="Self-Healing (Raw Pilot Cov, W=3)")
    ax.plot(passes, se_rp, "-s", ms=4.0, lw=1.8, color="#0d9488", label="Self-Healing (RP-Denoised Cov, W=3)")
    ax.set(xlabel="Traffic pass on unseen Vallejo & Powell St", ylabel="Causal net rate (% of optimal)",
           xlim=(0.5, 20.5), ylim=(30, 92), title="A. Unseen-Street Bootstrapping (Causal + 2 m GPS)")
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(passes, pil_raw, "--^", ms=3.8, lw=1.6, color="#f97316", alpha=0.85, label="Failsafe 3 Pilot Rate (%)")
    ax2.set_ylabel("Failsafe 3 pilot rate (%)", color="#ea580c")
    ax2.tick_params(axis="y", labelcolor="#ea580c")
    ax2.set_ylim(-2, 102)
    h1, lab1 = ax.get_legend_handles_labels()
    h2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lab1 + lab2, loc="upper right", fontsize=7.4, framealpha=0.93)

    # --- Panel B: Exp 1 Consolidated Fourier RM Standalone (Held-Out 20% Exam + Old SF Streets) ---
    ax = axes[1]
    ck_raw = tt_raw["rm_checkpoints"]
    ck_rp = tt_rp["rm_checkpoints"]
    xp = [c["after_pass"] for c in ck_raw]
    ex_hyb_raw = [c["exam_2m"]["hyb_all"] for c in ck_raw]
    ex_nlos_raw = [c["exam_2m"]["rm_nlos"] for c in ck_raw]
    ex_hyb_rp = [c["exam_2m"]["hyb_all"] for c in ck_rp]
    mp_raw = [c["mapped_2m"]["hyb_all"] for c in ck_raw]

    ax.plot(xp, mp_raw, "-D", ms=5.5, lw=2.0, color="#0f766e", label="Old Mapped SF Streets (Zero Forgetting)")
    ax.plot(xp, ex_hyb_raw, "-o", ms=5.5, lw=2.3, color="#4f46e5", label="Healed Fourier RM — Raw Cov (20% Exam, 0%p)")
    ax.plot(xp, ex_nlos_raw, "--o", ms=4.5, lw=1.7, color="#7c3aed", label="Healed Fourier RM — Unseen NLoS Only")
    ax.plot(xp, ex_hyb_rp, "-s", ms=4.5, lw=1.6, color="#0ea5e9", label="Healed Fourier RM — RP-Denoised Cov")
    ax.axhline(exp1["baselines"]["always_rp100_traffic_all"], color="#64748b", ls="--", lw=1.2, label="Always-Pilot RP 100% (9.5% overhead)")
    ax.set(xlabel="Nightly consolidation after pass #", ylabel="Standalone 0%-pilot net rate (% optimal)",
           xticks=xp, ylim=(15, 98), title="B. Consolidated Fourier RM (Zero-Leakage Exam)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.3, framealpha=0.92)

    # --- Panel C: Exp 2 Permanent Scaffolding + EWMA + S_cell + Staleness Probe (LoS & NLoS) ---
    ax = axes[2]
    v = exp2["variants"]
    p2_x = [c["pass_idx"] for c in v["full_self_healing"]["curves"]]
    sp0, sp1 = exp2["scaffolding_passes"]
    ax.axvspan(sp0 - 0.5, sp1 + 0.5, color="#fee2e2", alpha=0.55, label="Permanent Scaffolding (Dominant Path Blocked)")
    ax.plot(p2_x, [c["all_pct"] for c in v["full_self_healing"]["curves"]], lw=2.3, color="#2563eb", label="Full System (EWMA + S_cell + Probe)")
    ax.plot(p2_x, [c["all_pct"] for c in v["no_staleness_probe"]["curves"]], lw=1.8, ls="--", color="#ea580c", label="No Staleness Probe (Stuck Post-Clear)")
    ax.plot(p2_x, [c["all_pct"] for c in v["no_ewma"]["curves"]], lw=1.7, ls="-.", color="#9333ea", label="No EWMA (Equal-Weight Avg)")
    ax.plot(p2_x, [c["all_pct"] for c in v["no_s_cell"]["curves"]], lw=1.5, ls=(0, (3, 1, 1, 1)), color="#0d9488", label="No S_cell (Fixed SNR Baseline)")
    ax.plot(p2_x, [c["all_pct"] for c in v["static_no_healing"]["curves"]], lw=1.5, ls=":", color="#64748b", label="Static Map (Failsafe 2 Only)")
    ax.set(xlabel="Pass index (LoS + NLoS mapped canyon spots)", ylabel="Causal net rate (% of optimal)",
           xlim=(1, 70), ylim=(52, 98), title="C. Permanent Scaffolding & Post-Clear Recovery")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.1, framealpha=0.93)

    out_png = OUT / "self_healing_overview.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"\nSaved figure -> {out_png}", flush=True)


def main():
    t0 = perf_counter()
    torch.set_num_threads(4)
    ctx = load_or_train_base()
    exp1, web_exp1 = run_experiment_1(ctx)
    exp2, web_exp2 = run_experiment_2(ctx)
    summary = dict(
        config=dict(
            gps_sigma_m=GPS_SIGMA_M,
            cell_size_m=CELL_SIZE_M,
            spatial_sigma_m=SPATIAL_SIGMA_M,
            r_ood_m=R_OOD_M,
            overhead_rp100_pct=round(100.0 * OVERHEAD_100, 2),
        ),
        experiment_1_unseen_street=exp1,
        experiment_2_scaffolding_recovery=exp2,
        elapsed_sec=round(perf_counter() - t0, 1),
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    web_bundle = dict(
        cell_fields=["ix", "iy", "src", "w_cell", "w_eff", "s_db", "age", "dirty", "se_pct", "eig_pct", "beam_deg", "los"],
        src_labels={
            "0": "Failsafe RP 100% Pilot",
            "1": "Same-Day 3×3 EWMA Buffer · 0% pilots",
            "2": "Consolidated Fourier RM · 0% pilots",
            "3": "3D GBM Direct LoS · 0% pilots",
            "4": "Staleness Probe RP 100%",
        },
        unseen_street=web_exp1,
        scaffolding=web_exp2,
    )
    WEB_OUT.write_text(json.dumps(web_bundle, separators=(",", ":")))
    kb = WEB_OUT.stat().st_size / 1024.0
    print(f"Exported Web Explorer bundle -> {WEB_OUT} ({kb:.1f} KB)", flush=True)
    plot_overview(exp1, exp2)
    print(f"Done in {perf_counter() - t0:.1f}s -> {OUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
