"""28 GHz FR2 2D Planar Array (UPA) Scaling Study on San Francisco (32 -> 64 -> 128 Antennas).

Controlled array-size scaling experiment on the exact 1,500 static SF road
positions (1,000 train / 200 val / 300 test) at 28 GHz (120 kHz FR2 spacing,
12 subcarriers), sweeping realistic 5G/6G 2D rooftop panels:
  - 4x8  (NT =  32): RP50 =  4.76% REs, RP100 =  9.52% REs
  - 8x8  (NT =  64): RP50 =  9.52% REs, RP100 = 19.05% REs
  - 8x16 (NT = 128): RP50 = 19.05% REs, RP100 = 38.10% REs

Tests both Clean GPS (0 m) and Realistic Noisy GPS (sigma = 2 m, 3 seeds) to
measure whether pilot-free Hybrid MGAP (3D UPA GBM on LoS + 6-Octave Fourier RM
on NLoS) widens its net spectral-efficiency lead as massive MIMO pilot overhead
grows linearly with NT, or hits a narrow-beam GPS accuracy limit.

Usage (unattended with macOS caffeinate):
  caffeinate -dims arch -arm64 .venv/bin/python scripts/experiments/evaluate_sf_upa_scaling_28ghz.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "tor-mpl-cache"))

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config
from scripts.checks.compare_sionna_scenes import rasterise_by_mesh, scene_xml
from scripts.checks.los_ring_maps import los_with_terrain
from scripts.checks.munich_overlay import to_index
from scripts.experiments.ablate_sf_radio_map import FourierRadioMapNet
from utils.metrics import SELoss, add_fading, cal_SE, cal_opt_SE, normalise_V

FREQ_HZ = 28.0e9
SUBCARRIER_OFFSETS_HZ = np.arange(config.NC, dtype=float) * 120.0e3  # 12 x 120 kHz (FR2)
STATIC_3P5 = ROOT / "outputs/static/sf_r200_seed1_n1000"
OUT = ROOT / "outputs/mmwave_28ghz/upa_scaling"

DEFAULT_ARRAYS = ["4x8", "8x8", "8x16"]
GPS_NOISE_SEEDS = [1, 2, 3]
GPS_SIGMA_M = 2.0


def parse_array_spec(spec: str) -> tuple[int, int]:
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Expected RxC array spec like '4x8', got {spec!r}")
    r, c = int(parts[0]), int(parts[1])
    if r < 1 or c < 1:
        raise ValueError(f"Invalid array dimensions: {r}x{c}")
    return r, c


def pilot_overhead(nt: int, eta: int) -> float:
    """5G NR CSI-RS overhead: 0.5 RE / antenna port per 168-RE RB at eta=100%."""
    if nt < 0 or not (0 <= eta <= 100):
        raise ValueError(f"Expected nt >= 0 and 0 <= eta <= 100, got nt={nt}, eta={eta}")
    return (nt * (eta / 100.0) * 0.5) / 168.0


def _trace_upa_static(num_rows: int, num_cols: int, force: bool = False) -> Path:
    tag = f"{num_rows}x{num_cols}"
    nt = num_rows * num_cols
    arr_dir = OUT / tag
    arr_dir.mkdir(parents=True, exist_ok=True)
    cal_path = arr_dir / "calibration.json"
    if cal_path.exists() and (arr_dir / "CSI_raw.npy").exists() and not force:
        print(f"[trace {tag}] Found existing dataset at {arr_dir}, skipping trace.", flush=True)
        return arr_dir

    import sionna.rt as srt
    from sionna.rt import PathSolver, PlanarArray, Receiver, Transmitter, load_scene

    with np.load(STATIC_3P5 / "positions.npz", allow_pickle=True) as p:
        xyz = p["xyz"].copy()
        split = p["split"].copy()
        bs_xyz = p["bs_xyz"].copy()

    scene = load_scene(srt.scene.san_francisco)
    scene.frequency = FREQ_HZ
    scene.tx_array = PlanarArray(
        num_rows=num_rows,
        num_cols=num_cols,
        horizontal_spacing=0.5,
        vertical_spacing=0.5,
        pattern="iso",
        polarization="V",
    )
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.add(Transmitter(name="bs", position=bs_xyz.astype(float).tolist(), orientation=[0.0, 0.0, 0.0]))
    rx = Receiver(name="ue", position=xyz[0].astype(float).tolist(), orientation=[0.0, 0.0, 0.0])
    scene.add(rx)
    for mat in scene.radio_materials.values():
        mat.scattering_coefficient = 0.2

    # Save exact Sionna normalised antenna coordinates (in wavelengths) for zero-bug 3D UPA GBM
    p_norm = scene.tx_array.normalized_positions
    ant_norm_pos = np.stack(
        [
            np.asarray(p_norm.x.numpy()).reshape(-1),
            np.asarray(p_norm.y.numpy()).reshape(-1),
            np.asarray(p_norm.z.numpy()).reshape(-1),
        ],
        axis=-1,
    ).astype(np.float64)
    assert ant_norm_pos.shape == (nt, 3), f"Unexpected antenna positions shape {ant_norm_pos.shape}"

    solver = PathSolver(deterministic=True)
    n = len(xyz)
    csi = np.zeros((n, config.NC, 1, nt), dtype=np.complex64)
    los = np.zeros(n, dtype=bool)
    n_zero = 0
    t0 = perf_counter()

    print(f"[trace {tag}] Tracing {n} static SF points at 28 GHz ({num_rows}x{num_cols} = {nt} UPA)...", flush=True)
    for k in range(n):
        rx.position = xyz[k].tolist()
        paths = solver(
            scene,
            max_depth=5,
            samples_per_src=10_000_000,
            max_num_paths_per_src=10_000_000,
            synthetic_array=True,
            los=True,
            specular_reflection=True,
            diffuse_reflection=True,
            refraction=False,
            diffraction=True,
            edge_diffraction=True,
            seed=1,
        )
        cfr = np.asarray(
            paths.cfr(frequencies=SUBCARRIER_OFFSETS_HZ, normalize=False, normalize_delays=False, out_type="numpy")
        )
        # cfr shape: [num_rx, num_rx_ant, num_tx, num_tx_ant, num_time, num_freq]
        h = cfr[0, 0, 0, :, 0, :].T[:, None, :].astype(np.complex64)
        assert h.shape == (config.NC, 1, nt), f"Unexpected h shape {h.shape}"
        assert np.isfinite(h).all(), f"Non-finite CFR at index {k}"
        if np.mean(np.abs(h) ** 2) == 0.0:
            n_zero += 1
        csi[k] = h

        n_p = np.asarray(paths.valid).shape[-1]
        valid = np.asarray(paths.valid).reshape(-1, n_p)[0]
        inter = np.asarray(paths.interactions).reshape(5, -1, n_p)[:, 0]
        los[k] = bool(np.any(valid & (inter == 0).all(0)))

        if (k + 1) % 150 == 0 or (k + 1) == n:
            el = perf_counter() - t0
            rate = (k + 1) / max(el, 1e-6)
            rem = (n - k - 1) / max(rate, 1e-6)
            print(
                f"  [{tag}] {k + 1:4d}/{n} | elapsed {el:6.1f}s | ETA {rem:5.1f}s | LoS={int(los[:k + 1].sum())} | zero={n_zero}",
                flush=True,
            )

    # Identical training-only scaling & 15 dB linear-mean per-element SNR calibration
    tr = split == "train"
    te = split == "test"
    scale = float(np.max(np.abs(csi[tr])))
    h_tr_norm = csi[tr] / scale
    mean_tr_pow = float(np.mean(np.abs(h_tr_norm) ** 2))
    noise_power = mean_tr_pow / (10.0 ** (15.0 / 10.0))
    xy_tr = xyz[tr, :2]
    bounds = [xy_tr.min(axis=0).tolist(), xy_tr.max(axis=0).tolist()]

    h_te_norm = csi[te] / scale
    snr_te_db = 10.0 * np.log10(np.maximum(np.mean(np.abs(h_te_norm) ** 2, axis=(1, 2, 3)), 1e-30) / noise_power)

    np.save(arr_dir / "CSI_raw.npy", csi)
    np.save(arr_dir / "LoS.npy", los)
    np.save(arr_dir / "ant_norm_pos.npy", ant_norm_pos)
    cal = dict(
        array_tag=tag,
        num_rows=num_rows,
        num_cols=num_cols,
        nt=nt,
        frequency_hz=FREQ_HZ,
        subcarrier_spacing_hz=120.0e3,
        subcarrier_offsets_hz=SUBCARRIER_OFFSETS_HZ.tolist(),
        channel_scale_train_max_abs=scale,
        noise_power=noise_power,
        location_bounds_train=bounds,
        n_los_total=int(los.sum()),
        n_nlos_total=int((~los).sum()),
        n_zero_power=int(n_zero),
        pilot_overhead_rp50=round(pilot_overhead(nt, 50), 6),
        pilot_overhead_rp100=round(pilot_overhead(nt, 100), 6),
        test_per_element_snr_db=dict(
            median_all=round(float(np.median(snr_te_db)), 2),
            median_los=round(float(np.median(snr_te_db[los[te]])), 2),
            median_nlos=round(float(np.median(snr_te_db[~los[te]])), 2),
        ),
        trace_s=round(perf_counter() - t0, 2),
    )
    cal_path.write_text(json.dumps(cal, indent=2) + "\n")
    print(f"[trace {tag}] Saved to {arr_dir} in {cal['trace_s']:.1f}s", flush=True)
    return arr_dir


def gbm_3d_upa_beams(xy: np.ndarray, ground_z: np.ndarray, origin, bs_xyz: np.ndarray, ant_norm_pos: np.ndarray) -> np.ndarray:
    """Exact 3D plane-wave UPA steering vector using Sionna's saved antenna positions (in wavelengths)."""
    idx = to_index(xy, origin)
    ix = np.clip(idx[:, 0], 0, ground_z.shape[1] - 1)
    iy = np.clip(idx[:, 1], 0, ground_z.shape[0] - 1)
    z = ground_z[iy, ix] + 1.5
    xyz = np.column_stack([xy, z])
    dxyz = xyz - bs_xyz[None, :]
    u = dxyz / np.maximum(np.linalg.norm(dxyz, axis=-1, keepdims=True), 1e-12)  # (N, 3)
    # Phase shift matches Sionna PlanarArray convention: exp(-j 2 pi (u . p_lambda))
    phase = -2.0 * np.pi * (u @ ant_norm_pos.T)  # (N, NT)
    v = np.exp(1j * phase).astype(np.complex64)[:, None, :, None]
    return normalise_V(np.broadcast_to(v, (len(xy), config.NC, ant_norm_pos.shape[0], 1)).copy())


class ReducedPilotUPANet(nn.Module):
    """2D-panel ResNet for UPA reduced-pilot channel recovery.

    Operates directly on the true (num_rows, num_cols) spatial antenna grid
    (column-first ordering matching Sionna PlanarArray) so 3x3 convolutions
    interpolate across both vertical and horizontal neighbours.
    """

    def __init__(self, num_rows: int, num_cols: int, nc: int = config.NC):
        super().__init__()
        self.num_rows = num_rows
        self.num_cols = num_cols
        self.nc = nc
        self.conv1 = nn.Conv2d(2, 24, 3, padding=1)
        self.conv2 = nn.Conv2d(24, 48, 3, padding=1)
        self.conv3 = nn.Conv2d(48, 2, 3, padding=1)
        self.conv_final = nn.Conv2d(2, 2, 3, padding=1)
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 2, R, C)
        res = x
        h = self.relu(self.conv1(x))
        h = self.relu(self.conv2(h))
        h = self.tanh(self.conv3(h)) + res
        out = self.tanh(self.conv_final(h))  # (N, 2, R, C)
        # Flatten column-first (matching Sionna PlanarArray: index = col * R + row)
        out = out.permute(0, 3, 2, 1).reshape(x.shape[0], self.num_rows * self.num_cols, 2)
        v = torch.complex(out[..., 0], out[..., 1])  # (N, NT)
        v = v / torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(1e-12)
        return v[:, None, :, None].expand(-1, self.nc, -1, -1).contiguous()


def make_upa_cdm_pilot_features(
    csi_fading: np.ndarray, noise_power: float, num_rows: int, num_cols: int, eta: int = 50, seed: int = 1
) -> np.ndarray:
    """Delay-aligned CDM pilot observations shaped onto the true (R, C) UPA panel."""
    nt = num_rows * num_cols
    rng = np.random.default_rng(seed)
    ns = np.sqrt(noise_power / 2.0)
    cp = csi_fading[:, 0, 0, :] + ns * (
        rng.standard_normal((len(csi_fading), nt)) + 1j * rng.standard_normal((len(csi_fading), nt))
    )
    # Column-first reshape into (N, R, C): cp[:, col*R + row] -> panel[:, row, col]
    panel = cp.reshape(len(csi_fading), num_cols, num_rows).transpose(0, 2, 1)
    if eta == 50:
        rr, cc = np.meshgrid(np.arange(num_rows), np.arange(num_cols), indexing="ij")
        mask = ((rr + cc) % 2 == 0).astype(np.float32)
        panel = panel * mask[None, :, :]
    elif eta != 100:
        raise ValueError(f"Unsupported eta={eta}; expected 50 or 100")

    norm = np.maximum(np.linalg.norm(panel.reshape(len(csi_fading), -1), axis=-1, keepdims=True), 1e-12)
    panel = panel / norm[:, :, None]
    return np.stack([panel.real, panel.imag], axis=1).astype(np.float32)  # (N, 2, R, C)


def _train_rm(
    nt: int,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    noise: float,
    gps_jitter_m: float = 0.0,
    xy_tr_raw: torch.Tensor | None = None,
    bounds: np.ndarray | None = None,
    epochs: int = 900,
    seed: int = 1,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    hidden = 256 if nt <= 32 else (384 if nt <= 64 else 512)
    model = FourierRadioMapNet(Nc=config.NC, Nt=nt, num_freqs=6, hidden=hidden)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=35, min_lr=1e-5)
    loss_fn = SELoss(noise)

    b_lo = torch.as_tensor(bounds[0], dtype=torch.float32) if bounds is not None else None
    b_span = torch.as_tensor(bounds[1] - bounds[0], dtype=torch.float32) if bounds is not None else None
    sigma = gps_jitter_m / np.sqrt(2.0)

    n = len(y_tr)
    best_val = float("inf")
    best_state = None
    best_ep = 0
    t0 = perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 128):
            idx = perm[i : i + 128]
            yb = y_tr[idx]
            if gps_jitter_m > 0.0 and xy_tr_raw is not None:
                xy_j = xy_tr_raw[idx] + torch.randn((len(idx), 2), dtype=torch.float32) * sigma
                xb = (xy_j - b_lo) / b_span
            else:
                xb = x_tr[idx]
            opt.zero_grad()
            loss = loss_fn(yb, model(xb))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(y_va, model(x_va)).item())
        sched.step(vl)
        if vl < best_val:
            best_val = vl
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, best_ep, perf_counter() - t0


def _train_rp(h_tr: np.ndarray, h_va: np.ndarray, noise: float, num_rows: int, num_cols: int, eta: int, epochs: int = 200, seed: int = 1):
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_tr = torch.as_tensor(make_upa_cdm_pilot_features(h_tr, noise, num_rows, num_cols, eta=eta, seed=seed))
    x_va = torch.as_tensor(make_upa_cdm_pilot_features(h_va, noise, num_rows, num_cols, eta=eta, seed=seed + 100))
    y_tr = torch.as_tensor(h_tr, dtype=torch.complex64)
    y_va = torch.as_tensor(h_va, dtype=torch.complex64)

    model = ReducedPilotUPANet(num_rows, num_cols, nc=config.NC)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=20, min_lr=1e-5)
    loss_fn = SELoss(noise)
    ds = DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True)

    best_val, best_state = float("inf"), None
    t0 = perf_counter()
    for _ in range(epochs):
        model.train()
        for xb, yb in ds:
            opt.zero_grad()
            loss = loss_fn(yb, model(xb))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(y_va, model(x_va)).item())
        sched.step(vl)
        if vl < best_val:
            best_val = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, perf_counter() - t0


def _predict_beams(model: nn.Module, x_np: np.ndarray, batch_size: int = 256) -> np.ndarray:
    outs = []
    with torch.no_grad():
        for i in range(0, len(x_np), batch_size):
            xb = torch.as_tensor(x_np[i : i + batch_size], dtype=torch.float32)
            outs.append(model(xb).cpu().numpy())
    return normalise_V(np.concatenate(outs, axis=0))


def _metrics_dict(rates: np.ndarray, opt_se: np.ndarray, los_mask: np.ndarray, overhead: float = 0.0) -> dict:
    net = rates * (1.0 - overhead)
    nlos_mask = ~los_mask
    return dict(
        gross_se_all=round(float(rates.mean()), 4),
        net_se_all=round(float(net.mean()), 4),
        net_pct_all=round(float(100.0 * net.mean() / opt_se.mean()), 2),
        net_pct_los=round(float(100.0 * net[los_mask].mean() / opt_se[los_mask].mean()), 2),
        net_pct_nlos=round(float(100.0 * net[nlos_mask].mean() / opt_se[nlos_mask].mean()), 2),
        gross_pct_all=round(float(100.0 * rates.mean() / opt_se.mean()), 2),
        overhead_pct=round(float(100.0 * overhead), 2),
    )


def train_and_eval_array(num_rows: int, num_cols: int, heights, origin, ground) -> dict:
    torch.set_num_threads(4)
    tag = f"{num_rows}x{num_cols}"
    nt = num_rows * num_cols
    arr_dir = OUT / tag
    cal = json.loads((arr_dir / "calibration.json").read_text())
    scale = cal["channel_scale_train_max_abs"]
    bounds = np.array(cal["location_bounds_train"], dtype=float)
    noise = cal["noise_power"]
    ant_norm_pos = np.load(arr_dir / "ant_norm_pos.npy")

    with np.load(STATIC_3P5 / "positions.npz", allow_pickle=True) as p:
        xyz = p["xyz"]
        xy = xyz[:, :2]
        split = p["split"]
        bs_xyz = p["bs_xyz"]
    tr, va, te = split == "train", split == "validation", split == "test"

    raw = np.load(arr_dir / "CSI_raw.npy")
    los = np.load(arr_dir / "LoS.npy")
    h_all = add_fading((raw / scale).astype(np.complex64), 0.1, seed=1)

    # Sanity-verify 3D UPA GBM steering convention on train LoS before training anything
    gbm_tr = gbm_3d_upa_beams(xy[tr], ground, origin, bs_xyz, ant_norm_pos)
    opt_tr = cal_opt_SE(h_all[tr], noise)
    se_gbm_tr = cal_SE(h_all[tr], gbm_tr, noise)
    gbm_tr_los_pct = float(100.0 * se_gbm_tr[los[tr]].mean() / opt_tr[los[tr]].mean())
    print(f"[eval {tag}] 3D UPA GBM train LoS sanity check = {gbm_tr_los_pct:.2f}% Oracle", flush=True)
    assert gbm_tr_los_pct > 90.0, f"3D UPA GBM LoS mismatch ({gbm_tr_los_pct:.2f}%) — check steering phase sign!"

    x_norm = ((xy - bounds[0]) / (bounds[1] - bounds[0])).astype(np.float32)
    x_tr_t = torch.as_tensor(x_norm[tr], dtype=torch.float32)
    x_va_t = torch.as_tensor(x_norm[va], dtype=torch.float32)
    y_tr_t = torch.as_tensor(h_all[tr], dtype=torch.complex64)
    y_va_t = torch.as_tensor(h_all[va], dtype=torch.complex64)
    xy_tr_raw = torch.as_tensor(xy[tr], dtype=torch.float32)

    print(f"[eval {tag}] Training Fourier RM (clean)...", flush=True)
    rm_clean, ep_c, t_c = _train_rm(nt, x_tr_t, y_tr_t, x_va_t, y_va_t, noise, gps_jitter_m=0.0, seed=1)
    print(f"  Fourier RM clean: best_ep={ep_c} in {t_c:.1f}s", flush=True)

    print(f"[eval {tag}] Training Fourier RM (2m GPS-Aug)...", flush=True)
    rm_aug, ep_a, t_a = _train_rm(
        nt, x_tr_t, y_tr_t, x_va_t, y_va_t, noise, gps_jitter_m=GPS_SIGMA_M, xy_tr_raw=xy_tr_raw, bounds=bounds, seed=1
    )
    print(f"  Fourier RM 2m-aug: best_ep={ep_a} in {t_a:.1f}s", flush=True)

    print(f"[eval {tag}] Training ReducedPilotUPANet (RP 50% & RP 100%)...", flush=True)
    rp50, t_rp50 = _train_rp(h_all[tr], h_all[va], noise, num_rows, num_cols, eta=50, seed=1)
    rp100, t_rp100 = _train_rp(h_all[tr], h_all[va], noise, num_rows, num_cols, eta=100, seed=1)
    print(f"  RP50 ({t_rp50:.1f}s), RP100 ({t_rp100:.1f}s)", flush=True)

    # Save weights
    torch.save(rm_clean.state_dict(), arr_dir / "fourier_rm_clean.pt")
    torch.save(rm_aug.state_dict(), arr_dir / "fourier_rm_gps2m.pt")
    torch.save(rp50.state_dict(), arr_dir / "rp50_upa.pt")
    torch.save(rp100.state_dict(), arr_dir / "rp100_upa.pt")

    # Test evaluation
    h_te = h_all[te]
    xy_te = xy[te]
    los_te = los[te]
    opt_te = cal_opt_SE(h_te, noise)

    ov50 = pilot_overhead(nt, 50)
    ov100 = pilot_overhead(nt, 100)

    # Pilots (independent of GPS position error)
    v_rp50 = _predict_beams(rp50, make_upa_cdm_pilot_features(h_te, noise, num_rows, num_cols, eta=50, seed=999))
    v_rp100 = _predict_beams(rp100, make_upa_cdm_pilot_features(h_te, noise, num_rows, num_cols, eta=100, seed=999))
    se_rp50 = cal_SE(h_te, v_rp50, noise)
    se_rp100 = cal_SE(h_te, v_rp100, noise)

    # Clean GPS (0 m)
    surface = ground + heights
    geom_los_clean = los_with_terrain(bs_xyz, xy_te, surface, ground, origin).astype(bool)
    v_gbm_c = gbm_3d_upa_beams(xy_te, ground, origin, bs_xyz, ant_norm_pos)
    v_rm_c = _predict_beams(rm_clean, x_norm[te])
    v_rm_aug_c = _predict_beams(rm_aug, x_norm[te])
    v_hyb_c = np.where(geom_los_clean[:, None, None, None], v_gbm_c, v_rm_c)
    v_hyb_aug_c = np.where(geom_los_clean[:, None, None, None], v_gbm_c, v_rm_aug_c)

    clean_res = {
        "oracle_se": round(float(opt_te.mean()), 4),
        "gbm_3d": _metrics_dict(cal_SE(h_te, v_gbm_c, noise), opt_te, los_te, 0.0),
        "fourier_rm_clean": _metrics_dict(cal_SE(h_te, v_rm_c, noise), opt_te, los_te, 0.0),
        "hybrid_mgap_clean": _metrics_dict(cal_SE(h_te, v_hyb_c, noise), opt_te, los_te, 0.0),
        "hybrid_mgap_gpsaug": _metrics_dict(cal_SE(h_te, v_hyb_aug_c, noise), opt_te, los_te, 0.0),
        "always_pilot_rp50": _metrics_dict(se_rp50, opt_te, los_te, ov50),
        "always_pilot_rp100": _metrics_dict(se_rp100, opt_te, los_te, ov100),
    }

    # Noisy GPS (sigma = 2.0 m, averaged over 3 seeds)
    se_lists = {k: [] for k in ["gbm_3d", "fourier_rm_clean", "fourier_rm_gpsaug", "hybrid_mgap_clean", "hybrid_mgap_gpsaug"]}
    for s in GPS_NOISE_SEEDS:
        rng = np.random.default_rng(100 + s)
        xy_noisy = xy_te + rng.normal(0.0, GPS_SIGMA_M / np.sqrt(2.0), xy_te.shape)
        xn_noisy = ((xy_noisy - bounds[0]) / (bounds[1] - bounds[0])).astype(np.float32)
        gl_noisy = los_with_terrain(bs_xyz, xy_noisy, surface, ground, origin).astype(bool)
        v_g = gbm_3d_upa_beams(xy_noisy, ground, origin, bs_xyz, ant_norm_pos)
        v_rc = _predict_beams(rm_clean, xn_noisy)
        v_ra = _predict_beams(rm_aug, xn_noisy)
        v_hc = np.where(gl_noisy[:, None, None, None], v_g, v_rc)
        v_ha = np.where(gl_noisy[:, None, None, None], v_g, v_ra)
        se_lists["gbm_3d"].append(cal_SE(h_te, v_g, noise))
        se_lists["fourier_rm_clean"].append(cal_SE(h_te, v_rc, noise))
        se_lists["fourier_rm_gpsaug"].append(cal_SE(h_te, v_ra, noise))
        se_lists["hybrid_mgap_clean"].append(cal_SE(h_te, v_hc, noise))
        se_lists["hybrid_mgap_gpsaug"].append(cal_SE(h_te, v_ha, noise))

    noisy_res = {
        "oracle_se": round(float(opt_te.mean()), 4),
        **{k: _metrics_dict(np.mean(v, axis=0), opt_te, los_te, 0.0) for k, v in se_lists.items()},
        "always_pilot_rp50": _metrics_dict(se_rp50, opt_te, los_te, ov50),
        "always_pilot_rp100": _metrics_dict(se_rp100, opt_te, los_te, ov100),
    }

    res = dict(
        array_tag=tag,
        num_rows=num_rows,
        num_cols=num_cols,
        nt=nt,
        gbm_train_los_sanity_pct=round(gbm_tr_los_pct, 2),
        pilot_overhead_rp50_pct=round(100.0 * ov50, 2),
        pilot_overhead_rp100_pct=round(100.0 * ov100, 2),
        clean_gps=clean_res,
        noisy_gps_2m=noisy_res,
    )
    (arr_dir / "eval_results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(
        f"[eval {tag}] Clean Hybrid={clean_res['hybrid_mgap_clean']['net_pct_all']:.2f}% | "
        f"2m-GPS Hybrid(Aug)={noisy_res['hybrid_mgap_gpsaug']['net_pct_all']:.2f}% | "
        f"RP50 net={clean_res['always_pilot_rp50']['net_pct_all']:.2f}% | "
        f"RP100 net={clean_res['always_pilot_rp100']['net_pct_all']:.2f}%",
        flush=True,
    )
    return res


def plot_scaling(summary: dict):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    entries = sorted(summary["arrays"].values(), key=lambda d: d["nt"])
    nts = [e["nt"] for e in entries]
    x = np.arange(len(nts))
    labels = [f"{e['array_tag']}\n({e['nt']} ant)" for e in entries]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    panels = [
        ("clean_gps", "Clean GPS (0 m) — 28 GHz FR2 SF", "hybrid_mgap_clean"),
        ("noisy_gps_2m", "Realistic GPS Noise (σ = 2 m) — 28 GHz FR2 SF", "hybrid_mgap_gpsaug"),
    ]
    for ax, (key, title, hyb_key) in zip(axes, panels):
        hyb = [e[key][hyb_key]["net_pct_all"] for e in entries]
        rm = [e[key]["fourier_rm_clean" if key == "clean_gps" else "fourier_rm_gpsaug"]["net_pct_all"] for e in entries]
        rp50 = [e[key]["always_pilot_rp50"]["net_pct_all"] for e in entries]
        rp100 = [e[key]["always_pilot_rp100"]["net_pct_all"] for e in entries]
        gbm = [e[key]["gbm_3d"]["net_pct_all"] for e in entries]

        ax.plot(x, hyb, "o-", color="#059669", lw=2.6, ms=8, label="0%-Pilot Hybrid MGAP")
        ax.plot(x, rm, "s--", color="#2563eb", lw=1.8, ms=6, label="0%-Pilot Fourier RM")
        ax.plot(x, rp50, "^-", color="#d97706", lw=2.2, ms=7, label="Always-Pilot RP 50% (net)")
        ax.plot(x, rp100, "v-", color="#dc2626", lw=2.2, ms=7, label="Always-Pilot RP 100% (net)")
        ax.plot(x, gbm, "d:", color="#64748b", lw=1.6, ms=5, label="3D UPA GBM")

        for xi, yh, yr in zip(x, hyb, rp100):
            gap = yh - yr
            ax.annotate(
                f"{gap:+.1f} pp",
                xy=(xi, yh),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                fontweight="bold",
                color="#047857",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.set_ylim(45, 102)

    axes[0].set_ylabel("Net Spectral Efficiency (% of Oracle)", fontsize=10.5)
    axes[1].legend(loc="lower left", fontsize=8.5, framealpha=0.92)
    fig.suptitle("6G Massive 2D UPA Scaling at 28 GHz FR2 — Pilot Overhead Wall vs 0%-Pilot MGAP", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig_path = OUT / "upa_scaling_28ghz.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)
    print(f"Saved scaling plot to {fig_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="28 GHz 2D UPA antenna scaling study (32/64/128 antennas).")
    parser.add_argument("--arrays", nargs="+", default=DEFAULT_ARRAYS, help="UPA specs RxC (default: 4x8 8x8 8x16)")
    parser.add_argument("--stage", choices=["all", "trace", "train", "plot"], default="all")
    parser.add_argument("--force-trace", action="store_true", help="Re-run Sionna ray tracing even if CSI_raw.npy exists")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    specs = [parse_array_spec(s) for s in args.arrays]

    if args.stage in ("all", "trace"):
        for r, c in specs:
            _trace_upa_static(r, c, force=args.force_trace)

    summary_path = OUT / "summary.json"
    if args.stage in ("all", "train"):
        heights, origin, ground = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)
        arrays_out = {}
        for r, c in specs:
            res = train_and_eval_array(r, c, heights, origin, ground)
            arrays_out[res["array_tag"]] = res
        summary = dict(frequency_hz=FREQ_HZ, gps_sigma_m=GPS_SIGMA_M, arrays=arrays_out)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Wrote combined summary to {summary_path}", flush=True)

    if args.stage in ("all", "train", "plot"):
        summary = json.loads(summary_path.read_text())
        plot_scaling(summary)


if __name__ == "__main__":
    main()
