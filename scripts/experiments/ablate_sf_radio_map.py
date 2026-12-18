"""Step 1 SF RM ablation: isolate architecture, Fourier encoding, observation noise, and SNR-balanced training.

Reuses the frozen static SF dataset (1,000/200/300 split, seed 1) and the saved
SF mobility channels (road-speed 500 ms and speed sweep 5/15/30 m) with zero new
Sionna ray tracing. All models are evaluated on identical held-out channels and
the exact same physical receiver noise floor.
"""
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.radio_map import RadioMapNet
from utils.metrics import SELoss, add_fading, cal_SE, cal_opt_SE, normalise_V
from utils.sf_explorer_data import frame, write_bundle

STATIC = ROOT / "outputs/static/sf_r200_seed1_n1000"
IDEAL = ROOT / "outputs/mobility/sf_ideal_r200_seed1"
SPEED = ROOT / "outputs/mobility/sf_speed_sweep_seed1"
OUT = ROOT / "outputs/static/sf_rm_ablation_seed1"


class WiderRadioMapNet(nn.Module):
    """Wider coordinate MLP removing the 16-unit first-layer bottleneck."""

    def __init__(self, Nc=12, Nt=32, hidden1=128, hidden2=256):
        super().__init__()
        self.Nc = Nc
        self.Nt = Nt
        self.net = nn.Sequential(
            nn.Linear(2, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, Nc * Nt * 2),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x).view(-1, self.Nc, self.Nt, 2)
        return torch.complex(out[..., 0], out[..., 1]).unsqueeze(-1)


class FourierRadioMapNet(nn.Module):
    """Multi-scale axis-aligned Fourier positional encoding + MLP."""

    def __init__(self, Nc=12, Nt=32, num_freqs=6, hidden=256):
        super().__init__()
        self.Nc = Nc
        self.Nt = Nt
        freqs = (2.0 ** torch.arange(num_freqs, dtype=torch.float32)) * np.pi
        self.register_buffer("freqs", freqs)
        in_dim = 2 + 4 * num_freqs
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, Nc * Nt * 2),
            nn.Tanh(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x is normalised to [0, 1]^2 -> shape (N, 2)
        proj = x.unsqueeze(-1) * self.freqs  # (N, 2, L)
        proj = proj.reshape(x.shape[0], -1)  # (N, 2*L)
        return torch.cat([x, torch.sin(proj), torch.cos(proj)], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(self.encode(x)).view(-1, self.Nc, self.Nt, 2)
        return torch.complex(out[..., 0], out[..., 1]).unsqueeze(-1)


class BalancedSELoss(nn.Module):
    """Per-user power-normalised SE loss for training only.

    Normalises each training user's channel by its own RMS per-element amplitude
    so LoS and weak NLoS users contribute equal gradient weight at a shared
    reference SNR (15 dB). Evaluation always uses the true physical noise floor.
    """

    def __init__(self, ref_snr_db=15.0):
        super().__init__()
        self.ref_noise = 1.0 / (10.0 ** (ref_snr_db / 10.0))

    def forward(self, h: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        eps = 1e-12
        v_norm = torch.linalg.norm(v, dim=2, keepdim=True)
        v_unit = v / (v_norm + eps)
        # Per-user RMS amplitude across subcarriers and antennas
        h_rms = torch.sqrt(torch.mean(torch.abs(h) ** 2, dim=(1, 2, 3), keepdim=True) + eps)
        h_unit = h / h_rms
        hv = torch.matmul(h_unit, v_unit).squeeze(-1).squeeze(-1)
        snr = (torch.abs(hv) ** 2) / self.ref_noise
        return -torch.mean(torch.log2(1.0 + snr))


def train_variant(
    model,
    x_tr,
    y_tr,
    x_va,
    y_va,
    noise,
    balanced_loss=False,
    epochs=1000,
    batch_size=128,
    lr=1e-3,
    save_path=None,
):
    train_criterion = BalancedSELoss(15.0) if balanced_loss else SELoss(noise)
    val_criterion = SELoss(noise)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="min", factor=0.1, patience=50, min_lr=1e-6
    )

    x_tr_t = torch.as_tensor(x_tr, dtype=torch.float32)
    y_tr_t = torch.as_tensor(y_tr, dtype=torch.complex64)
    x_va_t = torch.as_tensor(x_va, dtype=torch.float32)
    y_va_t = torch.as_tensor(y_va, dtype=torch.complex64)

    loader = DataLoader(TensorDataset(x_tr_t, y_tr_t), batch_size=batch_size, shuffle=True)
    best_val = float("inf")
    best_epoch = 0
    best_state = None
    history = {"train_loss": [], "val_loss": []}

    t0 = perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for bx, by in loader:
            optimiser.zero_grad()
            loss = train_criterion(by, model(bx))
            loss.backward()
            optimiser.step()
            total += loss.item() * bx.size(0)
        train_loss = total / len(x_tr_t)

        model.eval()
        with torch.no_grad():
            val_loss = val_criterion(y_va_t, model(x_va_t)).item()

        scheduler.step(val_loss)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed = perf_counter() - t0
    model.load_state_dict(best_state)
    if save_path is not None:
        torch.save(best_state, save_path)
    return model, history, best_epoch, elapsed


def evaluate_static(model, x_te, h_te, los_te, noise):
    model.eval()
    with torch.no_grad():
        beams = normalise_V(model(torch.from_numpy(x_te)).numpy())
    rates = cal_SE(h_te, beams, noise)
    opt = cal_opt_SE(h_te, noise)
    assert np.isfinite(rates).all() and (rates <= opt + 1e-4).all()

    h_c128 = h_te.astype(np.complex128)
    actual_pow = np.abs(np.matmul(h_c128, beams.astype(np.complex128))[:, :, 0, 0]) ** 2
    opt_pow = np.sum(np.abs(h_c128[:, :, 0, :]) ** 2, axis=-1)
    capture = actual_pow / np.maximum(opt_pow, 1e-30)
    assert np.isfinite(capture).all() and capture.min() >= 0 and capture.max() < 1.0 + 1e-5

    out = {}
    for name, mask in [("overall", np.ones(len(los_te), bool)), ("LoS", los_te), ("NLoS", ~los_te)]:
        out[name] = dict(
            n=int(mask.sum()),
            rm_mean_bps_hz=float(rates[mask].mean()),
            opt_mean_bps_hz=float(opt[mask].mean()),
            rate_percent=float(100.0 * rates[mask].mean() / opt[mask].mean()),
            capture_mean_percent=float(100.0 * capture[mask].mean()),
            capture_median_percent=float(100.0 * np.median(capture[mask].mean(axis=1))),
        )
    return out, rates, opt


def evaluate_road_speed(model, bounds, scale, noise):
    with np.load(IDEAL / "positions.npz") as d:
        p = {k: d[k] for k in d.files}
    with np.load(IDEAL / "channels.npz") as d:
        raw = d["csi"]
        los = d["los"]
    h = add_fading((raw / scale).astype(np.complex64), 0.1, seed=1)
    x = ((p["xyz"][:, :2] - bounds[0]) / (bounds[1] - bounds[0])).astype(np.float32)
    model.eval()
    with torch.no_grad():
        beams = normalise_V(model(torch.from_numpy(x)).numpy())

    m = p["mapping"]
    j = len(p["ages_s"]) - 1  # 500 ms
    v0 = beams[m[:, 0]]
    v1 = beams[m[:, j + 1]]
    target = h[m[:, j + 1]]
    stale = cal_SE(target, v0, noise)
    pred = cal_SE(target, v1, noise)
    opt = cal_opt_SE(target, noise)
    overlap = np.mean(np.abs(np.sum(v0[:, :, :, 0].conj() * v1[:, :, :, 0], axis=-1)) ** 2, axis=-1)
    later_los = los[m[:, j + 1]]
    turn = p["turn"][:, j]

    res = dict(age_ms=float(p["ages_s"][j] * 1000.0))
    for name, mask in [
        ("all", np.ones(len(later_los), bool)),
        ("LoS", later_los),
        ("NLoS", ~later_los),
        ("turn", turn),
    ]:
        s_pct = float(100.0 * stale[mask].mean() / opt[mask].mean())
        p_pct = float(100.0 * pred[mask].mean() / opt[mask].mean())
        res[name] = dict(
            n=int(mask.sum()),
            stale_percent=s_pct,
            predicted_percent=p_pct,
            gain_pp=p_pct - s_pct,
            median_overlap=float(np.median(overlap[mask])),
        )
    return res


def evaluate_speed_sweep(model, bounds, scale, noise):
    with np.load(SPEED / "positions.npz") as d:
        p = {k: d[k] for k in d.files}
    with np.load(SPEED / "channels.npz") as d:
        raw = d["csi"]
        los = d["los"]
    h = add_fading((raw / scale).astype(np.complex64), 0.1, seed=1)
    x = ((p["xyz"][:, :2] - bounds[0]) / (bounds[1] - bounds[0])).astype(np.float32)
    model.eval()
    with torch.no_grad():
        beams = normalise_V(model(torch.from_numpy(x)).numpy())

    valid = p["valid"]
    m = p["mapping"]
    distances = p["distances_m"]
    bs_xy = np.array([322.0, -257.0])
    start_dist_bs = np.linalg.norm(p["xyz"][m[:, 0], :2] - bs_xy, axis=-1)

    rows = {}
    for target_d in [5.0, 15.0, 30.0]:
        j = int(np.flatnonzero(np.isclose(distances, target_d))[0])
        keep = valid[:, j]
        idx = m[keep, j + 1]
        v0 = beams[m[keep, 0]]
        v1 = beams[idx]
        target = h[idx]
        stale = cal_SE(target, v0, noise)
        pred = cal_SE(target, v1, noise)
        opt = cal_opt_SE(target, noise)
        overlap = np.mean(np.abs(np.sum(v0[:, :, :, 0].conj() * v1[:, :, :, 0], axis=-1)) ** 2, axis=-1)
        later_los = los[idx]
        turn = p["turn"][keep, j]
        near_bs = start_dist_bs[keep] < 100.0

        d_res = {}
        for name, mask in [
            ("all", np.ones(keep.sum(), bool)),
            ("LoS", later_los),
            ("NLoS", ~later_los),
            ("turn", turn),
            ("near_bs_lt100m", near_bs),
            ("far_bs_ge100m", ~near_bs),
        ]:
            if not mask.any():
                continue
            s_pct = float(100.0 * stale[mask].mean() / opt[mask].mean())
            p_pct = float(100.0 * pred[mask].mean() / opt[mask].mean())
            d_res[name] = dict(
                n=int(mask.sum()),
                stale_percent=s_pct,
                predicted_percent=p_pct,
                gain_pp=p_pct - s_pct,
                median_overlap=float(np.median(overlap[mask])),
            )
        rows[f"{int(target_d)}m"] = d_res
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    cal = json.loads((STATIC / "calibration.json").read_text())
    scale = cal["channel_scale_train_max_abs"]
    bounds = np.array(cal["location_bounds_train"])
    noise = cal["noise_power"]

    with np.load(STATIC / "positions.npz") as d:
        xy = d["xyz"][:, :2]
        split = d["split"]
    tr = split == "train"
    va = split == "validation"
    te = split == "test"

    raw = np.load(STATIC / "CSI_raw.npy")
    los = np.load(STATIC / "LoS.npy")
    channels = add_fading((raw / scale).astype(np.complex64), 0.1, seed=1)
    assert np.isclose(noise, np.mean(np.abs(channels[tr].astype(np.complex128)) ** 2) / 10 ** 1.5)

    x = ((xy - bounds[0]) / (bounds[1] - bounds[0])).astype(np.float32)
    rng = np.random.default_rng(2)
    noisy = (
        channels
        + np.sqrt(noise / 2.0)
        * (rng.standard_normal(channels.shape) + 1j * rng.standard_normal(channels.shape))
    ).astype(np.complex64)

    variants = [
        ("baseline", "Baseline RM (2-16-128, noisy)", lambda: RadioMapNet(12, 32), True, False),
        ("clean_obs", "RM (2-16-128, clean)", lambda: RadioMapNet(12, 32), False, False),
        ("balanced_loss", "RM (2-16-128, clean + bal-SNR)", lambda: RadioMapNet(12, 32), False, True),
        ("wider_mlp", "Wider MLP (2-128-256, clean)", lambda: WiderRadioMapNet(12, 32), False, False),
        ("fourier_noisy", "Fourier MLP (noisy)", lambda: FourierRadioMapNet(12, 32), True, False),
        ("fourier_clean", "Fourier MLP (clean)", lambda: FourierRadioMapNet(12, 32), False, False),
        ("fourier_balanced", "Fourier MLP (clean + bal-SNR)", lambda: FourierRadioMapNet(12, 32), False, True),
    ]

    summary = dict(
        purpose="Step 1 SF RM ablation: isolate architecture width, Fourier encoding, training observation noise, and per-user SNR-balanced training loss",
        fixed=dict(
            source=str(STATIC.relative_to(ROOT)),
            seed=1,
            epochs=1000,
            batch_size=128,
            lr=1e-3,
            n_train=int(tr.sum()),
            n_validation=int(va.sum()),
            n_test=int(te.sum()),
            noise_power=noise,
            fading_ratio=0.1,
            exact_locations=True,
            evaluation_note="All variants scored on identical held-out test channels and the exact same physical receiver noise floor.",
        ),
        source_sha256={
            name: hashlib.sha256((STATIC / name).read_bytes()).hexdigest()
            for name in ["positions.npz", "CSI_raw.npy", "LoS.npy", "RM_best.pth", "calibration.json"]
        },
        variants={},
    )

    static_rates_by_variant = {}
    opt_static = None

    for key, label, factory, use_noisy, use_balanced in variants:
        torch.manual_seed(1)
        np.random.seed(1)
        model = factory()
        n_params = sum(p.numel() for p in model.parameters())
        y_obs = noisy if use_noisy else channels
        ckpt = OUT / f"{key}.pth"
        print(f"\n=== Training {key} ({label}, {n_params:,} params) ===", flush=True)
        model, history, best_epoch, train_s = train_variant(
            model,
            x[tr],
            y_obs[tr],
            x[va],
            y_obs[va],
            noise=noise,
            balanced_loss=use_balanced,
            epochs=1000,
            batch_size=128,
            lr=1e-3,
            save_path=ckpt,
        )

        if key == "baseline":
            saved = torch.load(STATIC / "RM_best.pth", map_location="cpu", weights_only=True)
            maxdiff = max(float((v - saved[k]).abs().max()) for k, v in model.state_dict().items())
            assert maxdiff < 1e-6, f"Baseline replay drifted: {maxdiff}"
            print(f"  Verified exact baseline replay (max weight diff = {maxdiff:.2e})", flush=True)

        static_res, rates_te, opt_te = evaluate_static(model, x[te], channels[te], los[te], noise)
        road_res = evaluate_road_speed(model, bounds, scale, noise)
        speed_res = evaluate_speed_sweep(model, bounds, scale, noise)

        static_rates_by_variant[label] = rates_te
        opt_static = opt_te

        summary["variants"][key] = dict(
            label=label,
            params=n_params,
            noisy_train_obs=use_noisy,
            balanced_snr_loss=use_balanced,
            best_epoch=best_epoch,
            train_s=round(train_s, 2),
            static=static_res,
            road_500ms=road_res,
            speed_sweep=speed_res,
        )
        print(
            f"  Static: all={static_res['overall']['rate_percent']:.2f}% "
            f"LoS={static_res['LoS']['rate_percent']:.2f}% "
            f"NLoS={static_res['NLoS']['rate_percent']:.2f}% | "
            f"500ms gain={road_res['all']['gain_pp']:+.2f}pp (ov={road_res['all']['median_overlap']:.3f}) | "
            f"30m gain={speed_res['30m']['all']['gain_pp']:+.2f}pp (ov={speed_res['30m']['all']['median_overlap']:.3f}) "
            f"[{train_s:.1f}s]",
            flush=True,
        )

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(
        OUT / "static_evaluation.npz",
        source_index=np.flatnonzero(te),
        los=los[te],
        optimal_se=opt_static,
        **{k: static_rates_by_variant[v["label"]] for k, v in summary["variants"].items()},
    )

    # Export explorer bundle comparing the static test rates across all variants
    test_indices = np.flatnonzero(te)
    frames = []
    for j, idx in enumerate(test_indices):
        pt = xy[idx]
        f = frame(
            idx,
            None,
            0.0,
            0.0,
            pt,
            pt,
            {lbl: static_rates_by_variant[lbl][j] for lbl in static_rates_by_variant},
            opt_static[j],
            los[idx],
        )
        f["positions"] = {}
        frames.append(f)
    write_bundle(
        OUT,
        "SF RM ablation (static)",
        frames,
        "Oracle (perfect current CSI)",
        "Step 1 ablation on the frozen 1,000/200/300 SF split (seed 1). Identical held-out channels, fading 0.1, and physical receiver noise floor across all variants.",
        bundle_id="static/sf_rm_ablation_seed1",
    )

    # Plot summary figure
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [v[0] for v in variants]
    short_labels = [
        "Base\n(noisy)",
        "Base\n(clean)",
        "Base\n(bal-SNR)",
        "Wider\n(clean)",
        "Fourier\n(noisy)",
        "Fourier\n(clean)",
        "Fourier\n(bal-SNR)",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), constrained_layout=True)
    x_pos = np.arange(len(keys))
    w = 0.27

    axes[0].bar(x_pos - w, [summary["variants"][k]["static"]["overall"]["rate_percent"] for k in keys], w, label="Overall")
    axes[0].bar(x_pos, [summary["variants"][k]["static"]["LoS"]["rate_percent"] for k in keys], w, label="LoS")
    axes[0].bar(x_pos + w, [summary["variants"][k]["static"]["NLoS"]["rate_percent"] for k in keys], w, label="NLoS")
    axes[0].set(xticks=x_pos, xticklabels=short_labels, ylabel="RM / optimal mean rate (%)", ylim=(0, 100), title="Static held-out SF (n=300)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    for d_key, marker in [("5m", "o"), ("15m", "s"), ("30m", "^")]:
        axes[1].plot(
            x_pos,
            [summary["variants"][k]["speed_sweep"][d_key]["all"]["gain_pp"] for k in keys],
            marker=marker,
            label=f"{d_key} moved",
        )
    axes[1].set(xticks=x_pos, xticklabels=short_labels, ylabel="Predicted minus stale (pp)", title="Mobility gain (speed sweep)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    for d_key, marker in [("5m", "o"), ("15m", "s"), ("30m", "^")]:
        axes[2].plot(
            x_pos,
            [summary["variants"][k]["speed_sweep"][d_key]["all"]["median_overlap"] for k in keys],
            marker=marker,
            label=f"{d_key} moved",
        )
    axes[2].set(xticks=x_pos, xticklabels=short_labels, ylabel="Median old/new beam overlap", ylim=(0, 1.02), title="Map spatial responsiveness")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.suptitle("Step 1 SF RadioMapNet ablation (same split, same test channels, same physical noise)")
    fig.savefig(OUT / "ablation_comparison.png", dpi=160)
    plt.close(fig)
    print(f"\nSaved ablation artifacts to {OUT}", flush=True)


if __name__ == "__main__":
    main()
