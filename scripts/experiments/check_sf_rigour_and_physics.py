"""Tier-1 Rigour & Physics Check: 5-seed robustness, held-out streets, and physics-informed Fourier RM.

Zero new Sionna ray tracing — reuses the 1,500 traced SF road positions in
outputs/static/sf_r200_seed1_n1000/. Compares four models:
  1. baseline        : Yang RadioMapNet (2-16-128-768, noisy obs)
  2. wider_mlp       : WiderRadioMapNet (2-128-256-768, clean obs)
  3. fourier_clean   : FourierRadioMapNet (6-octave Fourier, clean obs)
  4. fourier_physics : FourierRadioMapNet + 4 physics/geometry inputs
                       (dist_to_BS/200, sin(bearing), cos(bearing), geometric_LoS)
                       computed purely from the 3D building raster (zero CSI leakage).

Runs:
  - Test A (Multi-seed, 5 seeds): 5 independent 1,000/200/300 splits with
    training-only scale/bounds/noise calibration per seed -> mean +/- std.
  - Test B (Held-out streets): groups all 1,500 points by nearest OSM street
    name, holds out entire unseen streets (~250-350 points) from training and
    validation, and tests true spatial extrapolation to unseen streets.

Saves results and plots directly in outputs/static/sf_rigour_physics/.
"""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.radio_map import RadioMapNet
from scripts.checks.compare_sionna_scenes import rasterise_by_mesh, scene_xml
from scripts.checks.los_ring_maps import los_with_terrain
from scripts.checks.sf_road_trajectories import SCENE_DIR, build_graph
from scripts.experiments.ablate_sf_radio_map import (
    FourierRadioMapNet,
    WiderRadioMapNet,
    evaluate_static,
    train_variant,
)
from utils.metrics import add_fading

STATIC = ROOT / "outputs/static/sf_r200_seed1_n1000"
OUT = ROOT / "outputs/static/sf_rigour_physics"
BS_XY = np.array([322.0, -257.0])
SEEDS = [1, 2, 3, 4, 5]


class PhysicsFourierRadioMapNet(nn.Module):
    """6-octave Fourier encoding of (x, y) concatenated with 4 3D-geometry features."""

    def __init__(self, Nc=12, Nt=32, num_freqs=6, hidden=256):
        super().__init__()
        self.Nc = Nc
        self.Nt = Nt
        freqs = (2.0 ** torch.arange(num_freqs, dtype=torch.float32)) * np.pi
        self.register_buffer("freqs", freqs)
        in_dim = 2 + 4 * num_freqs + 4  # xy + Fourier(xy) + (dist, sin_b, cos_b, geom_los)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, Nc * Nt * 2),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xy = x[:, :2]
        phys = x[:, 2:]
        proj = (xy.unsqueeze(-1) * self.freqs).reshape(xy.shape[0], -1)
        enc = torch.cat([xy, torch.sin(proj), torch.cos(proj), phys], dim=-1)
        out = self.net(enc).view(-1, self.Nc, self.Nt, 2)
        return torch.complex(out[..., 0], out[..., 1]).unsqueeze(-1)


def compute_physics_features(xy, bs_xyz):
    """Compute (dist/200, sin(bearing), cos(bearing), geometric_LoS) purely from 3D mesh."""
    heights, origin, ground = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)
    geom_los = los_with_terrain(bs_xyz, xy, ground + heights, ground, origin).astype(np.float32)
    rel = xy - bs_xyz[:2][None, :]
    dist = np.linalg.norm(rel, axis=-1)
    bearing = np.arctan2(rel[:, 1], rel[:, 0])
    return np.column_stack([
        (dist / 200.0).astype(np.float32),
        np.sin(bearing).astype(np.float32),
        np.cos(bearing).astype(np.float32),
        geom_los,
    ])


def assign_street_names(xy):
    """Map each 2D road position to its nearest named OSM street."""
    nodes, edges, ways = build_graph(SCENE_DIR / "sf_osm_roads.geojson", SCENE_DIR / "sf_osm_roads_overlay.json")
    seg_pts, seg_names = [], []
    for a, links in edges.items():
        for b, w_idx in links:
            name = ways[w_idx].get("name") or f"unnamed_way_{w_idx}"
            seg_pts.append(0.5 * (nodes[a] + nodes[b]))
            seg_names.append(name)
    tree = cKDTree(np.asarray(seg_pts, dtype=float))
    _, idx = tree.query(xy)
    return np.array([seg_names[i] for i in idx], dtype=object)


def run_split(xy, phys_feats, raw_csi, los, tr_mask, va_mask, te_mask, seed, epochs=1000):
    """Fit training-only calibration on tr_mask, train all 4 models, evaluate on te_mask."""
    scale = float(np.abs(raw_csi[tr_mask]).max())
    channels = add_fading((raw_csi / scale).astype(np.complex64), 0.1, seed=seed)
    noise = float(np.mean(np.abs(channels[tr_mask].astype(np.complex128)) ** 2) / (10.0 ** 1.5))
    bounds = np.stack([xy[tr_mask].min(0), xy[tr_mask].max(0)])
    x_xy = ((xy - bounds[0]) / (bounds[1] - bounds[0])).astype(np.float32)
    x_phys = np.concatenate([x_xy, phys_feats], axis=-1).astype(np.float32)

    rng = np.random.default_rng(100 + seed)
    noisy_obs = (
        channels
        + np.sqrt(noise / 2.0)
        * (rng.standard_normal(channels.shape) + 1j * rng.standard_normal(channels.shape))
    ).astype(np.complex64)

    specs = [
        ("baseline", lambda: RadioMapNet(12, 32), x_xy, noisy_obs),
        ("wider_mlp", lambda: WiderRadioMapNet(12, 32), x_xy, channels),
        ("fourier_clean", lambda: FourierRadioMapNet(12, 32), x_xy, channels),
        ("fourier_physics", lambda: PhysicsFourierRadioMapNet(12, 32), x_phys, channels),
    ]

    out = {}
    for key, factory, feats, y_obs in specs:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = factory()
        model, _, best_ep, tr_s = train_variant(
            model,
            feats[tr_mask],
            y_obs[tr_mask],
            feats[va_mask],
            y_obs[va_mask],
            noise=noise,
            balanced_loss=False,
            epochs=epochs,
            batch_size=128,
            lr=1e-3,
            save_path=None,
        )
        res, _, _ = evaluate_static(model, feats[te_mask], channels[te_mask], los[te_mask], noise)
        out[key] = dict(best_epoch=best_ep, train_s=round(tr_s, 2), static=res)
    return out


def plot_results(multi_summary, heldout_res, heldout_streets):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [
        ("baseline", "Baseline RM\n(noisy)"),
        ("wider_mlp", "Wider MLP\n(clean)"),
        ("fourier_clean", "Fourier MLP\n(clean)"),
        ("fourier_physics", "Fourier + Physics\n(clean)"),
    ]
    x = np.arange(len(models))
    w = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), constrained_layout=True)

    # Panel A: 5-seed mean +/- std (same-road splits)
    ax = axes[0]
    for shift, grp, lbl in [(-w, "overall", "Overall"), (0.0, "LoS", "LoS"), (w, "NLoS", "NLoS")]:
        means = [multi_summary[m][grp]["mean"] for m, _ in models]
        stds = [multi_summary[m][grp]["std"] for m, _ in models]
        ax.bar(x + shift, means, width=w, yerr=stds, capsize=3.5, label=lbl)
    ax.set(xticks=x, xticklabels=[lbl for _, lbl in models], ylabel="RM / Perfect-CSI (%)", ylim=(0, 100),
           title="Test A: 5-Seed Robustness (mean ± std, same-road splits)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Held-out unseen streets (spatial extrapolation)
    ax = axes[1]
    for shift, grp, lbl in [(-w, "overall", "Overall"), (0.0, "LoS", "LoS"), (w, "NLoS", "NLoS")]:
        vals = [heldout_res[m]["static"][grp]["rate_percent"] for m, _ in models]
        ax.bar(x + shift, vals, width=w, label=lbl)
    st_str = ", ".join(heldout_streets)
    ax.set(xticks=x, xticklabels=[lbl for _, lbl in models], ylabel="RM / Perfect-CSI (%)", ylim=(0, 100),
           title=f"Test B: Held-Out Unseen Streets ({st_str})")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("SF Rigour & Physics Check: Multi-Seed Generalisation & Unseen-Street Extrapolation")
    fig.savefig(OUT / "rigour_comparison.png", dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    t0 = perf_counter()

    with np.load(STATIC / "positions.npz") as p:
        xy = p["xyz"][:, :2]
        bs_xyz = p["bs_xyz"]
    raw_csi = np.load(STATIC / "CSI_raw.npy")
    los = np.load(STATIC / "LoS.npy")
    n_total = len(xy)

    print("Computing 3D physics/geometry features and OSM street labels...", flush=True)
    phys_feats = compute_physics_features(xy, bs_xyz)
    street_names = assign_street_names(xy)

    # ------------------------------------------------------------------
    # Test A: 5-seed multi-split robustness (1,000 train / 200 val / 300 test)
    # ------------------------------------------------------------------
    print("\n=== Test A: 5-seed multi-split robustness ===", flush=True)
    multi_runs = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed * 17)
        perm = rng.permutation(n_total)
        tr_m = np.zeros(n_total, dtype=bool); tr_m[perm[:1000]] = True
        va_m = np.zeros(n_total, dtype=bool); va_m[perm[1000:1200]] = True
        te_m = np.zeros(n_total, dtype=bool); te_m[perm[1200:]] = True
        run = run_split(xy, phys_feats, raw_csi, los, tr_m, va_m, te_m, seed=seed, epochs=1000)
        multi_runs[f"seed_{seed}"] = run
        print(
            f"  Seed {seed} | Base={run['baseline']['static']['overall']['rate_percent']:.2f}% "
            f"(NLoS {run['baseline']['static']['NLoS']['rate_percent']:.2f}%) | "
            f"Wider={run['wider_mlp']['static']['overall']['rate_percent']:.2f}% "
            f"(NLoS {run['wider_mlp']['static']['NLoS']['rate_percent']:.2f}%) | "
            f"Fourier={run['fourier_clean']['static']['overall']['rate_percent']:.2f}% "
            f"(NLoS {run['fourier_clean']['static']['NLoS']['rate_percent']:.2f}%) | "
            f"Physics={run['fourier_physics']['static']['overall']['rate_percent']:.2f}% "
            f"(NLoS {run['fourier_physics']['static']['NLoS']['rate_percent']:.2f}%)",
            flush=True,
        )

    multi_summary = {}
    for mkey in ["baseline", "wider_mlp", "fourier_clean", "fourier_physics"]:
        multi_summary[mkey] = {}
        for grp in ["overall", "LoS", "NLoS"]:
            vals = [multi_runs[f"seed_{s}"][mkey]["static"][grp]["rate_percent"] for s in SEEDS]
            multi_summary[mkey][grp] = dict(mean=float(np.mean(vals)), std=float(np.std(vals)))

    # ------------------------------------------------------------------
    # Test B: Held-out unseen streets (entire named streets excluded from train/val)
    # ------------------------------------------------------------------
    print("\n=== Test B: Held-out unseen streets ===", flush=True)
    unique_names, counts = np.unique(street_names, return_counts=True)
    # Pick named streets with 40..150 points that together give ~250-300 test points with both LoS & NLoS
    order = np.argsort(-counts)
    heldout_streets = []
    te_mask = np.zeros(n_total, dtype=bool)
    for idx in order:
        name = str(unique_names[idx])
        cnt = int(counts[idx])
        if name.startswith("unnamed_") or cnt > 160 or cnt < 45:
            continue
        m_st = street_names == name
        # Require the street to contain at least some LoS and NLoS points
        if los[m_st].sum() >= 5 and (~los[m_st]).sum() >= 5:
            heldout_streets.append(name)
            te_mask |= m_st
            if te_mask.sum() >= 250:
                break
    rem = np.flatnonzero(~te_mask)
    rng_ho = np.random.default_rng(42)
    rem_perm = rng_ho.permutation(rem)
    n_va = min(200, len(rem_perm) // 6)
    va_mask = np.zeros(n_total, dtype=bool); va_mask[rem_perm[:n_va]] = True
    tr_mask = np.zeros(n_total, dtype=bool); tr_mask[rem_perm[n_va:]] = True

    min_dist_to_train = float(cKDTree(xy[tr_mask]).query(xy[te_mask])[0].min())
    median_dist_to_train = float(np.median(cKDTree(xy[tr_mask]).query(xy[te_mask])[0]))
    print(
        f"  Held-out streets: {heldout_streets} | n_test={te_mask.sum()} "
        f"(LoS={los[te_mask].sum()}, NLoS={(~los[te_mask]).sum()}) | "
        f"n_train={tr_mask.sum()}, n_val={va_mask.sum()} | "
        f"median dist to train={median_dist_to_train:.1f} m",
        flush=True,
    )
    heldout_res = run_split(xy, phys_feats, raw_csi, los, tr_mask, va_mask, te_mask, seed=1, epochs=1000)
    for mkey in ["baseline", "wider_mlp", "fourier_clean", "fourier_physics"]:
        r = heldout_res[mkey]["static"]
        print(
            f"  Held-out {mkey:16s} | All={r['overall']['rate_percent']:5.2f}% | "
            f"LoS={r['LoS']['rate_percent']:5.2f}% | NLoS={r['NLoS']['rate_percent']:5.2f}%",
            flush=True,
        )

    payload = dict(
        purpose="Tier-1 Rigour & Physics Check: 5-seed multi-split robustness, held-out unseen streets, and physics-informed Fourier RM",
        seeds=SEEDS,
        multi_seed_summary=multi_summary,
        multi_seed_runs=multi_runs,
        heldout_streets=dict(
            streets=heldout_streets,
            n_train=int(tr_mask.sum()),
            n_val=int(va_mask.sum()),
            n_test=int(te_mask.sum()),
            n_test_los=int(los[te_mask].sum()),
            n_test_nlos=int((~los[te_mask]).sum()),
            min_dist_to_train_m=min_dist_to_train,
            median_dist_to_train_m=median_dist_to_train,
            results=heldout_res,
        ),
        elapsed_s=round(perf_counter() - t0, 2),
    )
    (OUT / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    plot_results(multi_summary, heldout_res, heldout_streets)
    print(f"\nCompleted rigour & physics check in {payload['elapsed_s']:.1f}s. Saved to {OUT}", flush=True)


if __name__ == "__main__":
    main()
