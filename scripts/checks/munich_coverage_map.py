"""Sionna coverage (path gain / SNR) map of the Munich scene for one BS.

Answers "are NLoS streets still serviceable?" before building routes and a
training grid. Runs Sionna's RadioMapSolver on a 1.5 m-high plane over the
whole scene (single isotropic antennas), then reads the map at the OSM
surface-street samples used by munich_bs_search.py and splits them by
geometric LoS. Needs Metal, so run it in your own terminal:

    arch -arm64 .venv/bin/python scripts/checks/munich_coverage_map.py

SNR link budget (all settable): total BS power over the system bandwidth,
scaled to our 12 x 15 kHz band, minus thermal noise + noise figure. The
"+ array gain" column adds 10 log10(32) dB, the ideal gain of the 32-element
BS array with matched beamforming (the optimum the beam methods are scored
against). These absolute SNRs are not comparable with the Sydney noise
setting, which was a relative value on DeepMIMO channels.
"""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.checks.munich_bs_candidates import los_fraction_map, street_samples
from scripts.checks.munich_overlay import GROUND_MAX_M, UE_HEIGHT_M, to_index

SCENE_DIR = ROOT / "outputs/sionna/scene"
OUT_DIR = ROOT / "outputs/sionna/coverage"
GRID = json.loads((ROOT / "data/sydney/grid.json").read_text())
BANDWIDTH_HZ = int(GRID["n_subcarriers"]) * float(GRID["subcarrier_spacing_hz"])
N_TX_ANTENNAS = 32
SNR_THRESHOLDS_DB = (-5, 0, 5, 10, 20)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bs", type=float, nargs=3, default=[9.0, 206.0, 25.0], metavar=("X", "Y", "Z"),
                        help="BS position (local m); default = rooftop site next to search pick #3")
    parser.add_argument("--frequency-hz", type=float, default=3.5e9)
    parser.add_argument("--cell-m", type=float, default=2.0)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--samples-per-tx", type=int, default=10_000_000)
    parser.add_argument("--no-diffraction", action="store_true", help="Reflections only (faster, pessimistic NLoS)")
    parser.add_argument("--tx-power-dbm", type=float, default=46.0, help="Total BS power (3GPP UMa: 46 dBm)")
    parser.add_argument("--system-bandwidth-hz", type=float, default=20e6, help="Bandwidth the total power spans")
    parser.add_argument("--noise-figure-db", type=float, default=7.0)
    parser.add_argument("--roads", type=Path, default=SCENE_DIR / "munich_osm_roads.geojson")
    parser.add_argument("--transform", type=Path, default=SCENE_DIR / "munich_osm_roads_overlay.json")
    args = parser.parse_args()

    samples, heights, _, origin, _ = street_samples(args.roads, args.transform, 5.0)
    bs = np.asarray(args.bs, dtype=float)
    cx, cy = to_index(bs[:2], origin)
    if heights[cy, cx] >= bs[2]:
        raise SystemExit(f"BS at {bs[2]:g} m is inside a {heights[cy, cx]:.1f} m building")

    import sionna.rt as srt
    from sionna.rt import PlanarArray, RadioMapSolver, Transmitter, load_scene

    t0 = perf_counter()
    scene = load_scene(srt.scene.munich)
    scene.frequency = args.frequency_hz
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.add(Transmitter(name="bs", position=bs.tolist()))

    size = np.array([heights.shape[1], heights.shape[0]], dtype=float)      # raster covers the whole mesh
    centre = origin + size / 2
    diffraction = not args.no_diffraction
    radio_map = RadioMapSolver()(
        scene, center=[float(centre[0]), float(centre[1]), UE_HEIGHT_M], orientation=[0.0, 0.0, 0.0],
        size=[float(size[0]), float(size[1])], cell_size=[args.cell_m, args.cell_m],
        samples_per_tx=args.samples_per_tx, max_depth=args.max_depth, los=True, specular_reflection=True,
        diffuse_reflection=False, refraction=False, diffraction=diffraction, edge_diffraction=diffraction)
    gain = np.asarray(radio_map.path_gain)[0]                               # (cells_y, cells_x), linear
    centres = np.asarray(radio_map.cell_centers)[..., :2]                   # (cells_y, cells_x, 2)
    solve_s = perf_counter() - t0
    import mitsuba as mi
    print(f"Radio map {gain.shape} in {solve_s:.1f} s (Mitsuba variant {mi.variant()})")

    # Link budget for our 180 kHz band.
    power_dbm = args.tx_power_dbm - 10 * np.log10(args.system_bandwidth_hz / BANDWIDTH_HZ)
    noise_dbm = -174 + 10 * np.log10(BANDWIDTH_HZ) + args.noise_figure_db
    array_gain_db = 10 * np.log10(N_TX_ANTENNAS)

    def snr_db(g):
        return power_dbm + 10 * np.log10(np.maximum(g, 1e-30)) - noise_dbm

    # Read the map at each street sample (nearest cell) and split by geometric LoS.
    lower = centres[0, 0]
    ix = np.clip(np.round((samples[:, 0] - lower[0]) / args.cell_m).astype(int), 0, gain.shape[1] - 1)
    iy = np.clip(np.round((samples[:, 1] - lower[1]) / args.cell_m).astype(int), 0, gain.shape[0] - 1)
    street_gain = gain[iy, ix]
    street_snr = snr_db(street_gain)
    los = los_fraction_map(bs, samples, heights, origin, step_m=1.0)
    distance = np.linalg.norm(samples - bs[:2], axis=1)

    def stats(mask):
        snr = street_snr[mask]
        row = {"n": int(mask.sum()), "no_path_share": float(np.mean(street_gain[mask] <= 0)),
               "median_snr_db": float(np.median(snr)), "p10_snr_db": float(np.percentile(snr, 10))}
        for t in SNR_THRESHOLDS_DB:
            row[f"share_snr_ge_{t}dB"] = float(np.mean(snr >= t))
            row[f"share_snr_plus_array_ge_{t}dB"] = float(np.mean(snr + array_gain_db >= t))
        return row

    groups = {}
    for radius in (None, 300.0, 200.0):
        near = np.ones(len(samples), bool) if radius is None else distance <= radius
        tag = "all" if radius is None else f"within_{radius:g}m"
        for name, mask in (("all", near), ("LoS", near & los), ("NLoS", near & ~los)):
            if mask.any():
                groups[f"{tag}/{name}"] = stats(mask)
    for key, row in groups.items():
        print(f"{key:18s} n={row['n']:5d}  median SNR {row['median_snr_db']:6.1f} dB  p10 {row['p10_snr_db']:6.1f} dB  "
              f"no path {row['no_path_share']:5.1%}  >=0 dB {row['share_snr_ge_0dB']:5.1%} "
              f"(+array {row['share_snr_plus_array_ge_0dB']:5.1%})")

    # Figure: SNR map (buildings masked) and street SNR histograms.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / (f"munich_coverage_bs{bs[0]:g}_{bs[1]:g}_{bs[2]:g}" + ("" if diffraction else "_nodiff"))
    snr_map = snr_db(gain)
    cell_ix, cell_iy = to_index(centres.reshape(-1, 2), origin).T
    inside = (cell_ix >= 0) & (cell_iy >= 0) & (cell_ix < heights.shape[1]) & (cell_iy < heights.shape[0])
    building = np.zeros(len(cell_ix), bool)
    building[inside] = heights[cell_iy[inside], cell_ix[inside]] > GROUND_MAX_M
    snr_map = np.where(building.reshape(gain.shape) | (gain <= 0), np.nan, snr_map)
    extent = (centres[0, 0, 0] - args.cell_m / 2, centres[0, -1, 0] + args.cell_m / 2,
              centres[0, 0, 1] - args.cell_m / 2, centres[-1, 0, 1] + args.cell_m / 2)
    fig, (ax, hx) = plt.subplots(1, 2, figsize=(17, 7), constrained_layout=True, gridspec_kw={"width_ratios": [1.6, 1]})
    ax.set_facecolor("#9a9a9a")
    im = ax.imshow(snr_map, extent=extent, origin="lower", cmap="viridis", vmin=-10, vmax=40, interpolation="nearest")
    fig.colorbar(im, ax=ax, shrink=0.8, label="SNR, single antenna (dB)")
    ax.scatter(*bs[:2], marker="^", s=160, c="red", edgecolors="black", zorder=5)
    ax.add_patch(plt.Circle(bs[:2], 300, fill=False, ls="--", lw=0.8, color="white"))
    ax.set_aspect("equal")
    ax.set_title(f"Sionna Munich, BS ({bs[0]:g}, {bs[1]:g}, {bs[2]:g} m), {args.frequency_hz / 1e9:g} GHz, depth {args.max_depth}, "
                 f"{'diffraction on' if diffraction else 'no diffraction'}\ngrey = building or no path; dashed = 300 m", fontsize=10)
    bins = np.arange(-40, 61, 2.5)
    near = distance <= 300
    hx.hist(street_snr[near & los], bins=bins, alpha=0.7, label=f"LoS streets ≤ 300 m (n={int((near & los).sum())})")
    hx.hist(street_snr[near & ~los], bins=bins, alpha=0.7, label=f"NLoS streets ≤ 300 m (n={int((near & ~los).sum())})")
    hx.axvline(0, color="black", lw=0.8)
    hx.axvline(-array_gain_db, color="black", lw=0.8, ls="--", label=f"0 dB after +{array_gain_db:.0f} dB array gain")
    hx.set_xlabel("street SNR, single antenna (dB)")
    hx.set_ylabel("street samples")
    hx.legend(fontsize=8)
    fig.savefig(f"{stem}.png", dpi=130)
    plt.close(fig)

    summary = {
        "bs_xyz_m": bs.tolist(), "frequency_hz": args.frequency_hz, "cell_m": args.cell_m, "ue_height_m": UE_HEIGHT_M,
        "max_depth": args.max_depth, "samples_per_tx": args.samples_per_tx, "diffraction": diffraction,
        "rays": "LoS + specular reflection" + (" + diffraction" if diffraction else "") + "; no diffuse, no refraction",
        "antennas": "single isotropic V-pol at BS and UE; array gain added analytically",
        "link_budget": {"tx_power_dbm_total": args.tx_power_dbm, "system_bandwidth_hz": args.system_bandwidth_hz,
                        "band_hz": BANDWIDTH_HZ, "power_in_band_dbm": power_dbm, "noise_figure_db": args.noise_figure_db,
                        "noise_dbm": noise_dbm, "array_gain_db": array_gain_db},
        "street_samples": {"spacing_m": 5.0, "source": "OSM surface streets inside the meshed city"},
        "groups": groups, "solve_s": solve_s, "sionna_version": version("sionna-rt"),
    }
    Path(f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(f"{stem}.npz", path_gain=gain, cell_centers=centres, street_xy=samples,
                        street_path_gain=street_gain, street_geometric_los=los)
    print(f"Saved {stem}.png, .json and .npz")


if __name__ == "__main__":
    main()
