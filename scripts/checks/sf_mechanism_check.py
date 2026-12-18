"""Which propagation mechanism matters in SF: diffraction or diffuse scattering?

Runs Sionna's PathSolver (exact paths per receiver, the solver the dataset
will use) from the chosen BS to every OSM street sample within --radius-m,
for four settings: reflections only, + diffraction, + diffuse scattering
(scattering coefficient --scattering on all materials), and both. Reports, per
LoS/NLoS group, the share of receivers with no path, the median received
power and SNR (same link budget as the coverage scripts), and how many dB each
mechanism adds over reflections only. Single isotropic antennas.

Why not the coverage map: on a mesh measurement surface (needed for SF's
terrain) RadioMapSolver adds almost no diffraction (checked: total gain
+0.003% vs +0.8% and +6% covered cells on a flat plane), so it cannot separate
the two mechanisms.
"""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.checks.los_ring_maps import los_with_terrain
from scripts.checks.munich_coverage_map import BANDWIDTH_HZ
from scripts.checks.munich_overlay import UE_HEIGHT_M, to_index
from scripts.checks.sf_los_map import SCENE_DIR, sf_street_samples

OUT_DIR = ROOT / "outputs/sionna/coverage"
SETTINGS = {"reflection_only": (False, False), "diffraction": (True, False),
            "diffuse": (False, True), "diffraction_diffuse": (True, True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bs", type=float, nargs=3, default=[322.0, -257.0, 25.0], metavar=("X", "Y", "H"))
    parser.add_argument("--radius-m", type=float, default=250.0)
    parser.add_argument("--spacing-m", type=float, default=10.0, help="Street sample spacing (coarser = faster)")
    parser.add_argument("--scattering", type=float, default=0.2)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--samples-per-src", type=int, default=10_000_000)
    parser.add_argument("--tx-power-dbm", type=float, default=46.0)
    parser.add_argument("--system-bandwidth-hz", type=float, default=20e6)
    parser.add_argument("--noise-figure-db", type=float, default=7.0)
    args = parser.parse_args()

    samples, heights, ground, origin, _ = sf_street_samples(SCENE_DIR / "sf_osm_roads.geojson",
                                                             SCENE_DIR / "sf_osm_roads_overlay.json", args.spacing_m)
    cx, cy = to_index(np.asarray(args.bs[:2]), origin)
    bs = np.r_[args.bs[:2], ground[cy, cx] + args.bs[2]]
    samples = samples[np.linalg.norm(samples - bs[:2], axis=1) <= args.radius_m]
    ix, iy = to_index(samples, origin).T
    rx_xyz = np.c_[samples, ground[iy, ix] + UE_HEIGHT_M]
    los = los_with_terrain(bs, samples, ground + heights, ground, origin)
    print(f"{len(samples)} street receivers within {args.radius_m:g} m ({los.mean():.0%} geometric LoS)")

    import sionna.rt as srt
    from sionna.rt import PathSolver, PlanarArray, Receiver, Transmitter, load_scene

    scene = load_scene(srt.scene.san_francisco)
    scene.frequency = 3.5e9
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.add(Transmitter(name="bs", position=bs.tolist()))
    for k, xyz in enumerate(rx_xyz):
        scene.add(Receiver(name=f"ue{k}", position=xyz.tolist()))
    for material in scene.radio_materials.values():
        material.scattering_coefficient = args.scattering      # only used when diffuse_reflection=True

    power_dbm = args.tx_power_dbm - 10 * np.log10(args.system_bandwidth_hz / BANDWIDTH_HZ)
    noise_dbm = -174 + 10 * np.log10(BANDWIDTH_HZ) + args.noise_figure_db
    gains, rows = {}, {}
    for name, (diffraction, diffuse) in SETTINGS.items():
        t0 = perf_counter()
        paths = PathSolver()(scene, max_depth=args.max_depth, samples_per_src=args.samples_per_src,
                             max_num_paths_per_src=10_000_000, synthetic_array=True, los=True,
                             specular_reflection=True, diffuse_reflection=diffuse, refraction=False,
                             diffraction=diffraction, edge_diffraction=diffraction)
        a_re, a_im = (np.asarray(x) for x in paths.a)                     # [rx, rx_ant, tx, tx_ant, paths]
        gain = (a_re ** 2 + a_im ** 2).reshape(len(rx_xyz), -1).sum(axis=1)
        gains[name] = gain
        elapsed = perf_counter() - t0
        snr = power_dbm + 10 * np.log10(np.maximum(gain, 1e-30)) - noise_dbm
        rows[name] = {"solve_s": elapsed}
        for group, mask in (("LoS", los), ("NLoS", ~los)):
            rows[name][group] = {"n": int(mask.sum()), "no_path_share": float(np.mean(gain[mask] <= 0)),
                                 "median_snr_db": float(np.median(snr[mask])),
                                 "share_snr_ge_0dB": float(np.mean(snr[mask] >= 0))}
        print(f"{name:20s} {elapsed:6.1f} s  " + "  ".join(
            f"{g}: no path {rows[name][g]['no_path_share']:5.1%}, median {rows[name][g]['median_snr_db']:5.1f} dB, "
            f">=0 dB {rows[name][g]['share_snr_ge_0dB']:5.1%}" for g in ("LoS", "NLoS")))

    # dB added by each mechanism over reflections only, at receivers that already had a reflected path.
    base = gains["reflection_only"]
    added = {}
    for name in ("diffraction", "diffuse", "diffraction_diffuse"):
        for group, mask in (("LoS", los), ("NLoS", ~los)):
            ok = mask & (base > 0)
            delta = 10 * np.log10(gains[name][ok] / base[ok])
            added[f"{name}/{group}"] = {"median_db": float(np.median(delta)), "p90_db": float(np.percentile(delta, 90)),
                                        "rescued_from_no_path": int(np.sum(mask & (base <= 0) & (gains[name] > 0)))}
            print(f"  {name:20s} {group:4s}: +{np.median(delta):.2f} dB median (p90 +{np.percentile(delta, 90):.2f} dB), "
                  f"rescues {added[f'{name}/{group}']['rescued_from_no_path']} no-path receivers")

    stem = OUT_DIR / f"sf_mechanisms_bs{args.bs[0]:g}_{args.bs[1]:g}_h{args.bs[2]:g}_S{args.scattering:g}"
    summary = {"bs_xyz_m": bs.round(2).tolist(), "radius_m": args.radius_m, "street_spacing_m": args.spacing_m,
               "scattering_coefficient": args.scattering, "max_depth": args.max_depth,
               "samples_per_src": args.samples_per_src, "settings": rows, "added_over_reflection_only": added}
    Path(f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(f"{stem}.npz", rx_xyz=rx_xyz, geometric_los=los, **{f"gain_{k}": v for k, v in gains.items()})
    print(f"Saved {stem}.json and .npz")


if __name__ == "__main__":
    main()
