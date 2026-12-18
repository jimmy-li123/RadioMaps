"""Sionna coverage (path gain / SNR) map of the San Francisco scene for one BS.

San Francisco counterpart of munich_coverage_map.py. The scene is hilly, so a
flat measurement plane would sit underground in places; instead the radio map
is computed on a terrain-following mesh: a --cell-m grid over a square around
the BS, each vertex 1.5 m above the local ground (two triangles per cell, the
cell value is their mean). The map is read at the OSM street samples
(sf_los_map.py) inside the rings and split by terrain-aware geometric LoS.
Same link budget and "+ array gain" column as the Munich script.
--scattering S turns on diffuse reflection: every scene material gets
scattering coefficient S (Lambertian pattern; Sionna's default is S = 0, i.e.
perfectly smooth walls). Energy is split between the specular reflection and
the diffuse lobe, so S also weakens the mirror-like paths:

    arch -arm64 .venv/bin/python scripts/checks/sf_coverage_map.py --samples-per-tx 1000000000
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

from scripts.checks.compare_sionna_scenes import BUILDING_MIN_M
from scripts.checks.los_ring_maps import los_with_terrain
from scripts.checks.munich_coverage_map import BANDWIDTH_HZ, N_TX_ANTENNAS, SNR_THRESHOLDS_DB
from scripts.checks.munich_overlay import UE_HEIGHT_M, to_index
from scripts.checks.sf_los_map import SCENE_DIR, sf_street_samples

OUT_DIR = ROOT / "outputs/sionna/coverage"


def write_ply(path, vertices, faces):
    """Binary little-endian PLY (float xyz, uchar/int face lists), as Mitsuba's loader expects."""
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(vertices)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
    face_rows = np.zeros(len(faces), dtype=[("n", "u1"), ("i", "<i4", 3)])
    face_rows["n"], face_rows["i"] = 3, faces
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(vertices.astype("<f4").tobytes())
        f.write(face_rows.tobytes())


def terrain_surface(bs_xy, half_m, cell_m, ground, origin):
    """Grid of cells (ny, nx) around the BS draped UE_HEIGHT_M above the ground raster."""
    edges = np.arange(-half_m, half_m + 1e-9, cell_m)
    gx, gy = np.meshgrid(bs_xy[0] + edges, bs_xy[1] + edges)                    # cell corners
    ix, iy = to_index(np.stack((gx, gy), axis=-1), origin).transpose(2, 0, 1)
    ix, iy = np.clip(ix, 0, ground.shape[1] - 1), np.clip(iy, 0, ground.shape[0] - 1)
    vertices = np.stack((gx, gy, ground[iy, ix] + UE_HEIGHT_M), axis=-1).reshape(-1, 3)
    n = len(edges)
    k = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None, :]).ravel()      # lower-left corner of each cell
    faces = np.concatenate([np.stack((k, k + 1, k + n + 1), axis=1), np.stack((k, k + n + 1, k + n), axis=1)])
    centres = np.stack((gx[:-1, :-1] + cell_m / 2, gy[:-1, :-1] + cell_m / 2), axis=-1)
    return vertices, faces, centres


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bs", type=float, nargs=3, default=[322.0, -257.0, 25.0], metavar=("X", "Y", "H"),
                        help="BS position (scene m), H above local ground; default = Columbus Ave rooftop pick")
    parser.add_argument("--rings-m", type=float, nargs="+", default=[200.0, 250.0])
    parser.add_argument("--margin-m", type=float, default=50.0, help="Map extends this far beyond the outer ring")
    parser.add_argument("--frequency-hz", type=float, default=3.5e9)
    parser.add_argument("--cell-m", type=float, default=2.0)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--samples-per-tx", type=int, default=10_000_000)
    parser.add_argument("--no-diffraction", action="store_true")
    parser.add_argument("--scattering", type=float, default=0.0,
                        help="Scattering coefficient S in [0, 1] for all materials; > 0 enables diffuse reflection")
    parser.add_argument("--tx-power-dbm", type=float, default=46.0)
    parser.add_argument("--system-bandwidth-hz", type=float, default=20e6)
    parser.add_argument("--noise-figure-db", type=float, default=7.0)
    args = parser.parse_args()
    rings = sorted(args.rings_m)

    samples, heights, ground, origin, _ = sf_street_samples(SCENE_DIR / "sf_osm_roads.geojson",
                                                             SCENE_DIR / "sf_osm_roads_overlay.json", 5.0)
    cx, cy = to_index(np.asarray(args.bs[:2]), origin)
    roof = float(heights[cy - 1:cy + 2, cx - 1:cx + 2].max())
    if args.bs[2] < roof + 1:
        raise SystemExit(f"BS at {args.bs[2]:g} m is not above the {roof:.1f} m building under it")
    bs = np.r_[args.bs[:2], ground[cy, cx] + args.bs[2]]

    half = rings[-1] + args.margin_m
    vertices, faces, centres = terrain_surface(bs[:2], half, args.cell_m, ground, origin)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / (f"sf_coverage_bs{args.bs[0]:g}_{args.bs[1]:g}_h{args.bs[2]:g}" + ("" if not args.no_diffraction else "_nodiff")
                    + (f"_S{args.scattering:g}" if args.scattering > 0 else ""))
    surface_path = Path(f"{stem}_surface.ply")
    write_ply(surface_path, vertices, faces)

    import mitsuba as mi
    import sionna.rt as srt
    from sionna.rt import PlanarArray, RadioMapSolver, Transmitter, load_scene

    t0 = perf_counter()
    scene = load_scene(srt.scene.san_francisco)
    scene.frequency = args.frequency_hz
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.add(Transmitter(name="bs", position=bs.tolist()))
    diffuse = args.scattering > 0
    if diffuse:
        for material in scene.radio_materials.values():
            material.scattering_coefficient = args.scattering
    surface = mi.load_dict({"type": "ply", "filename": str(surface_path)})
    diffraction = not args.no_diffraction
    radio_map = RadioMapSolver()(
        scene, measurement_surface=surface, samples_per_tx=args.samples_per_tx, max_depth=args.max_depth, los=True,
        specular_reflection=True, diffuse_reflection=diffuse, refraction=False, diffraction=diffraction,
        edge_diffraction=diffraction)
    triangle_gain = np.asarray(radio_map.path_gain)[0]
    n_cells = centres.shape[0] * centres.shape[1]
    gain = (0.5 * (triangle_gain[:n_cells] + triangle_gain[n_cells:])).reshape(centres.shape[:2])
    solve_s = perf_counter() - t0
    print(f"Radio map {gain.shape} cells on a terrain-following surface in {solve_s:.1f} s (Mitsuba {mi.variant()})")

    power_dbm = args.tx_power_dbm - 10 * np.log10(args.system_bandwidth_hz / BANDWIDTH_HZ)
    noise_dbm = -174 + 10 * np.log10(BANDWIDTH_HZ) + args.noise_figure_db
    array_gain_db = 10 * np.log10(N_TX_ANTENNAS)

    def snr_db(g):
        return power_dbm + 10 * np.log10(np.maximum(g, 1e-30)) - noise_dbm

    distance = np.linalg.norm(samples - bs[:2], axis=1)
    samples, distance = samples[distance <= rings[-1]], distance[distance <= rings[-1]]
    ix = np.clip(np.floor((samples[:, 0] - (bs[0] - half)) / args.cell_m).astype(int), 0, gain.shape[1] - 1)
    iy = np.clip(np.floor((samples[:, 1] - (bs[1] - half)) / args.cell_m).astype(int), 0, gain.shape[0] - 1)
    street_gain = gain[iy, ix]
    street_snr = snr_db(street_gain)
    los = los_with_terrain(bs, samples, ground + heights, ground, origin)

    def stats(mask):
        snr = street_snr[mask]
        row = {"n": int(mask.sum()), "no_path_share": float(np.mean(street_gain[mask] <= 0)),
               "median_snr_db": float(np.median(snr)), "p10_snr_db": float(np.percentile(snr, 10))}
        for t in SNR_THRESHOLDS_DB:
            row[f"share_snr_ge_{t}dB"] = float(np.mean(snr >= t))
            row[f"share_snr_plus_array_ge_{t}dB"] = float(np.mean(snr + array_gain_db >= t))
        return row

    groups = {}
    for radius in rings:
        near = distance <= radius
        for name, mask in (("all", near), ("LoS", near & los), ("NLoS", near & ~los)):
            if mask.any():
                groups[f"within_{radius:g}m/{name}"] = stats(mask)
    for key, row in groups.items():
        print(f"{key:18s} n={row['n']:5d}  median SNR {row['median_snr_db']:6.1f} dB  p10 {row['p10_snr_db']:6.1f} dB  "
              f"no path {row['no_path_share']:5.1%}  >=0 dB {row['share_snr_ge_0dB']:5.1%} "
              f"(+array {row['share_snr_plus_array_ge_0dB']:5.1%})")

    # Figure: SNR map (buildings masked) and street SNR histograms.
    cell_ix, cell_iy = to_index(centres.reshape(-1, 2), origin).T
    inside = (cell_ix >= 0) & (cell_iy >= 0) & (cell_ix < heights.shape[1]) & (cell_iy < heights.shape[0])
    building = np.ones(len(cell_ix), bool)
    building[inside] = heights[cell_iy[inside], cell_ix[inside]] > BUILDING_MIN_M
    snr_map = np.where(building.reshape(gain.shape) | (gain <= 0), np.nan, snr_db(gain))
    extent = (bs[0] - half, bs[0] - half + gain.shape[1] * args.cell_m, bs[1] - half, bs[1] - half + gain.shape[0] * args.cell_m)
    fig, (ax, hx) = plt.subplots(1, 2, figsize=(17, 7.5), constrained_layout=True, gridspec_kw={"width_ratios": [1.3, 1]})
    ax.set_facecolor("#9a9a9a")
    im = ax.imshow(snr_map, extent=extent, origin="lower", cmap="viridis", vmin=-10, vmax=40, interpolation="nearest")
    fig.colorbar(im, ax=ax, shrink=0.8, label="SNR, single antenna (dB)")
    ax.scatter(*bs[:2], marker="^", s=160, c="red", edgecolors="black", zorder=5)
    for r, ls in zip(rings, (":", "--", "-.")):
        ax.add_patch(plt.Circle(bs[:2], r, fill=False, ls=ls, lw=1.0, color="white"))
    ax.set_aspect("equal")
    ax.set_title(f"Sionna San Francisco, BS ({args.bs[0]:g}, {args.bs[1]:g}), {args.bs[2]:g} m above ground, "
                 f"{args.frequency_hz / 1e9:g} GHz, depth {args.max_depth}, {'diffraction on' if diffraction else 'no diffraction'}"
                 + (f", diffuse S={args.scattering:g}" if diffuse else ", no diffuse") + "\n"
                 f"terrain-following map 1.5 m above ground; grey = building or no path; rings "
                 + " / ".join(f"{r:g}" for r in rings) + " m", fontsize=10)
    bins = np.arange(-40, 81, 2.5)
    near = distance <= rings[-1]
    hx.hist(street_snr[near & los], bins=bins, alpha=0.7, label=f"LoS streets ≤ {rings[-1]:g} m (n={int((near & los).sum())})")
    hx.hist(street_snr[near & ~los], bins=bins, alpha=0.7, label=f"NLoS streets ≤ {rings[-1]:g} m (n={int((near & ~los).sum())})")
    hx.axvline(0, color="black", lw=0.8)
    hx.axvline(-array_gain_db, color="black", lw=0.8, ls="--", label=f"0 dB after +{array_gain_db:.0f} dB array gain")
    hx.set_xlabel("street SNR, single antenna (dB)")
    hx.set_ylabel("street samples")
    hx.legend(fontsize=8)
    fig.savefig(f"{stem}.png", dpi=130)
    plt.close(fig)

    summary = {
        "bs_xy_m": list(args.bs[:2]), "bs_height_above_ground_m": args.bs[2], "bs_xyz_m": bs.round(2).tolist(),
        "roof_under_bs_m": roof, "frequency_hz": args.frequency_hz, "cell_m": args.cell_m,
        "ue_height_above_ground_m": UE_HEIGHT_M, "map_half_size_m": half, "max_depth": args.max_depth,
        "samples_per_tx": args.samples_per_tx, "diffraction": diffraction,
        "scattering_coefficient": args.scattering,
        "rays": "LoS + specular reflection" + (" + diffraction" if diffraction else "")
                + (f" + diffuse (Lambertian, S={args.scattering:g})" if diffuse else "; no diffuse") + "; no refraction",
        "antennas": "single isotropic V-pol at BS and UE; array gain added analytically",
        "link_budget": {"tx_power_dbm_total": args.tx_power_dbm, "system_bandwidth_hz": args.system_bandwidth_hz,
                        "band_hz": BANDWIDTH_HZ, "power_in_band_dbm": power_dbm, "noise_figure_db": args.noise_figure_db,
                        "noise_dbm": noise_dbm, "array_gain_db": array_gain_db},
        "street_samples": {"spacing_m": 5.0, "source": "OSM surface streets (sf_osm_roads_overlay.json transform)"},
        "groups": groups, "solve_s": solve_s, "sionna_version": version("sionna-rt"),
    }
    Path(f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(f"{stem}.npz", path_gain=gain, cell_centers=centres, street_xy=samples,
                        street_path_gain=street_gain, street_geometric_los=los)
    surface_path.unlink()
    print(f"Saved {stem}.png, .json and .npz")


if __name__ == "__main__":
    main()
