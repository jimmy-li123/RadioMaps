"""Small Sionna RT feasibility run: retrace a few receiver positions.

Run only after installing sionna-rt in the selected Python environment.
This is deliberately a geometry/compute probe, not an RM benchmark or a
replacement for the Wireless InSite/DeepMIMO Sydney channels.
"""

import argparse
import json
import resource
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/sydney"
OUTPUTS_DIR = ROOT / "outputs"
GRID = json.loads((DATA_DIR / "grid.json").read_text())
NC = int(GRID["n_subcarriers"])
SUBCARRIER_SPACING_HZ = float(GRID["subcarrier_spacing_hz"])
NT = int(np.load(DATA_DIR / "CSI.npy", mmap_mode="r").shape[-1])
FC = float(json.loads((ROOT / "data/raw/params.json").read_text())["rt_params"]["frequency"])
SEED = 1


def peak_rss_mb():
    """Maximum resident process memory (bytes on macOS, KiB on Linux)."""
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(value / (1024 ** 2 if sys.platform == "darwin" else 1024))


def scene_and_positions(kind, scene_dir):
    try:
        import sionna.rt as srt
        from sionna.rt import RadioMaterial, SceneObject, load_scene
    except ModuleNotFoundError as error:
        if error.name and error.name.startswith("sionna"):
            raise SystemExit(
                "Sionna RT is missing. In an isolated Python environment run "
                "`python -m pip install sionna-rt==2.2.0`, then retry."
            ) from error
        raise

    if kind == "street":
        scene = load_scene(srt.scene.simple_street_canyon)
        tx = [22.7, 5.6, 10.0]
        positions = [[10.0, 0.0, 1.5], [11.0, 0.0, 1.5], [13.0, 0.0, 1.5]]
        source = "Sionna built-in simple_street_canyon; coordinates for a quick compute test"
    else:
        mesh = scene_dir / "sydney_raw.obj"
        metadata = json.loads((scene_dir / "geometry.json").read_text())
        scene = load_scene()
        material = metadata["raw_material_0"]
        # Match the raw permittivity/conductivity, but omit diffuse scattering
        # and transmission in this first low-cost geometry test.
        concrete = RadioMaterial(
            name="sydney_material_0_probe",
            thickness=float(material["thickness"]),
            relative_permittivity=float(material["permittivity"]),
            conductivity=float(material["conductivity"]),
            scattering_coefficient=0.0,
        )
        scene.add(SceneObject(fname=str(mesh), name="sydney_geometry", radio_material=concrete))
        tx = metadata["bs_position_m"]
        # Existing receiver points around a reproducible central target. These
        # are nearby spatial samples, not a road-validated trajectory.
        valid_receivers = np.load(DATA_DIR / "UEloc.npy")
        first = valid_receivers[np.argmin(np.linalg.norm(valid_receivers - [40.0, 0.0], axis=1))]
        targets = np.array([first, first + [1.0, 0.0], first + [3.0, 0.0]])
        positions = []
        for target in targets:
            near = valid_receivers[np.argmin(np.linalg.norm(valid_receivers - target, axis=1))]
            positions.append([float(near[0]), float(near[1]), 1.5])
        source = "Sydney raw mesh and nearby saved receiver positions; not road validated"
    return scene, tx, positions, source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=["street", "sydney"], default="sydney")
    parser.add_argument("--scene-dir", type=Path, default=OUTPUTS_DIR / "sionna/scene")
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "sionna/probe")
    parser.add_argument("--samples-per-src", type=int, default=4096)
    parser.add_argument("--max-depth", type=int, default=2)
    args = parser.parse_args()

    if args.samples_per_src < 1 or args.max_depth < 0:
        parser.error("samples-per-src must be positive and max-depth nonnegative")
    t_start = perf_counter()
    scene, tx_pos, rx_positions, source = scene_and_positions(args.scene, args.scene_dir)
    import mitsuba as mi
    from sionna.rt import PathSolver, PlanarArray, Receiver, Transmitter, subcarrier_frequencies
    scene.frequency = FC
    # 1x32 is a horizontal ULA for feasibility. The existing Sydney checkpoint
    # uses an azimuth-only steering convention and cannot be reused here yet.
    scene.tx_array = PlanarArray(num_rows=1, num_cols=NT,
                                 vertical_spacing=0.5, horizontal_spacing=0.5,
                                 pattern="iso", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1,
                                 vertical_spacing=0.5, horizontal_spacing=0.5,
                                 pattern="iso", polarization="V")
    tx = Transmitter(name="bs", position=tx_pos)
    rx = Receiver(name="ue", position=rx_positions[0])
    scene.add(tx)
    scene.add(rx)
    tx.look_at(rx)
    solver = PathSolver(deterministic=True)
    frequencies = subcarrier_frequencies(NC, SUBCARRIER_SPACING_HZ)
    setup_s = perf_counter() - t_start

    channels, rows = [], []
    for pos in rx_positions:
        rx.position = pos
        start = perf_counter()
        paths = solver(scene=scene, max_depth=args.max_depth,
                       samples_per_src=args.samples_per_src,
                       synthetic_array=True, los=True, specular_reflection=True,
                       diffuse_reflection=False, refraction=False,
                       diffraction=False, seed=SEED)
        cfr = np.asarray(paths.cfr(frequencies=frequencies,
                                   normalize=False, normalize_delays=False,
                                   out_type="numpy"))
        expected = (1, 1, 1, NT, 1, NC)
        if cfr.shape != expected:
            raise ValueError(f"Expected CFR shape {expected}, got {cfr.shape}")
        channel = cfr[0, 0, 0, :, 0, :].T[:, None, :]
        if not np.all(np.isfinite(channel)):
            raise ValueError(f"Non-finite Sionna CSI at {pos}")
        elapsed = perf_counter() - start
        channels.append(channel)
        rows.append({"rx_position_m": pos, "trace_and_cfr_s": elapsed,
                     "process_peak_rss_mb": peak_rss_mb(),
                     "mean_channel_power": float(np.mean(np.abs(channel) ** 2)),
                     "nonzero_channel_entries": int(np.count_nonzero(channel))})
        print(f"RX {pos}: {elapsed:.2f} s; mean |H|²={rows[-1]['mean_channel_power']:.3e}")

    csi = np.asarray(channels)
    # A descriptive channel-only check. This is not SE, since no matched noise
    # calibration or trained RM checkpoint exists for the new scene.
    old = csi[0, :, 0, :]
    old_beam = np.conj(old) / np.maximum(np.linalg.norm(old, axis=-1, keepdims=True), 1e-30)
    for row, h in zip(rows, csi, strict=True):
        h = h[:, 0, :]
        optimum = np.sum(np.abs(h) ** 2, axis=-1)
        held = np.abs(np.sum(h * old_beam, axis=-1)) ** 2
        valid = optimum > 0
        row["held_initial_mrt_gain_ratio"] = float(np.mean(held[valid] / optimum[valid])) if np.any(valid) else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / f"{args.scene}_n{len(rx_positions)}"
    report = {
        "purpose": "Sionna RT import and small receiver-retracing compute probe",
        "scene": source, "mitsuba_variant": mi.variant(),
        "sionna_version": version("sionna-rt"),
        "setup_s": setup_s, "carrier_hz": FC,
        "subcarriers": NC, "subcarrier_spacing_hz": SUBCARRIER_SPACING_HZ,
        "tx_antennas": NT, "rx_antennas": 1,
        "array_assumption": "1x32 horizontal isotropic ULA; not validated against Sydney legacy steering",
        "ray_assumption": "LoS + specular reflections only; deterministic solver",
        "samples_per_src": args.samples_per_src, "max_depth": args.max_depth,
        "tx_position_m": tx_pos, "rows": rows,
        "warning": "New ray tracer and simplified materials; no equivalence to DeepMIMO or RM rates is claimed.",
    }
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(stem.with_suffix(".npz"), csi=csi, rx_positions_m=rx_positions,
                        tx_position_m=tx_pos)
    print(f"Saved {csi.shape} complex CSI to {stem.with_suffix('.npz')}")


if __name__ == "__main__":
    main()
