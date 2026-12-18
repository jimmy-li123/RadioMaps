"""PathSolver diagnostic at saved SF route positions; no training/noise calibration."""
import argparse
import hashlib
import json
import resource
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def peak_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(rss / (1024 ** 2 if sys.platform == 'darwin' else 1024))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples-per-src', type=int, default=10_000_000)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    if args.samples_per_src < 1:
        parser.error('samples-per-src must be positive')
    source = ROOT / 'outputs/sionna/probe/sf_route_probe_positions_r200_n20.npz'
    stem = ROOT / f'outputs/sionna/probe/sf_route_csi_r200_n20_samples{args.samples_per_src}_seed{args.seed}'
    with np.load(source) as saved:
        positions = np.c_[saved['xy'], saved['z']]
        bs = saved['bs_xyz'].copy()
        labels = saved['los'].copy()
        source_idx = saved['source_index'].copy()
    grid_path = ROOT / 'data/sydney/grid.json'
    grid = json.loads(grid_path.read_text())
    frequencies = np.asarray(grid['subcarrier_offsets_hz'])
    nt, nc = grid['n_bs_antennas'], grid['n_subcarriers']
    assert nt == 32 and nc == 12 and np.all(np.diff(frequencies) == 15000)
    setup_start = perf_counter()
    import sionna.rt as srt
    import mitsuba as mi
    from sionna.rt import PathSolver, PlanarArray, Transmitter, Receiver, load_scene
    scene = load_scene(srt.scene.san_francisco)
    scene.frequency = grid['carrier_frequency_hz']
    scene.tx_array = PlanarArray(num_rows=1, num_cols=nt, horizontal_spacing=.5,
                                 vertical_spacing=.5, pattern='iso', polarization='V')
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern='iso', polarization='V')
    # Fixed scene-axis orientation throughout; never point the BS at each test user.
    scene.add(Transmitter(name='bs', position=bs.tolist(), orientation=[0., 0., 0.]))
    rx = Receiver(name='ue', position=positions[0].tolist(), orientation=[0., 0., 0.])
    scene.add(rx)
    for material in scene.radio_materials.values():
        material.scattering_coefficient = .2
    solver = PathSolver(deterministic=True)
    setup_s = perf_counter() - setup_start
    rows, channels = [], []

    def trace(position):
        rx.position = position.tolist()
        start = perf_counter()
        paths = solver(scene, max_depth=5, samples_per_src=args.samples_per_src,
                       max_num_paths_per_src=10_000_000, synthetic_array=True,
                       los=True, specular_reflection=True, diffuse_reflection=True,
                       diffraction=True, edge_diffraction=True, refraction=False, seed=args.seed)
        cfr = np.asarray(paths.cfr(frequencies=frequencies, normalize=False,
                                  normalize_delays=False, out_type='numpy'))
        assert cfr.shape == (1, 1, 1, nt, 1, nc), cfr.shape
        h = cfr[0, 0, 0, :, 0, :].T[:, None, :].copy()
        valid_paths = int(np.asarray(paths.valid).reshape(-1, np.asarray(paths.valid).shape[-1])[0].sum()) if np.asarray(paths.valid).size else 0
        interaction = np.asarray(paths.interactions)
        n_paths = np.asarray(paths.valid).shape[-1]
        valid_first = np.asarray(paths.valid).reshape(-1, n_paths)[0] if n_paths else np.zeros(0, bool)
        direct = bool(np.any(valid_first & (interaction.reshape(interaction.shape[0], -1, n_paths)[:, 0] == 0).all(axis=0))) if n_paths else False
        return h, valid_paths, direct, perf_counter() - start

    for k, position in enumerate(positions):
        h, count, direct, elapsed = trace(position)
        if not np.isfinite(h).all():
            raise ValueError(f'Nonfinite CSI at probe {k}')
        power = float(np.mean(np.abs(h) ** 2))
        rows.append(dict(probe_id=k, geometric_los=bool(labels[k]), trace_and_cfr_s=elapsed,
                         valid_paths=count, pathsolver_los=direct, mean_per_element_power=power, nonzero=bool(power > 0),
                         process_peak_rss_mb=peak_rss_mb()))
        channels.append(h)
        print(f'{k:2d} geometric_LoS={labels[k]} paths={count} power={power:.3e} time={elapsed:.2f}s peak_RSS={peak_rss_mb():.0f}MB', flush=True)
    csi = np.asarray(channels)
    for row, h in zip(rows, csi):
        h = h[:, 0, :]
        beam = np.conj(h[0]) / max(np.linalg.norm(h[0]), 1e-30)
        assert np.isclose(np.linalg.norm(beam), 1, atol=1e-5)
        gain = np.mean(np.abs(np.sum(h * beam, axis=-1)) ** 2) / row['mean_per_element_power']
        row['first_tone_mrt_array_gain_db'] = float(10*np.log10(max(gain,1e-30)))
        assert gain <= nt * (1+1e-5)
    pairs = []
    for k in range(0, 12, 2):
        before, after = csi[k, :, 0, :], csi[k+1, :, 0, :]
        norm = np.linalg.norm(before, axis=-1, keepdims=True)
        beam = np.conj(before) / np.maximum(norm, 1e-30)
        best = np.sum(np.abs(after) ** 2, axis=-1)
        held = np.abs(np.sum(after * beam, axis=-1)) ** 2
        ratio = float(held.sum() / best.sum()) if best.sum() else None
        if ratio is not None:
            assert -1e-6 <= ratio <= 1 + 1e-5
        pairs.append(dict(before=k, after=k+1, separation_m=float(np.linalg.norm(positions[k+1]-positions[k])),
                          power_change_db=float(10*np.log10(max(rows[k+1]['mean_per_element_power'],1e-30)/max(rows[k]['mean_per_element_power'],1e-30))),
                          held_per_tone_mrt_gain_ratio=ratio))
    repeats = []
    for k in (0, 1):
        h, count, direct, elapsed = trace(positions[k])
        repeats.append(dict(probe_id=k, trace_and_cfr_s=elapsed, valid_paths=count,
                            bitwise_equal=bool(np.array_equal(h,csi[k])),
                            relative_l2_error=float(np.linalg.norm(h-csi[k])/max(np.linalg.norm(csi[k]),1e-30))))
    times = np.array([row['trace_and_cfr_s'] for row in rows])
    report = dict(purpose='Route CSI feasibility diagnostic only; no SE, pilots, training, or noise calibration',
                  sionna_version=version('sionna-rt'), mitsuba_variant=mi.variant(), setup_s=setup_s,
                  source=str(source.relative_to(ROOT)), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  grid_source=str(grid_path.relative_to(ROOT)), carrier_hz=float(grid['carrier_frequency_hz']),
                  subcarrier_offsets_hz=frequencies.tolist(), csi_shape=list(csi.shape),
                  settings=dict(max_depth=5,samples_per_src=args.samples_per_src,seed=args.seed,deterministic=True,
                                scattering_coefficient=.2,refraction=False,diffraction=True,edge_diffraction=True),
                  array='Fixed orientation [0,0,0], horizontal 1x32 ULA at half wavelength, isotropic V-pol; single UE antenna',
                  comparability='Matches Sydney counts, spacing and exact frequency offsets. Sionna includes 3D elevation/polarization; Sydney uses azimuth-only steering. No claim of identical array manifold.',
                  normalization='Raw CFR, no per-link normalization or extra analytical array gain. Training-fitted global scale and noise deferred.',
                  memory_note='Process lifetime high-water RSS; does not separately measure Metal GPU memory.',
                  runtime=dict(first_s=float(times[0]), warm_median_s=float(np.median(times[1:])),total_20_s=float(times.sum())),
                  process_peak_rss_mb=peak_rss_mb(), all_finite=bool(np.isfinite(csi).all()),
                  n_nonzero=sum(row['nonzero'] for row in rows),
                  n_geometric_los_disagreements=sum(row['pathsolver_los'] != row['geometric_los'] for row in rows), rows=rows, adjacent_pairs=pairs, repeats=repeats)
    for state, name in ((True,'LoS'),(False,'NLoS')):
        powers=np.array([row['mean_per_element_power'] for row in rows])[labels==state]
        report[name]=dict(n=len(powers),median_per_element_power_db=float(np.median(10*np.log10(np.maximum(powers,1e-30)))))
    actual_los = np.array([row['pathsolver_los'] for row in rows])
    report['pathsolver_los_count'] = int(actual_los.sum())
    report['first_tone_mrt_array_gain_db_range'] = [min(row['first_tone_mrt_array_gain_db'] for row in rows), max(row['first_tone_mrt_array_gain_db'] for row in rows)]
    report['label_note'] = 'LoS/NLoS summaries above use geometric selection labels; PathSolver finds two additional direct paths. Use solver labels for the eventual dataset.'
    stem.with_suffix('.npz').parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(stem.with_suffix('.npz'),csi=csi,rx_xyz=positions,bs_xyz=bs,geometric_los=labels,
                        source_index=source_idx,subcarrier_offsets_hz=frequencies)
    stem.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('runtime','process_peak_rss_mb','all_finite','n_nonzero','n_geometric_los_disagreements','LoS','NLoS','adjacent_pairs','repeats')},indent=2),flush=True)
    print(f'Saved {stem}.json and .npz',flush=True)


if __name__ == '__main__':
    main()
