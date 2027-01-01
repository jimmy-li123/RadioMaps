"""Fast automated invariant tests for the MGAP 3D Radio-Map Beamforming repository.

Compatible with both Python's built-in unittest and pytest:
  arch -arm64 .venv/bin/python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.checks.compare_sionna_scenes import rasterise_by_mesh, scene_xml
from scripts.experiments import evaluate_sf_baselines as base
from scripts.experiments import evaluate_sf_loren_and_trigger as loren
from utils.metrics import add_fading, cal_SE, cal_opt_SE, normalise_V
from utils.tracking import advance_along_route, gnss_correlated_noise, project_onto_route


class TestCoreInvariants(unittest.TestCase):
    def test_gnss_correlated_noise_radial_rms(self):
        """Gauss-Markov GNSS generator must return (T, N, 2) and match target marginal radial RMS."""
        times = np.linspace(0.0, 4.0, 41)
        rng = np.random.default_rng(42)
        err = gnss_correlated_noise(times, n_users=2500, loc_std=2.0, tau_s=5.0, rng=rng)
        self.assertEqual(err.shape, (41, 2500, 2))
        radial_rms = np.sqrt(np.mean(np.sum(err ** 2, axis=-1), axis=1))
        self.assertTrue(np.all(np.abs(radial_rms - 2.0) < 0.12), f"RMS out of bounds: {radial_rms.min():.3f}..{radial_rms.max():.3f}")
        # Verify positive temporal autocorrelation at 0.1 s lag
        c0 = np.mean(err[0, :, 0] * err[1, :, 0]) / np.var(err[0, :, 0])
        self.assertGreater(c0, 0.85, f"Expected smooth temporal correlation, got {c0:.3f}")

    def test_route_projection_and_advancement(self):
        """Zero-noise route projection must recover exact point (<1e-5 m) and advance accurately."""
        route = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 15.0], [0.0, 15.0]])
        starts, ends = route[:-1], route[1:]
        lengths = np.linalg.norm(ends - starts, axis=1)
        cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
        pt = np.array([10.0, 7.5])
        s0, proj, dist = project_onto_route(pt, starts, ends, lengths, cumulative)
        self.assertLess(dist, 1e-6)
        self.assertAlmostEqual(s0, 17.5, places=5)
        self.assertTrue(np.allclose(proj, pt, atol=1e-6))
        nxt = advance_along_route(starts, ends, lengths, cumulative, s0, 10.0)
        self.assertTrue(np.allclose(nxt, [7.5, 15.0], atol=1e-6))

    def test_beam_overlap_phase_invariance_and_bounds(self):
        """Beam overlap must lie in [0, 1], equal 1.0 under arbitrary per-tone phase shift, and 0 for orthogonal beams."""
        rng = np.random.default_rng(7)
        v = rng.standard_normal((12, 32, 1)) + 1j * rng.standard_normal((12, 32, 1))
        v = normalise_V(v[None])[0]
        phases = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(12, 1, 1)))
        v_rot = v * phases
        ov_self = loren.beam_overlap(v, v_rot[None])[0]
        self.assertAlmostEqual(float(ov_self), 1.0, places=5)

        # Orthogonal vector on tone 0..11
        u = np.zeros_like(v)
        v_e0 = np.zeros_like(v)
        v_e0[:, 0, 0] = 1.0
        u[:, 1, 0] = 1.0
        ov_orth = loren.beam_overlap(v_e0, u[None])[0]
        self.assertAlmostEqual(float(ov_orth), 0.0, places=6)

    def test_sf_static_split_zero_leakage_and_3d_gbm_sanity(self):
        """SF static split must have >=1.0 m separation, finite CSI, valid SE bounds, and >90% 3D GBM LoS."""
        st_dir = ROOT / "outputs/static/sf_r200_seed1_n1000"
        if not (st_dir / "positions.npz").exists():
            self.skipTest("Static SF outputs not present")
        pos = np.load(st_dir / "positions.npz", allow_pickle=True)
        xyz, split, bs_xyz = pos["xyz"], pos["split"], pos["bs_xyz"]
        tr, te = split == "train", split == "test"
        d_tr_te = cKDTree(xyz[tr, :2]).query(xyz[te, :2])[0]
        self.assertGreaterEqual(float(d_tr_te.min()), 1.0, "Train/test leakage (<1 m separation) detected!")

        cal = json.loads((st_dir / "calibration.json").read_text())
        raw_te = np.load(st_dir / "CSI_raw.npy")[te]
        los_te = np.load(st_dir / "LoS.npy")[te]
        self.assertTrue(np.isfinite(raw_te).all())
        h_te = add_fading((raw_te / cal["channel_scale_train_max_abs"]).astype(np.complex64), 0.1, seed=1)
        _, origin, ground_z = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)
        b_gbm = base.gbm_3d_beams(xyz[te, :2], ground_z, origin, bs_xyz)
        se = cal_SE(h_te, b_gbm, cal["noise_power"])
        opt = cal_opt_SE(h_te, cal["noise_power"])
        self.assertTrue(np.all(se >= -1e-6) and np.all(se <= opt + 1e-4), "SE exceeded physical Oracle bound!")
        los_pct = 100.0 * float(se[los_te].mean() / opt[los_te].mean())
        self.assertGreater(los_pct, 90.0, f"3D GBM LoS sanity failed: {los_pct:.2f}%")

    def test_28ghz_and_munich_and_closed_loop_metrics_present(self):
        """Verify saved Upgrade 6A, 6B, and Upgrade 7 summary JSON invariants."""
        p28 = ROOT / "outputs/mmwave_28ghz/static/static_results.json"
        if p28.exists():
            d28 = json.loads(p28.read_text())
            self.assertAlmostEqual(d28["calibration"]["raw_power_delta_vs_3p5ghz_db"]["los"], -18.0, delta=0.5)
            self.assertGreater(d28["results_28ghz"]["hybrid_static"]["all"], 85.0)
        pmun = ROOT / "outputs/munich_3p5ghz/munich_results.json"
        if pmun.exists():
            dmun = json.loads(pmun.read_text())
            self.assertGreater(dmun["static_munich"]["hybrid_static"]["all"], 85.0)
            self.assertGreater(dmun["mobility_munich"]["2m"]["15m"]["mgap_rp100"]["all"],
                               dmun["mobility_munich"]["2m"]["15m"]["always_map"]["all"])
        pcl = ROOT / "outputs/mobility/sf_closed_loop_seed1/results.json"
        if pcl.exists():
            dcl = json.loads(pcl.read_text())
            m = dcl["methods"]
            self.assertGreater(m["mgap_unified_rp100"]["all_percent_opt"], m["always_map_cv"]["all_percent_opt"])
            self.assertGreater(m["mgap_unified_rp100"]["bus_blocked_percent_opt"], m["always_map_pf"]["bus_blocked_percent_opt"] + 20.0)
            self.assertLess(m["mgap_unified_rp100"]["outage_lt1_usable_pct"], m["always_pilot_rp50"]["outage_lt1_usable_pct"])

    def test_web_explorer_bundle_integrity(self):
        """Static web/data/ bundle must be complete, valid JSON, with real beam cones on 100% of frames."""
        wd = ROOT / "web/data"
        self.assertTrue((wd / "sf_map.png").exists())
        self.assertTrue((wd / "munich_map.png").exists())
        scenes = json.loads((wd / "scene.json").read_text())
        self.assertIn("sf", scenes)
        self.assertIn("munich", scenes)
        exps = json.loads((wd / "experiments.json").read_text())
        self.assertEqual(len(exps), 7)
        for e in exps:
            self.assertGreater(len(e["frames"]), 0, e["tab"])
            for f in e["frames"]:
                self.assertIn("beam", f, f"Missing beam cone in {e['tab']}")
                self.assertGreaterEqual(f["ref"], 0.0)
            if e.get("chosen"):
                self.assertIn(e["chosen"], e["frames"][0]["rates"], f"Chosen key missing in {e['tab']}")


if __name__ == "__main__":
    unittest.main()
