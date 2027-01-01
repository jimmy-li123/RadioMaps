"""Public contract tests for 28 GHz UPA steering, CDM pilots, and scaling."""

import json
import math
from pathlib import Path
import unittest

import numpy as np
import torch

from config import NC, NT
from scripts.experiments.evaluate_sf_mmwave_28ghz import make_cdm_pilot_features
from scripts.experiments.evaluate_sf_upa_scaling_28ghz import (
    ReducedPilotUPANet,
    gbm_3d_upa_beams,
    make_upa_cdm_pilot_features,
    parse_array_spec,
    pilot_overhead,
)
from utils.metrics import cal_SE, cal_opt_SE


PANELS = ((4, 8), (8, 8), (8, 16))
ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "outputs/mmwave_28ghz/upa_scaling/summary.json"
DF_HZ = 120_000


def antenna_tags(nt):
    """Distinct nonzero complex tags for each antenna and each of two users."""
    antenna = np.arange(1, nt + 1, dtype=np.float32)
    return np.stack([antenna + 1j * (nt + 1 - antenna),
                     (2 + 0.25j) * antenna - 1j * (nt + 1)]).astype(np.complex64)


def flat_channel(tags):
    return np.broadcast_to(tags[:, None, None, :], (len(tags), NC, 1, tags.shape[-1])).copy()


def delayed(channel, delay_s):
    ramp = np.exp(-2j * np.pi * np.arange(NC) * DF_HZ * delay_s)
    return (channel * ramp[None, :, None, None]).astype(np.complex64)


class ArrayAndOverheadSpec(unittest.TestCase):
    def test_parse_target_shapes_and_uppercase_separator(self):
        for text, expected in (("4x8", (4, 8)), ("8x8", (8, 8)),
                               ("8x16", (8, 16)), ("8X16", (8, 16)),
                               ("1x1", (1, 1))):
            with self.subTest(spec=text):
                actual = parse_array_spec(text)
                self.assertIsInstance(actual, tuple)
                self.assertEqual(actual, expected)
                self.assertTrue(all(type(x) is int for x in actual))

    def test_parse_rejects_malformed_and_nonpositive_sizes(self):
        for text in ("", "0x8", "8x0", "-4x8", "8x-4", "32", "axb",
                     "4xx8", "4x8x2", "4.5x8", "x8", "4x"):
            with self.subTest(spec=text), self.assertRaises(ValueError):
                parse_array_spec(text)

    def test_overhead_exact_values_and_linear_scaling(self):
        for nt, eta, occupied_re in (
            (32, 50, 8), (32, 100, 16), (64, 50, 16), (64, 100, 32),
            (128, 50, 32), (128, 100, 64), (64, 0, 0), (336, 100, 168),
        ):
            with self.subTest(nt=nt, eta=eta):
                actual = pilot_overhead(nt, eta)
                self.assertTrue(0 <= actual <= 1, f"pilot fraction={actual}")
                self.assertAlmostEqual(actual, occupied_re / 168, delta=1e-12)
        for eta in (25, 50, 75, 100):
            with self.subTest(eta=eta, scaling="ports"):
                self.assertAlmostEqual(pilot_overhead(128, eta),
                                       4 * pilot_overhead(32, eta), delta=1e-12)
        for nt in (32, 64, 128):
            for eta in (25, 75):
                with self.subTest(nt=nt, eta=eta, scaling="density"):
                    self.assertAlmostEqual(pilot_overhead(nt, eta),
                                           nt * eta / (200 * 168), delta=1e-12)


class SteeringSpec(unittest.TestCase):
    def setUp(self):
        self.rows, self.cols = 4, 8
        self.nt = self.rows * self.cols
        self.positions = np.array(
            [(0., col / 2, row / 2) for col in range(self.cols) for row in range(self.rows)]
        )
        self.origin = np.array([-20., -260.])
        self.bs = np.array([-21., -256., 4.5])
        self.ground = np.full((9, 13), -12.)
        self.ground[4, 7] = 3.
        self.ground[7, 9] = 9.

    def beams(self, xy, ground):
        actual = gbm_3d_upa_beams(xy, ground, self.origin, self.bs, self.positions)
        self.assertEqual(actual.shape, (len(xy), NC, self.nt, 1))
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_allclose(np.linalg.norm(actual, axis=2), 1., atol=2e-6)
        return actual

    def test_broadside_identical_phase(self):
        v = self.beams(np.array([[-13., -256.]]), self.ground)
        np.testing.assert_allclose(v, 1 / np.sqrt(self.nt), atol=2e-6)

    def test_exact_3d_phase_and_oracle_se(self):
        xy = np.array([[-13., -256.], [-11., -253.]])
        # Explicit UE XYZ values independently identify raster axis order and UE height.
        ue = np.array([[-13., -256., 4.5], [-11., -253., 10.5]])
        delta = ue - self.bs
        direction = delta / np.linalg.norm(delta, axis=1, keepdims=True)
        phase = 2 * np.pi * (direction @ self.positions.T)
        expected = np.broadcast_to(
            np.exp(-1j * phase)[:, None, :, None] / np.sqrt(self.nt),
            (len(xy), NC, self.nt, 1),
        )
        actual = self.beams(xy, self.ground)
        with self.subTest(invariant="exact complex steering"):
            np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=0)
        with self.subTest(invariant="free-space LoS SE"):
            amplitude = (0.2 + 0.1j) * np.linspace(0.75, 1.25, NC)
            h = np.exp(1j * phase)[:, None, None, :] * amplitude[None, :, None, None]
            np.testing.assert_allclose(cal_SE(h, actual, 0.5), cal_opt_SE(h, 0.5),
                                       atol=3e-6, rtol=0)

    def test_elevation_changes_vertical_phase_at_fixed_xy(self):
        xy = np.array([[-13., -256.]])
        raised = self.ground.copy()
        raised[4, 7] += 6.
        for label, raster, expected_step in (
            ("flat", self.ground, 1.), ("raised", raised, np.exp(-0.6j * np.pi)),
        ):
            with self.subTest(ground=label):
                v = self.beams(xy, raster)[0, :, :, 0]
                np.testing.assert_allclose(v[:, 1] / v[:, 0],
                                           expected_step, atol=3e-6, rtol=0)
                np.testing.assert_allclose(v[:, self.rows] / v[:, 0],
                                           1., atol=3e-6, rtol=0)


class UPAPilotSpec(unittest.TestCase):
    def test_output_contract_and_fixed_seed_repeatability(self):
        for rows, cols in PANELS:
            for eta in (50, 100):
                with self.subTest(panel=(rows, cols), eta=eta):
                    csi = flat_channel(antenna_tags(rows * cols))
                    kwargs = dict(eta=eta, seed=19)
                    actual = make_upa_cdm_pilot_features(csi, 0.5, rows, cols, **kwargs)
                    repeated = make_upa_cdm_pilot_features(csi, 0.5, rows, cols, **kwargs)
                    self.assertEqual(actual.shape, (2, 2, rows, cols))
                    self.assertEqual(actual.dtype, np.float32)
                    self.assertTrue(np.isfinite(actual).all())
                    np.testing.assert_array_equal(actual, repeated)

    def test_noiseless_spatial_placement_and_checkerboard(self):
        rows, cols = 4, 8
        tags = antenna_tags(rows * cols)
        csi = flat_channel(tags)
        row, col = np.indices((rows, cols))
        expected = tags[:, col * rows + row]
        masked = (row + col) % 2 == 1
        for eta in (50, 100):
            with self.subTest(eta=eta):
                features = make_upa_cdm_pilot_features(csi, 0., rows, cols, eta=eta)
                actual = features[:, 0] + 1j * features[:, 1]
                reference = expected.copy()
                if eta == 50:
                    np.testing.assert_array_equal(features[:, :, masked], 0.)
                    self.assertTrue(np.all(np.abs(actual[:, ~masked]) > 0))
                    reference[:, masked] = 0.
                # A single positive scale per user may change the Frobenius norm.
                actual_norm = np.linalg.norm(actual, axis=(1, 2), keepdims=True)
                self.assertTrue(np.all(actual_norm > 0), f"feature norms={actual_norm}")
                reference_norm = np.linalg.norm(reference, axis=(1, 2), keepdims=True)
                np.testing.assert_allclose(actual / actual_norm, reference / reference_norm,
                                           atol=2e-6, rtol=0)

    def test_delay_changes_at_most_one_unit_phase_per_user(self):
        rows, cols = 4, 8
        csi = flat_channel(antenna_tags(rows * cols))
        for eta in (50, 100):
            for delay_s in (0.31e-6, 1.7e-6):
                with self.subTest(eta=eta, delay_s=delay_s):
                    ref = make_upa_cdm_pilot_features(csi, 0., rows, cols, eta=eta)
                    shifted = make_upa_cdm_pilot_features(
                        delayed(csi, delay_s), 0., rows, cols, eta=eta
                    )
                    ref = ref[:, 0] + 1j * ref[:, 1]
                    shifted = shifted[:, 0] + 1j * shifted[:, 1]
                    inner = np.sum(ref.conj() * shifted, axis=(1, 2), keepdims=True)
                    self.assertTrue(np.all(np.abs(inner) > 0), f"phase overlap={inner}")
                    aligned = ref * (inner / np.abs(inner))
                    error = np.linalg.norm(shifted - aligned, axis=(1, 2))
                    relative_error = error / np.linalg.norm(ref, axis=(1, 2))
                    np.testing.assert_allclose(relative_error, 0., atol=5e-6, rtol=0,
                                               err_msg="relative error after global phase alignment")

    def test_rejects_unsupported_eta(self):
        with self.assertRaises(ValueError):
            make_upa_cdm_pilot_features(flat_channel(antenna_tags(32)), 0., 4, 8, eta=33)


class FlatCDMPilotSpec(unittest.TestCase):
    def test_output_contract_and_fixed_seed_repeatability(self):
        csi = flat_channel(antenna_tags(NT))
        for eta in (50, 100):
            with self.subTest(eta=eta):
                actual = make_cdm_pilot_features(csi, 0.5, eta=eta, seed=25)
                self.assertEqual(actual.shape, (2, NC, NT, 2))
                self.assertEqual(actual.dtype, np.float32)
                self.assertTrue(np.isfinite(actual).all())
                np.testing.assert_array_equal(
                    actual, make_cdm_pilot_features(csi, 0.5, eta=eta, seed=25)
                )

    def test_half_port_mask_is_zero_in_both_components_across_subcarriers(self):
        csi = flat_channel(antenna_tags(NT))
        features = make_cdm_pilot_features(csi, 0.5, eta=50, seed=25)
        masked = np.all(features == 0, axis=-1)
        np.testing.assert_array_equal(masked.sum(axis=-1), NT // 2)
        np.testing.assert_array_equal(masked, np.broadcast_to(masked[:1, :1], masked.shape))

    def test_delay_phase_ramp_invariance(self):
        csi = flat_channel(antenna_tags(NT))
        for eta in (50, 100):
            for delay_s in (0.31e-6, 1.7e-6):
                with self.subTest(eta=eta, delay_s=delay_s):
                    reference = make_cdm_pilot_features(csi, 0., eta=eta, seed=25)
                    actual = make_cdm_pilot_features(delayed(csi, delay_s), 0., eta=eta, seed=25)
                    relative_error = np.linalg.norm(actual - reference) / np.linalg.norm(reference)
                    self.assertLessEqual(relative_error, 5e-6, "relative feature error")


class ReducedPilotNetworkSpec(unittest.TestCase):
    def test_supported_panels_output_and_backward(self):
        for rows, cols in PANELS:
            with self.subTest(panel=(rows, cols)), torch.random.fork_rng(devices=[]):
                torch.manual_seed(42)
                model = ReducedPilotUPANet(rows, cols, nc=NC)
                features = torch.randn(2, 2, rows, cols, requires_grad=True)
                beam = model(features)
                self.assertEqual(beam.shape, (2, NC, rows * cols, 1))
                self.assertEqual(beam.dtype, torch.complex64)
                self.assertTrue(torch.isfinite(beam).all().item())
                with self.subTest(invariant="unit norm"):
                    norms = torch.linalg.vector_norm(beam, dim=2)
                    self.assertTrue(
                        torch.all(torch.abs(norms - 1) <= 3e-6).item(),
                        f"expected all 24 beam norms to be 1 +/- 3e-6; "
                        f"actual range [{norms.min().item():.10f}, {norms.max().item():.10f}]",
                    )
                # A phase-sensitive scalar avoids the constant unit-norm energy loss.
                beam[..., 0, 0].real.mean().backward()
                self.assertIsNotNone(features.grad)
                self.assertTrue(torch.isfinite(features.grad).all().item())
                for name, parameter in model.named_parameters():
                    if parameter.requires_grad:
                        self.assertIsNotNone(parameter.grad, name)
                        self.assertTrue(torch.isfinite(parameter.grad).all().item(), name)


class SavedScalingSpec(unittest.TestCase):
    def arrays(self):
        if not SUMMARY.is_file():
            self.skipTest(f"Saved artefact absent: {SUMMARY.relative_to(ROOT)}")
        return json.loads(SUMMARY.read_text(encoding="utf-8"))["arrays"]

    def test_panel_metadata_and_exact_overheads(self):
        arrays = self.arrays()
        for tag, rows, cols, rp50, rp100 in (
            ("4x8", 4, 8, 4.76, 9.52),
            ("8x8", 8, 8, 9.52, 19.05),
            ("8x16", 8, 16, 19.05, 38.10),
        ):
            with self.subTest(panel=tag):
                data = arrays[tag]
                self.assertEqual((data["num_rows"], data["num_cols"], data["nt"]),
                                 (rows, cols, rows * cols))
                self.assertEqual(data["pilot_overhead_rp50_pct"], rp50)
                self.assertEqual(data["pilot_overhead_rp100_pct"], rp100)
                self.assertGreater(data["gbm_train_los_sanity_pct"], 90.)

    def test_net_gross_and_oracle_se_bounds_and_pilot_tax(self):
        for tag, data in self.arrays().items():
            for gps in ("clean_gps", "noisy_gps_2m"):
                results = data[gps]
                oracle = results["oracle_se"]
                self.assertTrue(math.isfinite(oracle) and oracle > 0.,
                                f"{tag}/{gps} oracle={oracle}")
                for method, metrics in results.items():
                    if method == "oracle_se":
                        continue
                    net, gross, overhead = (metrics[k] for k in
                                            ("net_se_all", "gross_se_all", "overhead_pct"))
                    with self.subTest(panel=tag, gps=gps, method=method, invariant="SE bounds"):
                        self.assertTrue(all(math.isfinite(x) for x in (net, gross, overhead)))
                        self.assertTrue(0 <= net <= gross <= oracle + 1e-3,
                                        f"net={net}, gross={gross}, oracle={oracle}")
                        self.assertTrue(0 <= overhead <= 100, f"overhead={overhead}%")
                    with self.subTest(panel=tag, gps=gps, method=method, invariant="pilot tax"):
                        self.assertAlmostEqual(net, gross * (1 - overhead / 100),
                                               delta=0.02)

    def test_noisy_gps_oracle_and_hybrid_advantage_scale(self):
        arrays = self.arrays()
        tags = ("4x8", "8x8", "8x16")
        oracles, leads = [], []
        for tag in tags:
            noisy = arrays[tag]["noisy_gps_2m"]
            oracles.append(noisy["oracle_se"])
            hybrid = noisy["hybrid_mgap_gpsaug"]
            for baseline in ("always_pilot_rp50", "always_pilot_rp100"):
                with self.subTest(panel=tag, baseline=baseline):
                    self.assertGreater(hybrid["net_se_all"], noisy[baseline]["net_se_all"])
            leads.append(hybrid["net_pct_all"] - noisy["always_pilot_rp100"]["net_pct_all"])
        for index in (1, 2):
            with self.subTest(panel=tags[index], metric="oracle SE"):
                self.assertGreater(oracles[index], oracles[index - 1],
                                   f"oracle SE by panel: {oracles}")
            with self.subTest(panel=tags[index], metric="net percent-Oracle lead"):
                self.assertGreater(leads[index], leads[index - 1],
                                   f"net percent-Oracle lead by panel: {leads}")


if __name__ == "__main__":
    unittest.main()
