"""Black-box contracts for core physical-layer metrics, pilots, and models."""

import unittest

import numpy as np
import torch

from config import NC, NS, NT
from models.integrate import IntegrationNet
from models.radio_map import RadioMapNet
from models.reduced_pilot import ReducedPilotNet
from utils.data_helpers import mask_pilots, pilot_cell_indices, split_indices
from utils.metrics import (
    SELoss,
    add_error,
    add_fading,
    cal_opt_SE,
    cal_SE,
    normalise_V,
    normalise_loc,
)


NOISE = 0.5
ETAS = (100, 75, 50, 25)


def analytic_channel():
    # Unequal per-user and per-tone power exposes incorrect reduction axes.
    amplitude = np.stack([np.linspace(0.5, 1.5, NC), np.linspace(1.5, 3., NC)])
    h = np.zeros((2, NC, 1, NT), dtype=np.complex64)
    h[..., 0, 0] = amplitude
    h[..., 0, 1] = 1j * amplitude
    return h, amplitude


def unit_beam(*coefficients):
    v = np.zeros((2, NC, NT, 1), dtype=np.complex64)
    v[:, :, :len(coefficients), 0] = coefficients
    return v


def tone_phase():
    return np.exp(1j * np.linspace(-2.7, 2.7, 2 * NC)).reshape(2, NC, 1, 1)


class BeamNormalisationSpec(unittest.TestCase):
    def test_unit_norm_and_scale_invariance_in_both_layouts(self):
        h, _ = analytic_channel()
        beam = h.conj().swapaxes(-1, -2)
        expected = unit_beam(1 / np.sqrt(2), -1j / np.sqrt(2))
        beam[-1, -1] = 0
        expected[-1, -1] = 0
        scales = np.geomspace(1e-5, 1e3, 2 * NC).astype(np.float32).reshape(2, NC, 1, 1)
        for layout in ("column", "flat"):
            for label, source in (("original", beam), ("rescaled", beam * scales)):
                with self.subTest(layout=layout, scale=label):
                    trial = source if layout == "column" else source[..., 0]
                    actual = normalise_V(trial.copy())
                    self.assertEqual(actual.shape, trial.shape)
                    self.assertTrue(np.isfinite(actual).all(), "zero beam must remain finite")
                    columns = actual if layout == "column" else actual[..., None]
                    norms = np.linalg.norm(columns[..., 0], axis=-1)
                    nonzero_norms = norms[expected[..., 0, 0] != 0]
                    np.testing.assert_allclose(
                        nonzero_norms, 1., atol=3e-6, rtol=0,
                        err_msg=f"nonzero beam norm range "
                                f"[{nonzero_norms.min():.10f}, {nonzero_norms.max():.10f}]",
                    )
                    np.testing.assert_allclose(columns, expected, atol=3e-6, rtol=0)


class SpectralEfficiencySpec(unittest.TestCase):
    def test_exact_shannon_rates_and_oracle_bounds(self):
        h, amplitude = analytic_channel()
        expected_oracle = np.log2(1 + 2 * amplitude ** 2 / NOISE).mean(axis=1)
        oracle = cal_opt_SE(h, NOISE)
        self.assertEqual(oracle.shape, (2,))
        np.testing.assert_allclose(oracle, expected_oracle, atol=3e-6, rtol=0)
        cases = (
            ("single port", unit_beam(1.), np.log2(1 + amplitude ** 2 / NOISE).mean(axis=1)),
            ("MRT", unit_beam(1 / np.sqrt(2), -1j / np.sqrt(2)), expected_oracle),
            ("orthogonal", unit_beam(1 / np.sqrt(2), 1j / np.sqrt(2)), np.zeros(2)),
        )
        for label, beam, expected in cases:
            with self.subTest(beam=label):
                actual = cal_SE(h, beam, NOISE)
                self.assertEqual(actual.shape, (2,))
                np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=0)
                self.assertTrue(np.all((actual >= 0) & (actual <= oracle + 3e-6)),
                                f"SE={actual}, oracle={oracle}")

    def test_random_complex_unit_beams_obey_oracle_bound(self):
        rng = np.random.default_rng(23)
        h = rng.normal(size=(7, NC, 1, NT)) + 1j * rng.normal(size=(7, NC, 1, NT))
        beam = rng.normal(size=(7, NC, NT, 1)) + 1j * rng.normal(size=(7, NC, NT, 1))
        beam /= np.linalg.norm(beam, axis=2, keepdims=True)
        actual, oracle = cal_SE(h, beam, NOISE), cal_opt_SE(h, NOISE)
        self.assertTrue(np.all((actual >= 0) & (actual <= oracle + 3e-6)),
                        f"SE={actual}, oracle={oracle}")

    def test_independent_channel_and_beam_phase_invariance(self):
        h, _ = analytic_channel()
        beam = unit_beam(1 / np.sqrt(2), 1 / np.sqrt(2))
        expected = cal_SE(h, beam, NOISE)
        phase = tone_phase()
        for label, channel, v in (("channel", h * phase, beam), ("beam", h, beam * phase)):
            with self.subTest(rotated=label):
                np.testing.assert_allclose(cal_SE(channel, v, NOISE), expected, atol=3e-6, rtol=0)
        np.testing.assert_allclose(cal_opt_SE(h * phase, NOISE), cal_opt_SE(h, NOISE),
                                   atol=3e-6, rtol=0)

    def test_se_loss_agrees_with_shannon_and_has_finite_gradients(self):
        h, amplitude = analytic_channel()
        v = unit_beam(1.)  # Exact gain amplitude**2 regardless of nonzero beam scale.
        phase = tone_phase().astype(np.complex64)
        scales = np.geomspace(1e-5, 1e3, 2 * NC).astype(np.float32).reshape(2, NC, 1, 1)
        analytic = -np.log2(1 + amplitude ** 2 / NOISE).mean()
        for label, channel, beam in (
            ("unit", h, v), ("channel phase", h * phase, v),
            ("beam phase", h, v * phase), ("beam scaling", h, v * scales),
        ):
            with self.subTest(transform=label):
                trial = torch.tensor(beam, dtype=torch.complex64, requires_grad=True)
                actual = SELoss(NOISE)(torch.from_numpy(channel), trial)
                self.assertEqual(actual.shape, torch.Size([]))
                self.assertTrue(torch.isfinite(actual).item(), f"loss={actual.item()}")
                actual.backward()
                self.assertIsNotNone(trial.grad)
                self.assertTrue(torch.isfinite(trial.grad).all().item(), "beam gradient not finite")
                with self.subTest(reference="analytic Shannon loss"):
                    self.assertAlmostEqual(actual.item(), analytic, delta=4e-6)
                with self.subTest(reference="cal_SE with normalise_V"):
                    expected = -cal_SE(channel, normalise_V(beam.copy()), NOISE).mean()
                    self.assertAlmostEqual(actual.item(), expected, delta=4e-6)


class ChannelAndLocationSpec(unittest.TestCase):
    def test_fading_zero_returns_an_exact_copy_and_negative_is_rejected(self):
        h, _ = analytic_channel()
        before = h.copy()
        actual = add_fading(h, 0., seed=4)
        np.testing.assert_array_equal(actual, before)
        self.assertFalse(np.shares_memory(actual, h))
        with self.assertRaises(ValueError):
            add_fading(h, -0.1, seed=4)
        np.testing.assert_array_equal(h, before)

    def test_fading_added_and_total_power_follow_each_users_input_power(self):
        h = np.empty((2048, NC, 1, NT), dtype=np.complex64)
        h[:1024] = 1 + 1j
        h[1024:] = 3 - 2j
        before = h.copy()
        k = 0.6
        faded = add_fading(h, k, seed=321)
        self.assertEqual(faded.shape, h.shape)
        self.assertTrue(np.isfinite(faded).all())
        np.testing.assert_array_equal(faded, add_fading(h, k, seed=321))
        np.testing.assert_array_equal(h, before)
        input_power = np.mean(np.abs(before) ** 2, axis=(1, 2, 3))
        scatter_power = np.mean(np.abs(faded - before) ** 2, axis=(1, 2, 3))
        total_power = np.mean(np.abs(faded) ** 2, axis=(1, 2, 3))
        for level, group in (("low", slice(0, 1024)), ("high", slice(1024, None))):
            for label, power, expected in (("added", scatter_power, k),
                                           ("total", total_power, 1 + k)):
                with self.subTest(input_power=level, output_power=label):
                    self.assertAlmostEqual(np.mean(power[group] / input_power[group]),
                                           expected, delta=0.02)

    def test_position_error_has_radial_rms_and_preserves_input(self):
        loc = np.broadcast_to([31., -260.], (40_000, 2)).copy()
        before = loc.copy()
        np.testing.assert_array_equal(add_error(loc, 0., seed=7), before)
        std_m = 4.
        actual = add_error(loc, std_m, seed=7)
        self.assertEqual(actual.shape, loc.shape)
        np.testing.assert_array_equal(loc, before)
        offset = actual - before
        radial_rms = np.sqrt(np.mean(np.sum(offset ** 2, axis=1)))
        with self.subTest(metric="radial RMS (m)"):
            self.assertAlmostEqual(radial_rms, std_m, delta=0.08)
        with self.subTest(metric="per-axis standard deviation (m)"):
            np.testing.assert_allclose(offset.std(axis=0), std_m / np.sqrt(2), atol=0.06, rtol=0)

    def test_location_normalisation_and_malformed_bounds(self):
        bounds = np.array([[-10., -260.], [30., -180.]])
        loc = np.array([[-10., -260.], [30., -180.], [0., -220.], [20., -240.]])
        expected = np.array([[0., 0.], [1., 1.], [0.25, 0.5], [0.75, 0.25]])
        for label, real_bounds in (("explicit", bounds), ("inferred", None)):
            with self.subTest(bounds=label):
                actual = normalise_loc(loc, real_bounds)
                self.assertEqual(actual.shape, loc.shape)
                np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0)
        for malformed in (np.zeros(4), np.zeros((2, 3)), np.zeros((1, 2))):
            with self.subTest(bounds_shape=malformed.shape), self.assertRaises(ValueError):
                normalise_loc(loc, malformed)


class SplitAndPilotSpec(unittest.TestCase):
    def test_disjoint_complete_and_reproducible_splits_with_optional_training_cap(self):
        n = 200
        for cap in (None, 17):
            with self.subTest(n_train=cap):
                kwargs = dict(test_size=0.2, val_size=0.1, random_state=37, n_train=cap)
                parts = split_indices(n, **kwargs)
                self.assertEqual(len(parts), 3)
                for index, (part, repeat) in enumerate(zip(parts, split_indices(n, **kwargs))):
                    self.assertEqual(part.ndim, 1)
                    self.assertTrue(np.issubdtype(part.dtype, np.integer))
                    self.assertGreater(len(part), 0, f"split {index} is empty")
                    self.assertTrue(np.all((part >= 0) & (part < n)), f"split {index} out of range")
                    np.testing.assert_array_equal(part, repeat)
                all_indices = np.concatenate(parts)
                self.assertEqual(len(np.unique(all_indices)), len(all_indices),
                                 "duplicate membership within or across train/val/test")
                if cap is None:
                    np.testing.assert_array_equal(np.sort(all_indices), np.arange(n))
                else:
                    self.assertLessEqual(len(parts[0]), cap)

    def test_pilot_mask_keeps_exact_fraction_and_does_not_mutate(self):
        csi = np.ones((3, NT), dtype=np.complex64)
        for eta in ETAS:
            with self.subTest(eta=eta):
                trial = csi.copy()
                masked = mask_pilots(trial, eta)
                self.assertEqual(masked.shape, csi.shape)
                self.assertTrue(np.all((masked == 1) | (masked == 0)))
                np.testing.assert_array_equal(np.count_nonzero(masked, axis=1), NT * eta // 100)
                np.testing.assert_array_equal(trial, csi)

    def test_pilot_cell_active_count_and_exact_cdm_pairing(self):
        for eta in ETAS:
            with self.subTest(eta=eta):
                ant, subcarrier, symbol, active = pilot_cell_indices(eta)
                for arr in (ant, subcarrier, symbol, active):
                    self.assertEqual(arr.shape, (32,))
                self.assertEqual(active.dtype, np.bool_)
                np.testing.assert_array_equal(np.sort(ant), np.arange(NT))
                for label, indices, bound in (("subcarrier", subcarrier, NC), ("symbol", symbol, NS)):
                    self.assertTrue(np.issubdtype(indices.dtype, np.integer))
                    self.assertTrue(np.all((indices >= 0) & (indices < bound)),
                                    f"{label} indexes out of [0, {bound}): {indices}")
                self.assertEqual(int(active.sum()), round(32 * eta / 100))
                cells = np.column_stack([subcarrier[active], symbol[active]])
                occupied, count = np.unique(cells, axis=0, return_counts=True)
                bad = occupied[count != 2].tolist()
                self.assertFalse(bad, f"CDM cells {bad} have counts {count[count != 2].tolist()}; "
                                      "expected exactly 2 active ports per cell")

    def test_invalid_pilot_densities_are_rejected(self):
        csi = np.ones((1, NT), dtype=np.complex64)
        for eta in (0, 33, 125):
            with self.subTest(eta=eta, api="mask_pilots"), self.assertRaises(ValueError):
                mask_pilots(csi, eta)
            with self.subTest(eta=eta, api="pilot_cell_indices"), self.assertRaises(ValueError):
                pilot_cell_indices(eta)


class CoreModelSpec(unittest.TestCase):
    def check_forward_backward(self, model_class, shape):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(49)
            model = model_class(Nc=NC, Nt=NT)
            x = torch.randn(*shape, dtype=torch.float32, requires_grad=True)
            result = model(x)
            self.assertEqual(result.shape, (shape[0], NC, NT, 1))
            self.assertEqual(result.dtype, torch.complex64)
            self.assertTrue(torch.isfinite(result).all().item(), "nonfinite beam output")
            result[..., 0, 0].real.mean().backward()
            self.assertIsNotNone(x.grad, "input gradient missing")
            self.assertTrue(torch.isfinite(x.grad).all().item(), "nonfinite input gradient")
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all().item(), name)

    def test_radio_map(self):
        self.check_forward_backward(RadioMapNet, (2, 2))

    def test_reduced_pilot_both_layouts(self):
        for shape in ((2, NC, NT, 2), (2, 2, NC, NT)):
            with self.subTest(input_shape=shape):
                self.check_forward_backward(ReducedPilotNet, shape)

    def test_integration_both_layouts(self):
        for shape in ((2, NC, NT, 4), (2, 4, NC, NT)):
            with self.subTest(input_shape=shape):
                self.check_forward_backward(IntegrationNet, shape)


if __name__ == "__main__":
    unittest.main()
