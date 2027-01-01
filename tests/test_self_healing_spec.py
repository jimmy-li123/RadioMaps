"""Black-box invariants for the two-timescale self-healing radio map."""

import json
import math
from pathlib import Path
import unittest

import numpy as np
import torch

from config import NC, NT
from scripts.experiments.ablate_sf_radio_map import FourierRadioMapNet
from scripts.experiments.evaluate_sf_self_healing import (
    OVERHEAD_100,
    CovSELoss,
    OnlineEWMAField,
    beam_snr_db,
    block_dominant_angle,
    consolidate_fourier_rm,
    eig_concentration_pct,
    h_to_cov,
    top_eig_beam,
)
from utils.metrics import cal_SE, cal_opt_SE


ROOT = Path(__file__).resolve().parents[1]
NOISE = 0.5
IDENTITY = np.eye(NT, dtype=np.complex64)


def flat_channel(row):
    return np.broadcast_to(row, (1, NC, 1, NT)).astype(np.complex64).copy()


def complex_row():
    return IDENTITY[0] + (0.25 + 0.75j) * IDENTITY[1]


def transmit_cov(row):
    return np.outer(row.conj(), row)


class CovSELossSpec(unittest.TestCase):
    def test_shannon_loss_and_independent_phase_and_scale(self):
        # Two batches and alternating subcarriers isolate both averaging axes.
        covariance = np.stack([2 * IDENTITY, 4 * transmit_cov(IDENTITY[0])])
        beam = np.broadcast_to(IDENTITY[0, :, None], (2, NC, NT, 1)).copy()
        beam[:, 1::2, :, 0] = IDENTITY[1]
        expected = -(2 * math.log2(5) + math.log2(9)) / 4
        phases = np.linspace(-2, 2, 2 * NC).reshape(2, NC, 1, 1)
        scales = np.geomspace(1e-5, 1e3, 2 * NC).reshape(2, NC, 1, 1)
        for label, trial in (
            ("unit", beam),
            ("phase", beam * np.exp(1j * phases)),
            ("scale", beam * scales),
        ):
            with self.subTest(transform=label):
                actual = CovSELoss(NOISE)(
                    torch.from_numpy(covariance), torch.tensor(trial, dtype=torch.complex64)
                )
                self.assertEqual(actual.shape, torch.Size([]))
                self.assertAlmostEqual(actual.item(), expected, delta=2e-6)

    def test_rank_one_matches_channel_se(self):
        row = complex_row()
        channel = flat_channel(row)
        column = (IDENTITY[0] + 1j * IDENTITY[1]) / np.sqrt(2)
        beam = np.broadcast_to(column[:, None], (1, NC, NT, 1)).copy()
        expected = -cal_SE(channel, beam, NOISE).mean()
        actual = CovSELoss(NOISE)(
            torch.tensor(transmit_cov(row)[None], dtype=torch.complex64),
            torch.tensor(beam, dtype=torch.complex64),
        )
        self.assertAlmostEqual(actual.item(), expected, delta=2e-6)

    def test_zero_and_near_singular_psd_have_finite_gradients(self):
        row = complex_row()
        beam = torch.from_numpy(flat_channel(row).conj().swapaxes(-1, -2))
        for label, matrix in (
            ("zero", 0 * IDENTITY),
            ("near-singular", transmit_cov(row) + 1e-12 * IDENTITY),
        ):
            with self.subTest(matrix=label):
                trial = beam.clone().requires_grad_()
                loss = CovSELoss(NOISE)(torch.from_numpy(matrix[None]), trial)
                self.assertTrue(torch.isfinite(loss).item(), f"loss={loss.item()}")
                if label == "zero":
                    self.assertEqual(loss.item(), 0.0)
                loss.backward()
                self.assertIsNotNone(trial.grad)
                self.assertTrue(torch.isfinite(trial.grad).all().item(), f"grad={trial.grad}")


class EWMAFieldSpec(unittest.TestCase):
    def test_floor_keys_and_centres_in_metres(self):
        field = OnlineEWMAField()
        for xy, key, centre in (
            ((-0.001, -2.0), (-1, -1), (-1.0, -1.0)),
            ((2.0, -2.001), (1, -2), (3.0, -3.0)),
            ((0.0, 3.999), (0, 1), (1.0, 3.0)),
            ((1.0, -259.999), (0, -130), (1.0, -259.0)),
            ((1.0, -260.0), (0, -130), (1.0, -259.0)),
            ((1.0, -260.001), (0, -131), (1.0, -261.0)),
        ):
            with self.subTest(xy=xy):
                self.assertEqual(field.key(np.array(xy)), key)
                np.testing.assert_array_equal(field.center(key), centre)

    def test_empty_and_unvisited_cells_remain_sparse(self):
        field = OnlineEWMAField(tau_mem=None)
        cell = np.array([1.0, 1.0])
        self.assertEqual(field.query(cell, 0), (None, None, 0.0, False, math.inf))
        field.update(cell, IDENTITY, 8.0, 0)
        matrix, snr, weight, dirty, age = field.query(cell, 0)
        np.testing.assert_allclose(matrix, IDENTITY, atol=1e-7)
        self.assertEqual((snr, weight, dirty, age), (8.0, 1.0, True, 0.0))
        self.assertEqual(field.query(np.array([101.0, 1.0]), 1),
                         (None, None, 0.0, False, math.inf))
        field.query(np.array([3.0, 1.0]), 1)  # Unvisited, but sees a populated neighbour.
        _, _, keys = field.export_training_cells(w_min=0.1, t_now=1)
        self.assertCountEqual(keys, [(0, 0)])

    def test_irregular_arrivals_match_closed_form_at_and_after_last_update(self):
        xy = np.array([1.0, 1.0])
        times = np.array([0.0, 0.7, 4.3])
        weights = np.array([0.5, 2.0, 1.25])
        snrs = np.array([-8.0, 2.0, 15.0])
        covariances = np.stack([transmit_cov(row) for row in
                                (IDENTITY[0], complex_row(), 2 * IDENTITY[2])])
        for tau, obs_weights in ((2.75, weights), (None, np.ones(3))):
            field = OnlineEWMAField(tau_mem=tau)
            for t, w, s, r in zip(times, obs_weights, snrs, covariances):
                field.update(xy, r, s, t, weight=w)
            for now in (4.3, 6.1):
                with self.subTest(tau=tau, now=now):
                    mass = obs_weights if tau is None else obs_weights * np.exp(-(now - times) / tau)
                    r, s, w, dirty, age = field.query(xy, now)
                    np.testing.assert_allclose(
                        r, np.average(covariances, axis=0, weights=mass), atol=2e-6
                    )
                    self.assertAlmostEqual(s, np.average(snrs, weights=mass), delta=2e-6)
                    self.assertAlmostEqual(w, mass.sum(), delta=2e-6)
                    self.assertTrue(dirty)
                    self.assertAlmostEqual(age, now - times[-1], delta=1e-7)

    def test_late_update_does_not_amplify_previous_mass(self):
        xy = np.array([1., -259.])
        tau, latest, late = 2., 10., 1.
        field = OnlineEWMAField(tau_mem=tau)
        field.update(xy, IDENTITY, -5., latest)
        field.update(xy, 2 * IDENTITY, 5., late)
        # Query no earlier than either update. The old unit mass can retain
        # at most 1 and the late observation can add at most another 1.
        _, _, weight, _, _ = field.query(xy, latest)
        self.assertTrue(math.isfinite(weight), f"late-update effective weight={weight}")
        self.assertGreater(weight, 0.)
        self.assertLessEqual(weight, 2. + 2e-6,
                             f"prior mass was amplified after dt={late - latest}")

    def test_gaussian_blend_continuity_and_hard_stencil_cutoff(self):
        field = OnlineEWMAField(tau_mem=None)
        field.update(np.array([1., 1.]), IDENTITY, -5., 0, weight=2.)
        field.update(np.array([3., 1.]), 3 * IDENTITY, 10., 1)
        eps = 1e-6
        left = field.query(np.array([2. - eps, 1.]), 2)
        right = field.query(np.array([2. + eps, 1.]), 2)
        for side, (r, s, w, dirty, age) in (("left", left), ("right", right)):
            with self.subTest(side=side):
                np.testing.assert_allclose(r, (5 / 3) * IDENTITY, atol=2e-6)
                self.assertAlmostEqual(s, 0., delta=4e-6)
                self.assertAlmostEqual(w, 3 * math.exp(-1 / 8), delta=1e-6)
                self.assertTrue(dirty)
                self.assertEqual(age, 1.)
        np.testing.assert_allclose(left[0], right[0], atol=2e-6)
        self.assertAlmostEqual(left[1], right[1], delta=6e-6)
        field.update(np.array([5., 1.]), 1000 * IDENTITY, 80., 2, weight=100.)
        r, s, w, dirty, age = field.query(np.array([2. - eps, 1.]), 2)
        np.testing.assert_array_equal(r, left[0])
        self.assertEqual((s, w, dirty, age), left[1:])

    def test_export_and_consolidation_use_neighbourhood_mass(self):
        field = OnlineEWMAField(tau_mem=None)
        row_cov = transmit_cov(complex_row())
        field.update(np.array([1., 1.]), row_cov, 4., 1)
        field.update(np.array([3., 1.]), IDENTITY, 8., 1)
        field.update(np.array([21., 1.]), IDENTITY, 8., 1)
        xy, covs, keys = field.export_training_cells(w_min=1.5, t_now=2.)
        self.assertCountEqual(keys, [(0, 0), (1, 0)])
        self.assertEqual(xy.shape, (2, 2))
        self.assertEqual(covs.shape, (2, NT, NT))
        for centre, cov, key in zip(xy, covs, keys):
            np.testing.assert_array_equal(centre, [2 * key[0] + 1, 1])
            other = math.exp(-0.5)
            expected = ((row_cov + other * IDENTITY) if key == (0, 0)
                        else (IDENTITY + other * row_cov)) / (1 + other)
            np.testing.assert_allclose(cov, expected, atol=2e-6)
            self.assertTrue(np.isfinite(cov).all())
            np.testing.assert_allclose(cov, cov.conj().T, atol=1e-7)
            self.assertGreaterEqual(np.linalg.eigvalsh(cov).min(), -1e-6)
        field.mark_consolidated(w_min=1.5, t_now=2.)
        for position, expected_dirty in ((1., False), (3., False), (21., True)):
            with self.subTest(x=position):
                self.assertEqual(field.query(np.array([position, 1.]), 2.)[3],
                                 expected_dirty)


class NeighborhoodResetSpec(unittest.TestCase):
    KEY = (-3, 4)
    OBS = transmit_cov(complex_row())
    SNR_DB = 13.5
    NOW = 9.25

    def centre(self, field, dx=0, dy=0):
        return field.center((self.KEY[0] + dx, self.KEY[1] + dy))

    def assert_fresh_reset(self, field, dirty):
        r, s, w, actual_dirty, age = field.query(self.centre(field), self.NOW)
        np.testing.assert_allclose(r, self.OBS, atol=2e-6, rtol=0)
        self.assertEqual((s, w, actual_dirty, age), (self.SNR_DB, 1.0, dirty, 0.0))

    def test_default_reset_replaces_centre_and_removes_all_dirty_neighbours(self):
        field = OnlineEWMAField(tau_mem=None)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                field.update(self.centre(field, dx, dy), IDENTITY, -8., 2., weight=4.)
        field.reset_neighborhood(
            self.centre(field) + np.array([0.25, -0.4]), self.OBS, self.SNR_DB, self.NOW
        )
        self.assert_fresh_reset(field, dirty=True)
        _, _, keys = field.export_training_cells(w_min=0.1, t_now=self.NOW)
        self.assertCountEqual(keys, [self.KEY])

    def test_revert_to_base_with_no_prior_centre_leaves_clean_fresh_observation(self):
        field = OnlineEWMAField(tau_mem=None)
        field.update(self.centre(field, dx=1), IDENTITY, -8., 2., weight=4.)
        field.reset_neighborhood(self.centre(field), self.OBS, self.SNR_DB, self.NOW,
                                 revert_to_base=True)
        self.assert_fresh_reset(field, dirty=False)
        _, _, keys = field.export_training_cells(w_min=0.1, t_now=self.NOW)
        self.assertCountEqual(keys, [self.KEY])

    def test_reset_can_seed_an_empty_field(self):
        for revert in (False, True):
            with self.subTest(revert_to_base=revert):
                field = OnlineEWMAField()
                field.reset_neighborhood(self.centre(field), self.OBS, self.SNR_DB, self.NOW,
                                         revert_to_base=revert)
                self.assert_fresh_reset(field, dirty=not revert)

    def test_reset_preserves_clean_diagonal_and_dirty_cells_outside_stencil(self):
        field = OnlineEWMAField(tau_mem=None)
        field.update(self.centre(field, 1, 1), 2 * IDENTITY, -6., 1., weight=3.)
        field.mark_consolidated(w_min=2., t_now=1.)
        self.assertFalse(field.query(self.centre(field, 1, 1), 1.)[3])
        field.update(self.centre(field, -1, 1), 7 * IDENTITY, -12., 2., weight=4.)
        outside = ((-2, 0, -3, 0), (0, 2, 0, 3))
        for dx, dy, _, _ in outside:
            field.update(self.centre(field, dx, dy), 5 * IDENTITY, 7., 3., weight=4.)
        field.reset_neighborhood(self.centre(field), self.OBS, self.SNR_DB, self.NOW,
                                 revert_to_base=True)

        with self.subTest(invariant="sparse membership"):
            _, _, keys = field.export_training_cells(w_min=0.1, t_now=self.NOW)
            kx, ky = self.KEY
            self.assertCountEqual(keys, [self.KEY, (kx + 1, ky + 1), (kx - 2, ky), (kx, ky + 2)])
        with self.subTest(invariant="retained clean neighbour contributes original data"):
            # A diagonal offset of (2 m, 2 m) gives g = exp(-8 / (2 * 2**2)).
            mass = 3 * math.exp(-1)
            r, s, w, dirty, age = field.query(self.centre(field), self.NOW)
            np.testing.assert_allclose(r, (self.OBS + mass * 2 * IDENTITY) / (1 + mass),
                                       atol=2e-6, rtol=0)
            self.assertAlmostEqual(s, (self.SNR_DB - 6 * mass) / (1 + mass), delta=2e-6)
            self.assertAlmostEqual(w, 1 + mass, delta=2e-6)
            self.assertEqual((dirty, age), (False, 0.0))
        for dx, dy, qx, qy in outside:
            with self.subTest(outside_offset=(dx, dy)):
                # From one cell farther out, the preserved entry is the only contributor.
                r, s, w, dirty, age = field.query(self.centre(field, qx, qy), self.NOW)
                np.testing.assert_allclose(r, 5 * IDENTITY, atol=2e-6, rtol=0)
                self.assertAlmostEqual(w, 4 * math.exp(-0.5), delta=2e-6)
                self.assertAlmostEqual(s, 7., delta=2e-6)
                self.assertEqual((dirty, age), (True, self.NOW - 3.))


class BeamUtilitiesSpec(unittest.TestCase):
    def test_pilot_overhead_fraction(self):
        self.assertAlmostEqual(OVERHEAD_100, 16 / 168, delta=1e-10)

    def test_covariance_convention_frequency_average_and_phase_invariance(self):
        h = np.concatenate([flat_channel(complex_row()), flat_channel(IDENTITY[3])])
        h[0, 1::2, 0, :] = 2j * IDENTITY[2]
        expected = np.stack([
            (transmit_cov(complex_row()) + 4 * transmit_cov(IDENTITY[2])) / 2,
            transmit_cov(IDENTITY[3]),
        ])
        phase = np.exp(1j * np.linspace(-3, 3, 2 * NC)).reshape(2, NC, 1, 1)
        for label, channel in (("original", h), ("rotated", (h * phase).astype(h.dtype))):
            with self.subTest(channel=label):
                r = h_to_cov(channel)
                self.assertEqual(r.shape, (2, NT, NT))
                np.testing.assert_allclose(r, expected, atol=2e-6)
                np.testing.assert_allclose(r, r.conj().swapaxes(-1, -2), atol=1e-7)
                self.assertGreaterEqual(np.linalg.eigvalsh(r).min(), -1e-6)

    def test_top_eigenbeam_reaches_oracle_and_ignores_white_noise(self):
        row = complex_row()
        r = transmit_cov(row)
        h = flat_channel(row)[:, :5]
        expected = cal_opt_SE(h, NOISE)
        mrt = row.conj() / np.linalg.norm(row)
        for white_power in (0.0, 3.0):
            with self.subTest(white_power=white_power):
                v = top_eig_beam(r + white_power * IDENTITY, nc=5)
                self.assertEqual(v.shape, (1, 5, NT, 1))
                np.testing.assert_allclose(np.linalg.norm(v, axis=2), 1., atol=2e-6)
                np.testing.assert_allclose(cal_SE(h, v, NOISE), expected, atol=2e-6)
                # Eigenvectors are defined up to a unit complex phase.
                np.testing.assert_allclose(np.abs(v[0, :, :, 0] @ mrt.conj()), 1., atol=2e-6)

    def test_eigenvalue_concentration(self):
        for label, r, expected in (
            ("missing", None, 0.),
            ("zero", 0 * IDENTITY, 0.),
            ("isotropic", 3 * IDENTITY, 100 / NT),
            ("rank one", transmit_cov(complex_row()), 100.),
            ("small nonzero rank one", 1e-12 * transmit_cov(complex_row()), 100.),
        ):
            with self.subTest(covariance=label):
                actual = eig_concentration_pct(r)
                self.assertGreaterEqual(actual, 0.)
                self.assertLessEqual(actual, 100.)
                self.assertAlmostEqual(actual, expected, delta=2e-5)

    def test_post_beamforming_power_to_db_and_phase(self):
        row = complex_row()
        h = flat_channel(row)
        v = flat_channel(row / np.linalg.norm(row)).conj().swapaxes(-1, -2)
        expected = 10 * math.log10(1.625 / NOISE)
        phase = np.exp(1j * np.linspace(-2, 2, NC)).reshape(1, NC, 1, 1)
        for label, h_trial, v_trial in (("original", h, v), ("rotated", h * phase, v / phase)):
            with self.subTest(channel=label):
                self.assertAlmostEqual(beam_snr_db(h_trial, v_trial, NOISE),
                                       expected, delta=2e-6)
        self.assertAlmostEqual(beam_snr_db(h * phase, v, NOISE), expected, delta=2e-6)

    def test_angle_blocking_removes_one_ray_and_preserves_input(self):
        # Half-wavelength ULA, broadside and the orthogonal direction at u=0.5.
        strong = np.ones(NT, dtype=np.complex64) / np.sqrt(NT)
        weak = (1j ** np.arange(NT)).astype(np.complex64) / np.sqrt(NT)
        c = np.exp(1j * np.arange(NC))[:, None, None]
        h = np.concatenate([flat_channel(strong) * c,
                            flat_channel(strong + 0.3 * weak),
                            flat_channel(strong + 0.3 * weak) * c]).astype(np.complex64)
        gbm = np.concatenate([flat_channel(strong), flat_channel(weak), flat_channel(strong)])
        gbm = gbm.conj().swapaxes(-1, -2)
        before = h.copy()
        blocked = block_dominant_angle(h, np.array([True, False, True]), gbm)
        self.assertEqual(blocked.shape, h.shape)
        np.testing.assert_array_equal(h, before)
        input_power = np.sum(np.abs(before) ** 2, axis=(1, 2, 3))
        output_power = np.sum(np.abs(blocked) ** 2, axis=(1, 2, 3))
        for case in range(3):
            with self.subTest(nonincrease=case):
                self.assertLessEqual(output_power[case], input_power[case] + 2e-6)
        with self.subTest(ray="pure LoS"):
            self.assertLess(output_power[0] / input_power[0], 1e-10)
        for case in (1, 2):
            with self.subTest(ray=("NLoS" if case == 1 else "mixed LoS")):
                residual = blocked[case, :, 0]
                strong_power = np.abs(residual @ strong.conj()) ** 2
                weak_power = np.abs(residual @ weak.conj()) ** 2
                np.testing.assert_allclose(strong_power, 0., atol=1e-8)
                np.testing.assert_allclose(weak_power, 0.09, atol=2e-6)
                self.assertAlmostEqual(output_power[case], NC * 0.09, delta=2e-5)

    def test_off_grid_nlos_ray_loses_at_least_ninety_percent_of_power(self):
        # Midpoint for a uniform 361-point spatial-frequency grid on [-1, 1].
        # The second angle also avoids integer and half-degree angle grids.
        for u in (1 / 360, math.sin(math.radians(17.35))):
            with self.subTest(direction_cosine=u):
                steering = np.exp(1j * np.pi * u * np.arange(NT)) / np.sqrt(NT)
                h = flat_channel(steering)
                before = h.copy()
                gbm = flat_channel(IDENTITY[0]).swapaxes(-1, -2)
                blocked = block_dominant_angle(h, np.array([False]), gbm)
                self.assertEqual(blocked.shape, h.shape)
                np.testing.assert_array_equal(h, before)
                power_ratio = np.sum(np.abs(blocked) ** 2) / np.sum(np.abs(before) ** 2)
                self.assertTrue(np.isfinite(power_ratio), f"retained power fraction={power_ratio}")
                self.assertLessEqual(power_ratio, 0.10, "retained power fraction")


class ConsolidationSpec(unittest.TestCase):
    def test_empty_validation_field_uses_fallback_for_deploy_gate(self):
        sim_xy = np.array([[1., 1.], [5., 1.], [9., 1.]], dtype=np.float32)
        fallback_xy = np.array([[15., 1.], [19., 1.]], dtype=np.float32)
        bounds = np.array([[0., 0.], [30., 10.]], dtype=np.float32)
        cov = transmit_cov(complex_row())
        sim_cov = np.repeat(cov[None], len(sim_xy), axis=0)
        fallback_cov = np.repeat(cov[None], len(fallback_xy), axis=0)
        probe = torch.from_numpy((fallback_xy - bounds[0]) / (bounds[1] - bounds[0]))
        for n_real in (0, 1):
            with self.subTest(qualified_real_train_cells=n_real), torch.random.fork_rng(devices=[]):
                torch.manual_seed(1)
                base = FourierRadioMapNet().eval()
                train = OnlineEWMAField(tau_mem=None)
                val = OnlineEWMAField(tau_mem=None)
                if n_real:
                    train.update(sim_xy[0], cov, 8., 0., weight=3.)
                with torch.no_grad():
                    before = base(probe).clone()
                result, stats = consolidate_fourier_rm(
                    base, sim_xy, sim_cov, train, val, bounds, NOISE, 2.,
                    fallback_xy, fallback_cov, epochs=2, seed=1,
                )
                self.assertIsInstance(result, FourierRadioMapNet)
                self.assertIn("accepted", stats)
                with torch.no_grad():
                    torch.testing.assert_close(base(probe), before, rtol=0, atol=0)
                    if not stats["accepted"]:
                        torch.testing.assert_close(result.eval()(probe), before, rtol=0, atol=0)
                # With real training observations, the gate must score its
                # candidate on the nonempty fallback and mapped validation sets.
                if n_real:
                    for field in ("old_val_se", "new_val_se", "old_mapped_se", "new_mapped_se"):
                        self.assertIn(field, stats)
                        self.assertTrue(math.isfinite(stats[field]), f"{field}={stats[field]}")
                    if stats["accepted"]:
                        self.assertLessEqual(stats["old_mapped_se"] - stats["new_mapped_se"], 0.10)
                        self.assertFalse(train.query(sim_xy[0], 0.)[3])

    def test_overlap_replacement_base_immutability_and_deploy_gate(self):
        sim_xy = np.array([[0.2, 0.4], [1.8, 1.7], [5., 1.], [9., 1.]], dtype=np.float32)
        bounds = np.array([[0., 0.], [30., 10.]], dtype=np.float32)
        train_xy = np.array([1., 1.], dtype=np.float32)
        val_xy = np.array([[15., 1.]], dtype=np.float32)
        probe_xy = torch.from_numpy(np.concatenate([sim_xy, [train_xy], val_xy]))
        probe_xy = (probe_xy - torch.from_numpy(bounds[0])) / torch.from_numpy(bounds[1] - bounds[0])
        for scenario in ("aligned", "conflicting real covariance"):
            with self.subTest(scenario=scenario), torch.random.fork_rng(devices=[]):
                torch.manual_seed(1)
                base = FourierRadioMapNet().eval()
                with torch.no_grad():
                    before = base(probe_xy).detach().clone()
                state = {k: v.clone() for k, v in base.state_dict().items()}
                simulated = np.repeat(transmit_cov(complex_row())[None], len(sim_xy), axis=0)
                real = (simulated[0] if scenario == "aligned"
                        else 8 * transmit_cov(IDENTITY[5]))
                train = OnlineEWMAField(tau_mem=None)
                val = OnlineEWMAField(tau_mem=None)
                train.update(train_xy, real, 8.0, 0., weight=3.)
                val.update(val_xy[0], real, 8.0, 0., weight=3.)
                result, stats = consolidate_fourier_rm(
                    base, sim_xy, simulated, train, val, bounds, NOISE, 2.,
                    val_xy, real[None].copy(), epochs=2, seed=1,
                )
                self.assertIsInstance(result, FourierRadioMapNet)
                self.assertFalse(base.training)
                for key, value in base.state_dict().items():
                    self.assertTrue(torch.equal(value, state[key]), f"base state mutated: {key}")
                with torch.no_grad():
                    after = result.eval()(probe_xy)
                    torch.testing.assert_close(base(probe_xy), before, rtol=0, atol=0)
                with self.subTest(invariant="deployment"):
                    if stats["accepted"]:
                        drop = stats["old_mapped_se"] - stats["new_mapped_se"]
                        self.assertLessEqual(drop, 0.10, f"mapped SE drop={drop} bps/Hz")
                        self.assertFalse(train.query(train_xy, 0.)[3],
                                         "accepted model left a graduated cell dirty")
                    else:
                        torch.testing.assert_close(after, before, rtol=0, atol=0)
                with self.subTest(invariant="simulated points in real cell replaced"):
                    self.assertEqual(stats["n_real_cells"], 1)
                    self.assertEqual(stats["n_sim_cells"], 2)


class SavedArtefactSpec(unittest.TestCase):
    SUMMARY = "outputs/static/sf_self_healing/summary.json"
    WEB = "web/data/self_healing.json"

    def read_json(self, relative_path):
        path = ROOT / relative_path
        if not path.is_file():
            self.skipTest(f"Saved artefact absent: {relative_path}")

        def reject_constant(value):
            self.fail(f"{relative_path} contains non-JSON numeric constant {value}")

        return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)

    def test_summary_finite_values_and_percentage_ranges(self):
        summary = self.read_json(self.SUMMARY)
        # Public SE fields without the _pct suffix in the summary schema.
        se_fields = {"rm_all", "rm_nlos", "hyb_all", "hyb_nlos",
                     "always_rp100_traffic_all", "always_rp100_traffic_nlos",
                     "fs3_static_no_healing_all", "fs3_static_no_healing_nlos"}

        def check(value, path=()):
            if isinstance(value, dict):
                for key, child in value.items():
                    check(child, (*path, key))
            elif isinstance(value, list):
                for index, child in enumerate(value):
                    check(child, (*path, str(index)))
            elif isinstance(value, (float, int)) and not isinstance(value, bool):
                field = ".".join(path)
                with self.subTest(field=field):
                    self.assertTrue(math.isfinite(value), f"{field}={value}")
                    if path[-1].endswith("_pct") or path[-1] in se_fields:
                        self.assertTrue(0 <= value <= 100, f"{field}={value}; expected [0, 100]")

        check(summary)

    def test_summary_mapped_retention_and_held_out_exam_improvement(self):
        exp = self.read_json(self.SUMMARY)["experiment_1_unseen_street"]
        for variant, record in exp["two_timescale"].items():
            checkpoints = {c["after_pass"]: c for c in record["rm_checkpoints"]}
            for metric in ("rm_all", "rm_nlos", "hyb_all", "hyb_nlos"):
                with self.subTest(variant=variant, mapped_metric=metric):
                    initial = checkpoints[0]["mapped_2m"][metric]
                    final = checkpoints[20]["mapped_2m"][metric]
                    self.assertLess(initial - final, 1.,
                                    f"mapped pass 0={initial}%, pass 20={final}%")
            for metric in ("rm_all", "rm_nlos"):
                with self.subTest(variant=variant, exam_metric=metric):
                    initial = exp["baselines"]["fourier_unhealed_exam_clean"][metric]
                    final = checkpoints[20]["exam_clean"][metric]
                    self.assertGreater(final, initial, f"healed={final}%, unhealed={initial}%")

    def test_summary_full_system_improves_in_both_phases(self):
        variants = self.read_json(self.SUMMARY)["experiment_2_scaffolding_recovery"]["variants"]
        for phase, comparator in (
            ("phase2_healed_scaff", "static_no_healing"),
            ("phase3_recovered", "no_staleness_probe"),
        ):
            with self.subTest(phase=phase, comparator=comparator):
                full = variants["full_self_healing"][phase]["all_pct"]
                other = variants[comparator][phase]["all_pct"]
                self.assertGreater(full, other, f"Full={full}%, {comparator}={other}%")

    def test_exp2_scaffolding_window_counts_and_variant_summaries_agree(self):
        summary = self.read_json(self.SUMMARY)["experiment_2_scaffolding_recovery"]
        web = self.read_json(self.WEB)["scaffolding"]
        variants = {"full_self_healing", "static_no_healing", "no_ewma",
                    "no_s_cell", "no_staleness_probe"}
        expected_passes = list(range(1, 71))
        expected_blocked = [11 <= p <= 40 for p in expected_passes]
        for artefact, data in (("summary", summary), ("web", web)):
            with self.subTest(artefact=artefact):
                self.assertEqual(data["scaffolding_passes"], [11, 40])
        for name, collection in (
            ("summary variants", summary["variants"]), ("web summaries", web["summaries"]),
            ("web curves", web["curves"]), ("web event passes", web["passes_by_variant"]),
        ):
            with self.subTest(collection=name):
                self.assertEqual(set(collection), variants)
        for variant in sorted(variants):
            offline = summary["variants"][variant]
            summary_curve = offline["curves"]
            web_curve = web["curves"][variant]
            web_passes = web["passes_by_variant"][variant]
            for name, ids, blocked in (
                ("summary curve", [r["pass_idx"] for r in summary_curve],
                 [r["is_blocked"] for r in summary_curve]),
                ("web event passes", [r["p"] for r in web_passes],
                 [r["is_blocked"] for r in web_passes]),
                ("web curve", [r[0] for r in web_curve], None),
            ):
                with self.subTest(variant=variant, series=name):
                    self.assertEqual(ids, expected_passes)
                    if blocked is not None:
                        self.assertEqual(blocked, expected_blocked)
            for phase in ("phase1_normal", "phase2_healed_scaff", "phase3_recovered"):
                with self.subTest(variant=variant, phase=phase):
                    self.assertEqual(web["summaries"][variant][phase], offline[phase])
            with self.subTest(variant=variant, invariant="per-pass metrics agree"):
                fields = ("pass_idx", "all_pct", "los_pct", "nlos_pct", "pilot_pct", "fs2_pct")
                expected_curve = [[row[key] for key in fields] for row in summary_curve]
                self.assertEqual(web_curve, expected_curve)

    def test_exp2_healed_scaffolding_and_post_clear_recovery(self):
        variants = self.read_json(self.SUMMARY)["experiment_2_scaffolding_recovery"]["variants"]
        full = variants["full_self_healing"]
        phase = "phase2_healed_scaff"
        for comparison in ("static_no_healing", "no_ewma", "no_s_cell"):
            baseline = variants[comparison][phase]
            with self.subTest(comparison=comparison, metric="all_pct"):
                self.assertGreater(full[phase]["all_pct"], baseline["all_pct"])
            with self.subTest(comparison=comparison, metric="fs2_pct"):
                # Interpret a dramatic reduction as cutting the baseline rate by half.
                self.assertLessEqual(full[phase]["fs2_pct"], 0.5 * baseline["fs2_pct"],
                                     f"baseline FS2={baseline['fs2_pct']}%")
        recovered = full["phase3_recovered"]["all_pct"]
        no_probe = variants["no_staleness_probe"]["phase3_recovered"]["all_pct"]
        normal = full["phase1_normal"]["all_pct"]
        with self.subTest(metric="strong post-clear gain"):
            self.assertGreater(recovered - no_probe, 10.,
                               f"Full={recovered}%, no probe={no_probe}%")
        with self.subTest(metric="post-clear recovery near normal"):
            self.assertAlmostEqual(recovered, normal, delta=2.)

    def test_web_pass_and_variant_counts(self):
        web = self.read_json(self.WEB)
        self.assertEqual([p["p"] for p in web["unseen_street"]["passes"]], list(range(21)))
        scaffolding = web["scaffolding"]
        self.assertEqual(len(scaffolding["passes_by_variant"]), 5)
        self.assertEqual(set(scaffolding["passes_by_variant"]), set(scaffolding["curves"]))
        for name, passes in scaffolding["passes_by_variant"].items():
            with self.subTest(variant=name):
                self.assertEqual([p["p"] for p in passes], list(range(1, 71)))
                self.assertEqual(len(scaffolding["curves"][name]), 70)

    def test_web_eligible_nlos_cells_never_use_failsafe_rp(self):
        web = self.read_json(self.WEB)
        unseen = web["unseen_street"]
        threshold = unseen["w_min"] + 0.01
        for p in unseen["passes"]:
            bad = []
            for row in p["cells"]:
                c = dict(zip(web["cell_fields"], row, strict=True))
                if c["los"] == 0 and c["w_eff"] >= threshold and c["src"] == 0:
                    bad.append((c["ix"], c["iy"], c["w_eff"], c["src"]))
            with self.subTest(pass_id=p["p"]):
                self.assertFalse(bad, f"W_eff >= {threshold:.2f} requires src != 0; "
                                      f"{len(bad)} violations, sample (ix, iy, w_eff, src)={bad[:5]}")

    def test_web_same_day_buffer_and_same_cell_retrain_transition(self):
        web = self.read_json(self.WEB)
        passes = web["unseen_street"]["passes"]
        fields = web["cell_fields"]
        ix, iy, src = (fields.index(name) for name in ("ix", "iy", "src"))

        def sources(p, code):
            return {(c[ix], c[iy]) for c in p["cells"] if c[src] == code}

        day_pass = passes[4]
        self.assertFalse(day_pass["retrain"])
        self.assertGreater(len(sources(day_pass, 1)), 0, "Pass 4 src=1 count")
        transitions = {}
        for previous, current in zip(passes, passes[1:]):
            if current["retrain"]:
                buffered = sources(previous, 1)
                transitions[current["p"]] = (len(buffered), len(buffered & sources(current, 2)))
        self.assertTrue(any(flips > 0 for _, flips in transitions.values()),
                        f"Expected same-cell src 1 -> 2 at retrain; "
                        f"actual (buffered before, flipped) by pass={transitions}")


if __name__ == "__main__":
    unittest.main()
