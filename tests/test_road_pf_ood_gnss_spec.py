"""Black-box road particle filter, OOD guard, and adaptive GNSS contracts."""

import json
import math
from pathlib import Path
import unittest

import numpy as np

from scripts.experiments.evaluate_sf_closed_loop import RoadParticleFilter


ROOT = Path(__file__).resolve().parents[1]
OOD_DIR = "outputs/static/sf_ood_adaptive_gnss"
CLOSED_LOOP = "outputs/mobility/sf_closed_loop_seed1/results.json"
EAST = np.array([1., 0.])


def road(*coordinates):
    return np.array(coordinates, dtype=np.float64)


class RoadParticleFilterSpec(unittest.TestCase):
    def assert_on_road(self, pf, nodes, edges, n_particles):
        points = pf.positions()
        self.assertEqual(points.shape, (n_particles, 2))
        self.assertTrue(np.isfinite(points).all(), "particle positions must be finite")
        distances = []
        for source, outgoing in edges.items():
            for target, _ in outgoing:
                start = nodes[source]
                direction = nodes[target] - start
                fraction = np.clip(((points - start) @ direction) / (direction @ direction), 0, 1)
                nearest = start + fraction[:, None] * direction
                distances.append(np.linalg.norm(points - nearest, axis=1))
        nearest_distances = np.min(distances, axis=0)
        self.assertLessEqual(nearest_distances.max(), 1e-5, "max off-road distance (m)")
        return points

    def check_clusters(self, pf):
        mean, centres = pf.branch_clusters()
        self.assertEqual(mean.shape, (2,))
        self.assertEqual(centres.ndim, 2)
        self.assertEqual(centres.shape[1], 2)
        self.assertGreaterEqual(len(centres), 1)
        self.assertTrue(np.isfinite(mean).all(), f"weighted mean={mean}")
        self.assertTrue(np.isfinite(centres).all(), f"cluster centres={centres}")
        return mean, centres

    def test_straight_road_initialization_motion_and_one_cluster(self):
        nodes = road((0, 0), (100, 0))
        edges = {0: [(1, 100.)]}
        rng = np.random.default_rng(73)
        pf = RoadParticleFilter(nodes, edges, n_particles=100, gps_sigma_m=2.)
        pf.init_from_gps(np.array([40., 1.]), EAST, rng)
        initial = self.assert_on_road(pf, nodes, edges, 100)
        self.assertAlmostEqual(initial[:, 0].mean(), 40., delta=6.)
        pf.predict(10., 1., rng)
        final = self.assert_on_road(pf, nodes, edges, 100)
        np.testing.assert_array_equal(final[:, 1], 0.)
        self.assertTrue(np.all((final[:, 0] >= 0) & (final[:, 0] <= 100)))
        self.assertAlmostEqual(final[:, 0].mean() - initial[:, 0].mean(), 10., delta=2.)
        mean, centres = self.check_clusters(pf)
        self.assertEqual(len(centres), 1)
        self.assertLessEqual(np.linalg.norm(centres[0] - mean), 2., "cluster to PF mean (m)")
        self.assertLessEqual(np.linalg.norm(mean - final.mean(axis=0)), 2.,
                             "PF mean to particle mean (m)")

    def test_zero_speed_keeps_particles_finite_and_on_road(self):
        nodes = road((-10, -30), (90, -30))
        edges = {0: [(1, 100.)]}
        rng = np.random.default_rng(84)
        pf = RoadParticleFilter(nodes, edges)
        pf.init_from_gps(np.array([45., -30.]), EAST, rng)
        self.assert_on_road(pf, nodes, edges, 60)
        pf.predict(0., 1., rng)
        self.assert_on_road(pf, nodes, edges, 60)
        self.check_clusters(pf)

    def split_fork(self):
        nodes = road((0, 0), (10, 0), (30, 20), (30, -20))
        length = math.hypot(20, 20)
        edges = {0: [(1, 10.)], 1: [(2, length), (3, length)]}
        rng = np.random.default_rng(95)
        pf = RoadParticleFilter(nodes, edges, n_particles=160, gps_sigma_m=0.5)
        pf.init_from_gps(np.array([5., 0.]), EAST, rng)
        self.assert_on_road(pf, nodes, edges, 160)
        pf.predict(25., 1., rng)
        points = self.assert_on_road(pf, nodes, edges, 160)
        return pf, rng, nodes, edges, points

    def test_symmetric_y_fork_populates_both_branches_and_clusters(self):
        pf, _, _, _, points = self.split_fork()
        upper = np.count_nonzero(points[:, 1] > 1e-5)
        lower = np.count_nonzero(points[:, 1] < -1e-5)
        self.assertTrue(upper > 0 and lower > 0, f"upper={upper}, lower={lower} particles")
        _, centres = self.check_clusters(pf)
        self.assertGreaterEqual(len(centres), 2)
        self.assertTrue(np.any(centres[:, 1] > 1e-5) and np.any(centres[:, 1] < -1e-5),
                        f"expected clusters on both sides of y=0 m, actual centres={centres}")

    def test_upper_branch_gps_fix_disambiguates_the_fork(self):
        pf, rng, nodes, edges, _ = self.split_fork()
        pf.update_gps(np.array([25., 15.]), np.array([1., 1.]) / np.sqrt(2), rng)
        self.assert_on_road(pf, nodes, edges, 160)
        mean, _ = self.check_clusters(pf)
        self.assertGreater(mean[1], 5., f"post-GPS mean xy (m)={mean}")

    def test_far_gps_fix_keeps_filter_usable(self):
        nodes = road((0, 0), (100, 0), (0, 50), (100, 50))
        edges = {0: [(1, 100.)], 2: [(3, 100.)]}
        rng = np.random.default_rng(106)
        # The bad fix is 100 nominal sigmas away so naive likelihoods can underflow.
        pf = RoadParticleFilter(nodes, edges, n_particles=100, gps_sigma_m=0.5)
        pf.init_from_gps(np.array([40., 0.]), EAST, rng)
        initial = self.assert_on_road(pf, nodes, edges, 100)
        np.testing.assert_array_equal(initial[:, 1], 0.)
        pf.update_gps(np.array([40., 50.]), EAST, rng)
        self.assert_on_road(pf, nodes, edges, 100)
        self.check_clusters(pf)
        pf.predict(5., 1., rng)
        pf.update_gps(np.array([45., 50.]), EAST, rng)
        self.assert_on_road(pf, nodes, edges, 100)
        self.check_clusters(pf)


class SavedArtefactSpec(unittest.TestCase):
    def read_json(self, relative):
        path = ROOT / relative
        if not path.is_file():
            self.skipTest(f"Saved artefact absent: {relative}")

        def reject_constant(value):
            self.fail(f"{relative} contains non-JSON numeric constant {value}")

        return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)

    def check_ood(self, record):
        with self.subTest(invariant="sample budget"):
            self.assertLessEqual(record["n_train"] + record["n_test"], 1500,
                                 f"train={record['n_train']}, test={record['n_test']}")
        with self.subTest(invariant="spatial separation"):
            median = record["median_dist_to_train_m"]
            mapped_max = record["mapped_max_dist_to_train_m"]
            self.assertTrue(math.isfinite(median) and math.isfinite(mapped_max)
                            and (median > mapped_max or median > 8.),
                            f"median={median} m, mapped max={mapped_max} m")
        sweep = record["threshold_sweep"]
        for metric in ("ood_pilot_pct", "mapped_false_trigger_pct"):
            for smaller, larger in (("5m", "8m"), ("8m", "10m"), ("10m", "15m")):
                with self.subTest(metric=metric, smaller=smaller, larger=larger):
                    self.assertGreaterEqual(sweep[smaller][metric], sweep[larger][metric])
        at_8m = sweep["8m"]
        mgap = at_8m["mgap_ood_rp100"]["all"]
        baseline = record["baselines"]
        with self.subTest(invariant="8 m gain over Fourier"):
            fourier = baseline["fourier_clean"]["all"]
            self.assertGreater(mgap - fourier, 15., f"MGAP={mgap}%, Fourier={fourier}%")
        with self.subTest(invariant="8 m net RP100 comparison"):
            self.assertGreaterEqual(mgap, baseline["rp_100_net"]["all"])
        with self.subTest(invariant="8 m false triggers"):
            self.assertLess(at_8m["mapped_false_trigger_pct"], 1.)

    def test_ood_standalone_summary(self):
        self.check_ood(self.read_json(f"{OOD_DIR}/ood_summary.json"))

    def test_ood_combined_results(self):
        self.check_ood(self.read_json(f"{OOD_DIR}/results.json")["ood_failsafe"])

    def test_fixed_gnss_rates_strictly_increase_fixes(self):
        gnss = self.read_json(f"{OOD_DIR}/results.json")["adaptive_gnss"]
        rates = ["fixed_0p2hz", "fixed_0p5hz", "fixed_1p0hz", "fixed_2p0hz"]
        for lower, higher in zip(rates, rates[1:]):
            with self.subTest(lower=lower, higher=higher):
                self.assertLess(gnss[lower]["gnss_fixes_per_30s"], gnss[higher]["gnss_fixes_per_30s"])

    def test_adaptive_gnss_reduces_fixes_without_losing_se(self):
        gnss = self.read_json(f"{OOD_DIR}/results.json")["adaptive_gnss"]
        adaptive, fixed = gnss["adaptive_0p5_2p0hz"], gnss["fixed_1p0hz"]
        with self.subTest(metric="fixes per 30 s"):
            self.assertLess(adaptive["gnss_fixes_per_30s"], fixed["gnss_fixes_per_30s"])
        with self.subTest(metric="fix savings"):
            self.assertGreater(adaptive["gnss_saved_vs_1hz_pct"], 0.)
        with self.subTest(metric="SE percent Oracle"):
            self.assertGreaterEqual(adaptive["all_pct"], fixed["all_pct"])
        with self.subTest(metric="pilot percent"):
            self.assertLess(adaptive["pilot_pct"], 15.)
        with self.subTest(metric="outage percent"):
            self.assertLess(adaptive["outage_lt1_pct"], 5.)

    def test_closed_loop_percentages_are_finite_and_bounded(self):
        result = self.read_json(CLOSED_LOOP)
        groups = {"pilot_usage": result["pilot_usage"], **result["methods"]}
        for group, metrics in groups.items():
            for metric, value in metrics.items():
                if metric.endswith(("_pct", "_percent_opt")):
                    with self.subTest(group=group, metric=metric):
                        self.assertTrue(math.isfinite(value) and 0 <= value <= 100,
                                        f"expected finite percentage in [0, 100], actual={value}")

    def test_closed_loop_mgap_se_bus_recovery_and_outage(self):
        methods = self.read_json(CLOSED_LOOP)["methods"]
        mgap = methods["mgap_unified_rp100"]
        for baseline in ("always_pilot_rp50", "always_pilot_rp100", "always_map_cv"):
            with self.subTest(metric="overall percent Oracle", baseline=baseline):
                self.assertGreater(mgap["all_percent_opt"], methods[baseline]["all_percent_opt"])
        with self.subTest(metric="bus-blocked gain"):
            actual = mgap["bus_blocked_percent_opt"]
            baseline = methods["always_map_pf"]["bus_blocked_percent_opt"]
            self.assertGreater(actual - baseline, 20., f"MGAP={actual}%, always-map PF={baseline}%")
        with self.subTest(metric="usable outage"):
            self.assertLess(mgap["outage_lt1_usable_pct"],
                            methods["always_pilot_rp50"]["outage_lt1_usable_pct"])


if __name__ == "__main__":
    unittest.main()
