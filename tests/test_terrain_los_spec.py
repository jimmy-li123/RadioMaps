"""Black-box checks for metre-to-raster indexing and geometric terrain LoS."""

import unittest

import numpy as np

from scripts.checks.los_ring_maps import los_with_terrain
from scripts.checks.munich_overlay import CELL_M, to_index


class RasterIndexSpec(unittest.TestCase):
    def test_cell_size_and_half_open_pixel_boundaries(self):
        self.assertEqual(CELL_M, 1.0)
        origin = np.array([-300., -400.])
        xy = np.array([
            [-300., -400.],
            [-299.001, -398.001],
            [-299., -398.],
            [-300.001, -400.001],
            [-301., -402.],
            [-301.001, -402.001],
        ])
        expected = np.array([[0, 0], [0, 1], [1, 2], [-1, -1], [-1, -2], [-2, -3]])
        actual = to_index(xy, origin)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(np.issubdtype(actual.dtype, np.integer))
        np.testing.assert_array_equal(actual, expected)

    def test_index_supports_single_points_and_leading_batch_axes(self):
        origin = np.array([3.25, -4.5])
        xy = np.array([[[3.25, -4.5], [4.25, -4.5]],
                       [[3.249, -4.501], [2.25, -2.5]]])
        expected = np.array([[[0, 0], [1, 0]], [[-1, -1], [-1, 2]]])
        np.testing.assert_array_equal(to_index(xy, origin), expected)
        np.testing.assert_array_equal(to_index(xy[1, 0], origin), expected[1, 0])


class TerrainLineOfSightSpec(unittest.TestCase):
    def setUp(self):
        self.origin = np.array([0., 0.])
        self.bs = np.array([2.5, 2.5, 25.])
        self.ground = np.zeros((10, 28), dtype=np.float64)
        # The wall spans 3 m along x, with midpoint x=12.5 m, where a
        # flat-ground ray to x=22.5 m has elevation 13.25 m.
        self.wall = slice(11, 14)
        self.far = np.array([[22.5, 2.5]])
        self.mixed = np.array([[7.5, 2.5], [22.5, 2.5], [8.5, 7.5],
                               [24.5, 8.5], [3.5, 0.5]])

    def assert_los(self, expected, ue, surface, ground=None, origin=None, bs=None, **kwargs):
        ground = self.ground if ground is None else ground
        origin = self.origin if origin is None else origin
        bs = self.bs if bs is None else bs
        actual = los_with_terrain(bs, ue, surface, ground, origin, **kwargs)
        self.assertIsInstance(actual, np.ndarray)
        self.assertEqual(actual.shape, (len(ue),))
        self.assertEqual(actual.dtype, np.bool_)
        np.testing.assert_array_equal(actual, np.asarray(expected, dtype=bool),
                                      err_msg=f"UE positions in metres: {ue.tolist()}")
        return actual

    def test_flat_empty_plane_all_interior_cells_are_clear(self):
        y, x = np.indices(self.ground.shape)
        ue = np.column_stack([x.ravel() + 0.5, y.ravel() + 0.5])
        self.assert_los(np.ones(len(ue), dtype=bool), ue, self.ground.copy())

    def test_building_wall_blocks_only_links_crossing_it(self):
        surface = self.ground.copy()
        surface[:, self.wall] = 30.
        self.assert_los([True, False, True, False, True], self.mixed, surface)

    def test_low_building_remains_below_3d_ray(self):
        surface = self.ground.copy()
        surface[:, self.wall] = 5.
        self.assert_los([True], self.far, surface)

    def test_terrain_ridge_alone_can_block_los(self):
        for ridge_height, expected in ((20., False), (5., True)):
            with self.subTest(ridge_height_m=ridge_height):
                ground = self.ground.copy()
                ground[:, self.wall] = ridge_height
                self.assert_los([expected], self.far, ground.copy(), ground=ground)

    def test_raising_receiver_ground_restores_los(self):
        # Only the ground near the receiver changes. The 18 m wall is
        # above the flat ray and below the raised ray throughout its footprint.
        for ue_ground, expected in ((0., False), (18., True)):
            with self.subTest(ue_ground_m=ue_ground):
                ground = self.ground.copy()
                ground[:, 20:25] = ue_ground
                surface = ground.copy()
                surface[:, self.wall] = 18.
                self.assert_los([expected], self.far, surface, ground=ground)

    def test_horizontal_translation_and_absolute_elevation_datum(self):
        surface = self.ground.copy()
        surface[:, self.wall] = 20.
        expected = [True, False, True, False, True]
        baseline = self.assert_los(expected, self.mixed, surface)
        offset = np.array([-300., -400.])
        translated_bs = self.bs + np.array([*offset, 0.])
        translated = self.assert_los(expected, self.mixed + offset, surface,
                                     origin=self.origin + offset, bs=translated_bs)
        np.testing.assert_array_equal(translated, baseline)
        # Raising the entire datum preserves ray clearance at every point.
        self.assert_los(expected, self.mixed, surface + 40., ground=self.ground + 40.,
                        bs=self.bs + np.array([0., 0., 40.]))

    def test_chunk_remainder_and_empty_input(self):
        surface = self.ground.copy()
        surface[:, self.wall] = 30.
        expected = [True, False, True, False, True]
        for chunk in (2, 512):
            with self.subTest(chunk=chunk, input="mixed"):
                self.assert_los(expected, self.mixed, surface, chunk=chunk)
            with self.subTest(chunk=chunk, input="empty"):
                self.assert_los([], np.empty((0, 2)), surface, chunk=chunk)


if __name__ == "__main__":
    unittest.main()
