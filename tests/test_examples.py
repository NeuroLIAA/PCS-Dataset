"""Small checks requiring neither participant data nor a network connection."""

import unittest

import numpy as np

from analysis.summary import partition_stats, source_ledger
from image_characteristics.features import arrays
from image_characteristics.plot_maps import maps
from PIL import Image
from reproduce import ROOT


class Examples(unittest.TestCase):
    def test_source_groups(self):
        groups = source_ledger()
        self.assertEqual(len(groups), 189)
        self.assertTrue(groups.scene.is_unique)
        self.assertEqual(groups.source_group.nunique(), 140)

    def test_maps(self):
        path = ROOT / "examples/0039.jpg"
        grids, features = arrays(path)
        with Image.open(path) as image:
            display = maps(image)
        self.assertEqual(len(features), 22)
        self.assertTrue(np.isfinite(list(features.values())).all())
        np.testing.assert_allclose(
            grids["laplacian_magnitude"], abs(display["laplacian_signed"])
        )
        np.testing.assert_allclose(grids["hog_cell_bins"], display["hog_cell_bins"])
        np.testing.assert_allclose(
            grids["gabor_f0.10_a0_magnitude"], display["gabor_f0_10_a0_magnitude"]
        )

    def test_independent_observers(self):
        matrix = np.tile(np.arange(12, dtype=float), (4, 1))
        rho, n, *_ = partition_stats(matrix, np.array([0, 1]), np.array([2, 3]))
        self.assertAlmostEqual(rho, 1)
        self.assertEqual(n, 12)
        _, n, *_ = partition_stats(matrix, np.array([0, 0]), np.array([2, 3]))
        self.assertEqual(n, 0)
