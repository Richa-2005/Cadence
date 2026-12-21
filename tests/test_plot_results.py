"""Small public fixtures for the evaluation plots. No private data required."""
import unittest

import numpy as np

from scripts.plot_results import interval_mass, rates, scored


class PlotTests(unittest.TestCase):
    def test_inclusive_cutoff_and_ties(self):
        far, frr = rates(np.array([.2, .2, .4]), np.array([.2, .3]), [0, .2, .3, 2])
        np.testing.assert_allclose(far, [0, .5, 1, 1])
        np.testing.assert_allclose(frr, [1, 1/3, 1/3, 0])

    def test_interval_mass_is_disjoint_and_exhaustive(self):
        mass = interval_mass(np.array([.01, .2, .8]), np.array([.9, .5, .1]))
        np.testing.assert_allclose(mass, [[.1, .4, .4, .1], [.01, .19, .6, .2]])
        with self.assertRaises(ValueError):
            interval_mass(np.array([.3, .2]), np.array([.9, .4]))

    def test_class_normalization_and_frozen_rates(self):
        g, i = np.array([.1, .3]), np.array([.1, .4, .5, 2.])
        _, far, frr, trade, mass = scored(g, i, .2, [.25, .5])
        np.testing.assert_allclose(mass.sum(axis=1), [1, 1])
        np.testing.assert_allclose(trade[:, 0], [.16, .2, .24])
        self.assertTrue(np.all(np.diff(far) >= 0) and np.all(np.diff(frr) <= 0))
        with self.assertRaises(AssertionError):
            scored(g, i, .2, [.26, .5])

    def test_missing_or_invalid_scores(self):
        for invalid in ([], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                rates(np.array(invalid), np.array([.5]), [.3])
