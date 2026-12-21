import unittest

import numpy as np

from scripts.compare_probes import changes, decisions, probe_ids


class CompareProbesTests(unittest.TestCase):
    def test_first_probe_and_wraparound(self):
        row = {'probe_sample_ids': list('abcde'), 'impostor_probe_sample_id': 'e'}
        self.assertEqual(probe_ids(row), ('e', 'a'))

    def test_imbalanced_classes_and_inclusive_cutoff(self):
        result = decisions(np.array([.2, .3]), np.array([.2, .3, .4, .5]), .2)
        self.assertEqual(result['false_accepts'], 1)
        self.assertAlmostEqual(result['accuracy'], 4/6)
        self.assertAlmostEqual(result['balanced'], .625)

    def test_switches_counted_both_ways(self):
        first = np.array([True, True, False, False, False])
        paired = np.array([True, False, True, True, False])
        self.assertEqual(changes(first, paired), (2, 1))
        with self.assertRaises(ValueError):
            changes(first, paired[:-1])

    def test_invalid_evidence(self):
        for values in ([], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                decisions(np.array(values), np.array([.3]), .2)
