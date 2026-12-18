import unittest
from collections import Counter

import numpy as np

from src.training.cmu_v2_baseline import make_folds, transfer_metrics


class CMUV2ProtocolTests(unittest.TestCase):
    def test_disjoint_folds_and_repeatability(self):
        subjects = list('abcdefghij')
        folds = make_folds(subjects)
        self.assertEqual(folds, make_folds(reversed(subjects)))
        for fold in folds:
            groups = [set(fold[key]) for key in ('train', 'calibrate', 'evaluate')]
            self.assertEqual([len(group) for group in groups], [6, 2, 2])
            self.assertEqual(set.union(*groups), set(subjects))
        for role in ('evaluate', 'calibrate'):
            self.assertEqual(Counter(s for f in folds for s in f[role]), Counter(subjects))

    def test_threshold_is_frozen_before_evaluation(self):
        labels = np.array([True, True, False, False])
        result = transfer_metrics((np.array([.1, .2, .7, .8]), labels),
                                  (np.array([.1, .4, .15, .8]), labels))
        self.assertEqual(result['calibration']['threshold'], .2)
        self.assertEqual(result['evaluation_far'], .5)
        self.assertEqual(result['evaluation_frr'], .5)

    def test_mixed_schedule_preserves_aalto_slots(self):
        from src.training.cmu_v2_adapt import batches

        aalto = list(range(40))
        cmu = list(range(100, 140))
        control = list(batches(aalto, None, 20, 2))
        mixed = list(batches(aalto, cmu, 20, 2))
        for i, (a, b) in enumerate(zip(control, mixed), 1):
            expected = a + 100 if i % 10 == 0 else a
            self.assertEqual(b.tolist(), expected.tolist())
