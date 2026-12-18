"""Compare training samples with the actual tensor entering the serving encoder."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.api.app import Event, ROOT
from src.api.capture import timing_sample
from src.data import parse_aalto, parse_cmu
from src.data.normalization import TimingNormalizer
from src.data.pair_dataset import PairDataset
from src.data.pair_generation import load_pair_index
from src.inference.bundle import BUNDLE_PATH, load_bundle


class PreprocessingParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = ROOT / BUNDLE_PATH
        cls.service = load_bundle(directory).service
        cls.normalizer = TimingNormalizer.load(directory / 'normalizer.json')

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def training_index(self, dataset):
        split = self.root / 'split.json'
        split.write_text(json.dumps(dict(train=[dataset + '_a', dataset + '_b'],
                                         val=[], test=[])))
        return load_pair_index(dataset, 'train', self.root, split)

    def aalto_shard(self, times):
        source = self.root / 'synthetic_keystrokes.txt'
        with source.open('w', newline='') as stream:
            writer = csv.writer(stream, delimiter='\t')
            writer.writerow(parse_aalto.COLS)
            for i, (press, release) in enumerate(times):
                writer.writerow(['a', 1, 'x', 'x', i, press, release, 'x', 88])
        rows = list(parse_aalto.parse_one_file(source))
        if not rows:
            return None
        (_, _, _, length, features, mask), = rows
        # Duplicate one trace across synthetic subjects so any sampled pair
        # exercises that trace through the real dynamic training loader.
        np.savez(self.root / 'aalto_shard_0000.npz', subject_id=['aalto_a']*2 + ['aalto_b']*2,
                 sample_id=['a1', 'a2', 'b1', 'b2'], session=[1]*4, seq_len=[length]*4,
                 features=[features]*4, mask=[mask]*4)
        return self.training_index('aalto')

    def assert_parity(self, times, index):
        events = [Event(press=p, release=r) for p, r in times]
        raw, mask = timing_sample(events)
        dataset = PairDataset(index, loading='memory', normalizer=self.normalizer)
        train = dataset[0]['a']
        length = min(len(times), 70)
        self.assertEqual(int(train['length']), length)
        np.testing.assert_array_equal(mask[0], train['mask'].numpy())
        np.testing.assert_array_equal(mask[0], np.arange(70) < length)
        np.testing.assert_array_equal(raw[0], dataset.store.arrays['features'][0])

        captured = []
        hook = self.service.encoder.register_forward_pre_hook(
            lambda model, inputs: captured.append(tuple(t.numpy().copy() for t in inputs)))
        try:
            self.service.embed(raw, mask)
        finally:
            hook.remove()
        (features, lengths), = captured
        self.assertEqual(features.dtype, np.float32)
        np.testing.assert_array_equal(lengths, [length])
        np.testing.assert_allclose(features[0], train['features'].numpy(),
                                   rtol=0, atol=1e-6, equal_nan=False)
        np.testing.assert_array_equal(features[0, 0, 1:], 0)
        np.testing.assert_array_equal(features[0, length:], 0)
        return raw[0]

    def test_aalto_sort_ties_overlap_zero_hold_and_padding(self):
        times = [(180, 180), (100, 210), (100, 150)]
        raw = self.assert_parity(times, self.aalto_shard(times))
        np.testing.assert_allclose(raw[:3], [[.110, 0, 0], [.050, -.110, 0],
                                             [0, .030, .080]], rtol=0, atol=1e-8)

    def test_aalto_length_boundaries(self):
        for n in (2, 69, 70, 71, 500):
            with self.subTest(events=n):
                times = [(i*100, i*100 + i + 1) for i in reversed(range(n))]
                raw = self.assert_parity(times, self.aalto_shard(times))
                self.assertAlmostEqual(raw[min(n, 70)-1, 0], min(n, 70)/1000)

    def test_cmu_fractional_milliseconds(self):
        # CMU supplies durations in seconds, in H, DD, UD column order.
        times = [(i*100.25, i*100.25 + 110.75) for i in range(11)]
        row = dict(subject='a', sessionIndex=1, rep=1)
        for i in range(11):
            row[f'H.{i}'] = .11075
            if i < 10:
                row[f'DD.{i}.{i+1}'] = .10025
                row[f'UD.{i}.{i+1}'] = -.0105
        source = self.root / 'cmu.csv'
        with source.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            for subject in 'ab':
                for session in (1, 2):
                    writer.writerow(dict(row, subject=subject, sessionIndex=session))
        with patch.object(parse_cmu, 'RAW_PATH', source), patch.object(
                parse_cmu, 'OUT_PATH', self.root / 'cmu.npz'):
            parse_cmu.parse_cmu()
        self.assert_parity(times, self.training_index('cmu'))

    def test_invalid_traces_excluded_by_both_paths(self):
        self.assertIsNone(self.aalto_shard([(0, 10)]))
        self.assertEqual(self.aalto_shard([(0, 10), (20, 19)]).excluded_samples, 4)
        for times in ([(0, 10)], [(0, 10), (20, 19)], [(0, 10)]*501,
                      [(0, 10), (20, float('inf'))]):
            with self.subTest(count=len(times)), self.assertRaises(ValueError):
                timing_sample([Event(press=p, release=r) for p, r in times])
