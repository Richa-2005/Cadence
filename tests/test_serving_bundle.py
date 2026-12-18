from contextlib import contextmanager
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from fastapi.testclient import TestClient

import src.api.app as api
from src.inference.bundle import BUNDLE_PATH, load_bundle
from src.inference.service import fingerprint


class ServingBundleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bundle = self.root / BUNDLE_PATH
        shutil.copytree(api.ROOT / BUNDLE_PATH, self.bundle)

    def test_standalone_api(self):
        self.assertEqual({p.name for p in self.bundle.iterdir()},
                         {'encoder.pt', 'normalizer.json', 'thresholds.json', 'manifest.json'})
        attempt = dict(text=api.PHRASE, events=[
            dict(press=i * 120, release=i * 120 + 70) for i in range(len(api.PHRASE))
        ])
        with patch.object(api, 'ROOT', self.root), TestClient(api.app, base_url='http://127.0.0.1') as client:
            self.assertEqual(client.post('/api/session').status_code, 200)
            health = client.get('/api/health').json()
            self.assertEqual(health['bundle_version'], '1.0.0')
            self.assertTrue(health['ready'] and health['paired_ready'])
            profile = client.post('/api/enrol', json=dict(name='Test', attempts=[attempt] * 5))
            self.assertEqual(profile.status_code, 200, profile.text)
            for payload, cutoff in [
                (dict(attempt=attempt), 0.21019408793801697),
                (dict(attempts=[attempt, attempt]), 0.25489183794256753),
            ]:
                response = client.post('/api/verify', json={
                    'profile_id': profile.json()['id'], **payload,
                })
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()['threshold'], cutoff)
                self.assertTrue(response.json()['accepted'])

    def test_changed_thresholds_rejected(self):
        (self.bundle / 'thresholds.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'thresholds.json'):
            load_bundle(self.bundle)

    def assert_startup_fails(self, error, message):
        with patch.object(api, 'ROOT', self.root), patch.object(api, 'db') as db:
            with self.assertRaisesRegex(error, message):
                with TestClient(api.app, base_url='http://127.0.0.1'):
                    self.fail('API accepted an invalid serving bundle')
            db.assert_not_called()

    def test_missing_and_corrupt_files_block_startup(self):
        for path in self.bundle.iterdir():
            original = path.read_bytes()
            with self.subTest(missing=path.name):
                path.unlink()
                self.assert_startup_fails(FileNotFoundError, path.name)
            with self.subTest(corrupt=path.name):
                path.write_bytes(b'corrupt')
                self.assert_startup_fails(ValueError, path.name)
            path.write_bytes(original)

    @contextmanager
    def candidate(self, filename, mutate):
        # Simulate a newly pinned release so semantic checks run after integrity checks.
        path = self.bundle / filename
        manifest = self.bundle / 'manifest.json'
        original, original_manifest = path.read_bytes(), manifest.read_bytes()
        try:
            if filename == 'encoder.pt':
                weights = torch.load(path, map_location='cpu', weights_only=True)
                mutate(weights)
                torch.save(weights, path)
            else:
                data = json.loads(original)
                mutate(data)
                path.write_text(json.dumps(data))
            if path != manifest:
                data = json.loads(original_manifest)
                data['files'][filename] = fingerprint(path)
                manifest.write_text(json.dumps(data))
            with patch('src.inference.bundle.MANIFEST_SHA256', fingerprint(manifest)):
                yield
        finally:
            path.write_bytes(original)
            manifest.write_bytes(original_manifest)

    def test_incompatible_manifest_blocks_startup(self):
        for mutate, message in [
            (lambda m: m.update(version='2.0.0'), 'version'),
            (lambda m: m['config'].update(features=['UD', 'H', 'DD']), 'configuration'),
            (lambda m: m['config'].update(scoring='cosine'), 'configuration'),
            (lambda m: m['files'].pop('encoder.pt'), 'file list'),
        ]:
            with self.subTest(change=message), self.candidate('manifest.json', mutate):
                self.assert_startup_fails(ValueError, message)

    def test_incompatible_normalizer_blocks_startup(self):
        with self.candidate('normalizer.json', lambda n: n.update(units='milliseconds')):
            self.assert_startup_fails(ValueError, 'Unsupported normalization')
        with self.candidate('normalizer.json', lambda n: n.update(std=[0, 1, 1])):
            self.assert_startup_fails(ValueError, 'Invalid normalization')

    def test_incompatible_encoder_blocks_startup(self):
        with self.candidate('encoder.pt', lambda w: w.pop('projection.weight')):
            self.assert_startup_fails(RuntimeError, 'projection.weight')
        with self.candidate('encoder.pt', lambda w: w['projection.bias'].fill_(float('nan'))):
            self.assert_startup_fails(ValueError, 'Invalid encoder output')

    def test_incompatible_policies_block_startup(self):
        with self.candidate('thresholds.json', lambda t: t.pop('2')):
            self.assert_startup_fails(ValueError, 'two-probe')
        with self.candidate('thresholds.json', lambda t: t['1'].update(calibration_manifest_sha256='0'*64)):
            self.assert_startup_fails(ValueError, 'calibration manifests')
        for change in [dict(attempts=1), dict(threshold=True), dict(threshold=-.1),
                       dict(threshold=2.1), dict(threshold=float('nan')), dict(threshold=None),
                       dict(target_development_far=.05), dict(live_browser_calibrated=True)]:
            with self.subTest(change=change), self.candidate(
                    'thresholds.json', lambda t: t['2'].update(change)):
                self.assert_startup_fails(ValueError, 'Invalid policy')
