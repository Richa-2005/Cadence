"""Synthetic-only contract, numerical parity and isolation tests for D1."""
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from src.api.capture import timing_sample
from src.inference.bundle import VERSION, load_bundle
from src.public_api.app import DEFAULT_BUNDLE, create_app
from src.public_api.schema import MAX_BYTES, decode_samples

# Same CPU and encoder. Allow float32 unit conversion error only, never decision drift.
RAW_ATOL = 1e-7
MODEL_ATOL = 1e-6
ROUTE = '/v1/verify'
JSON = {'Content-Type': 'application/json'}


def trace(length, scale=1):
    events = []
    press = 0
    for i in range(length):
        press += (0 if i == 2 else 102.1234 + i % 7) * scale
        hold = (0 if i == 3 else 73.4567 + i % 4) * scale
        events.append(SimpleNamespace(press=press, release=press + hold))
    return events


def wire(events):
    rows = []
    for i, event in enumerate(events):
        rows.append([(event.release - event.press) * 1000,
                     (event.press - events[i-1].release) * 1000 if i else 0,
                     (event.press - events[i-1].press) * 1000 if i else 0])
    return rows


def request_data(count=1):
    return dict(version=VERSION, enrollment=[wire(trace(19)) for _ in range(5)],
                probes=[wire(trace(19)) for _ in range(count)])


class PublicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.direct = load_bundle(DEFAULT_BUNDLE)
        cls.app = create_app()
        cls.client = cls.enterClassContext(TestClient(cls.app))
        cls.bundle = cls.app.state.bundle

    def check_response(self, response, status, data):
        self.assertEqual(response.status_code, status)
        self.assertEqual(response.json(), data)
        self.assertEqual(response.headers['cache-control'], 'no-store')
        self.assertNotIn('set-cookie', response.headers)

    def test_route_isolation_and_readiness(self):
        self.assertEqual({r.path for r in self.app.routes}, {'/healthz', '/readyz', ROUTE})
        self.check_response(self.client.get('/healthz'), 200, {'ok': True})
        self.check_response(self.client.get('/readyz'), 200, {'ready': True, 'version': VERSION})
        for url in ['/api/profiles', '/api/research/recordings', '/docs', '/openapi.json',
                    '/artifacts/serving/1.0.0/encoder.pt', '/normalizer.json']:
            self.check_response(self.client.get(url), 404, {'error': 'not_found'})
        with patch.object(self.app.state, 'bundle', None):
            self.check_response(self.client.get('/readyz'), 503, {'error': 'not_ready'})
            self.check_response(self.client.post(ROUTE), 503, {'error': 'not_ready'})

    def test_missing_and_changed_bundle_prevent_startup(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'bundle'
            with self.assertRaises(FileNotFoundError), TestClient(create_app(path)):
                self.fail('Missing bundle was accepted')
            shutil.copytree(DEFAULT_BUNDLE, path)
            (path / 'thresholds.json').write_text('{}')
            with self.assertRaises(ValueError), TestClient(create_app(path)):
                self.fail('Tampered policy was accepted')

    def parity(self, samples, count):
        data = dict(version=VERSION, enrollment=list(map(wire, samples[:5])),
                    probes=list(map(wire, samples[5:])))
        features, mask = decode_samples(data)
        pairs = [timing_sample(events) for events in samples]
        x, m = [np.concatenate(items) for items in zip(*pairs)]
        np.testing.assert_array_equal(mask, m)
        np.testing.assert_array_equal(features[~mask], 0)
        np.testing.assert_allclose(features, x, atol=RAW_ATOL, rtol=0)
        direct, service = self.direct.service, self.bundle.service
        np.testing.assert_allclose(service.normalizer.transform(features, mask),
                                   direct.normalizer.transform(x, m), atol=MODEL_ATOL, rtol=0)
        np.testing.assert_allclose(service.embed(features, mask), direct.embed(x, m),
                                   atol=MODEL_ATOL, rtol=0)
        ref = direct.enrol(x[:5], m[:5])
        threshold = self.direct.policies[count]['threshold']
        expected = direct.verify(x[5:], m[5:], ref, threshold=threshold, attempts=count)
        original = service.verify
        observed = {}

        def capture(x, mask, reference, **kwargs):
            observed['centroid'] = reference.embedding
            observed['result'] = original(x, mask, reference, **kwargs)
            return observed['result']

        with patch.object(service, 'verify', side_effect=capture):
            response = self.client.post(ROUTE, json=data)
        self.check_response(response, 200, dict(version=VERSION, attempts=count,
                                                accepted=expected['accepted']))
        np.testing.assert_allclose(observed['centroid'], ref.embedding, atol=MODEL_ATOL, rtol=0)
        result = observed['result']
        self.assertEqual(result['threshold'], threshold)
        for field in ['distance', 'distances']:
            np.testing.assert_allclose(result[field], expected[field], atol=MODEL_ATOL, rtol=0)
        self.assertEqual(result['accepted'], expected['distance'] <= threshold)
        return result['accepted']

    def test_one_and_two_probe_parity(self):
        for count in (1, 2):
            for scale in (1, 3):
                with self.subTest(count=count, scale=scale):
                    samples = [trace(19) for _ in range(5)]
                    probes = [trace(19)]*(count-1) + [trace(19, scale)]
                    self.assertEqual(self.parity(samples + probes, count), scale == 1)

    def test_parity_variable_lengths_padding_ties_and_overlap(self):
        for count in (1, 2):
            self.parity([trace(n) for n in (12, 13, 19, 69, 70, 70, 12)[:5+count]], count)

    def test_both_sides_of_frozen_cutoffs(self):
        # Find synthetic neighbours without changing a policy or fitting a model.
        service = self.direct.service
        x, mask = timing_sample(trace(19))
        ref = service.enrol(x.repeat(5, axis=0), mask.repeat(5, axis=0))
        for count in (1, 2):
            threshold = self.direct.policies[count]['threshold']
            low, high = 1., 3.
            for _ in range(22):
                mid = (low + high) / 2
                probe, valid = timing_sample(trace(19, mid))
                out = service.verify(probe.repeat(count, axis=0), valid.repeat(count, axis=0),
                                     ref, threshold=threshold, attempts=count)
                if out['accepted']:
                    low = mid
                else:
                    high = mid
            self.assertLess(abs(out['distance'] - threshold), 1e-5)
            for scale, expected in [(low, True), (high, False)]:
                self.assertEqual(self.parity([trace(19)]*5 + [trace(19, scale)]*count, count),
                                 expected)

    def test_invalid_samples(self):
        sample = wire(trace(12))
        for field, value in [
            ('enrollment', [sample]*4), ('enrollment', [sample]*6), ('probes', []),
            ('probes', [sample]*3), ('probes', None), ('probes', [sample[:11]]),
            ('probes', [wire(trace(71))]), ('threshold', 0.9), ('text', 'private'),
            ('probes', [[[1, 0, 0]]*12]), ('probes', [[[0, 0, 0]] + [[0, 30e6, 30e6]]*11]),
        ]:
            data = request_data()
            data[field] = value
            self.check_response(self.client.post(ROUTE, json=data), 422, {'error': 'invalid_samples'})
        for row in ([1, 0], [1, 0, 0, 0], [1, 0, 1], [1, 1, 0], [-1, 0, 0],
                    [True, 0, 0], ['23', 0, 0], [None, 0, 0], [60000001, 0, 0],
                    [float('nan'), 0, 0], [float('inf'), 0, 0], [-float('inf'), 0, 0]):
            data = request_data()
            data['probes'][0][0] = row
            self.check_response(self.client.post(ROUTE, content=json.dumps(data), headers=JSON),
                                422, {'error': 'invalid_samples'})

    def test_transport_errors(self):
        data = request_data()
        data['version'] = 'other'
        self.check_response(self.client.post(ROUTE, json=data), 409, {'error': 'version_mismatch'})
        self.check_response(self.client.post(ROUTE, content=b'x'), 415, {'error': 'unsupported_media_type'})
        self.check_response(self.client.post(ROUTE+'?extra=1', json=data), 400, {'error': 'invalid_request'})
        for body in (b'{"version":1,"version":2}', b'\xff', b'['*2000):
            self.check_response(self.client.post(ROUTE, content=body, headers=JSON),
                                400, {'error': 'invalid_request'})
        self.check_response(self.client.post(ROUTE, headers=JSON, content=b' '* (MAX_BYTES+1)),
                            413, {'error': 'too_large'})

    def test_validation_and_exception_privacy(self):
        marker = 'synthetic-private-734581'
        data = request_data()
        data['probes'][0][0][0] = marker
        output = io.StringIO()
        with self.assertLogs(level='DEBUG') as logs, redirect_stdout(output), redirect_stderr(output):
            # Include a valid timing body as well as malformed and exceptional calls.
            self.assertEqual(self.client.post(ROUTE, json=request_data()).status_code, 200)
            bad = self.client.post(ROUTE, json=data)
            broken = self.client.post(ROUTE, content='{"'+marker, headers=JSON)
            with patch.object(self.bundle.service, 'verify', side_effect=RuntimeError(marker)):
                failed = self.client.post(ROUTE, json=request_data())
        self.check_response(bad, 422, {'error': 'invalid_samples'})
        self.check_response(broken, 400, {'error': 'invalid_request'})
        self.check_response(failed, 500, {'error': 'inference_failed'})
        for captured in [output.getvalue(), *logs.output]:
            self.assertNotIn(marker, captured)
            self.assertNotIn('73456', captured)

    def test_no_request_storage(self):
        # Isolate the irreversible audit hook. Check startup and real calls, including
        # transient file creation that would be invisible after request cleanup.
        check = """
import os, sys
from fastapi.testclient import TestClient
from src.public_api.app import create_app
assert 'src.api.app' not in sys.modules
writes = []
def audit(event, args):
    if event == 'open' and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
        writes.append('write')
    if event in ('sqlite3.connect', 'tempfile.mkstemp', 'tempfile.mkdtemp'):
        writes.append(event)
sys.addaudithook(audit)
with TestClient(create_app()) as client:
    for data in __import__('json').load(sys.stdin):
        assert client.post('/v1/verify', json=data).status_code == 200
assert not writes, writes
"""
        subprocess.run([sys.executable, '-B', '-c', check], check=True, timeout=60,
                       input=json.dumps([request_data(), request_data(2)]), text=True)
