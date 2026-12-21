from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from scripts.failure_cases import inputs, perturb
import src.api.app as api
from src.inference.bundle import BUNDLE_PATH


class FailureTests(unittest.TestCase):
    def test_offset_is_invisible_and_release_shift_preserves_press_spacing(self):
        trace = np.array([[100, 170], [150, 200], [280, 340]])
        original, mask = inputs([trace], 'original')
        shifted, _ = inputs([trace], 'offset')
        np.testing.assert_array_equal(shifted, original)
        delayed, _ = inputs([trace], 'release')
        np.testing.assert_allclose(delayed[mask] - original[mask],
                                   [[.02, 0, 0], [.02, -.02, 0], [.02, -.02, 0]], atol=1e-7)

    def test_speed_and_pause_preserve_valid_event_order(self):
        trace = np.array([[100, 170], [150, 200], [280, 340], [350, 420]])
        original, _ = inputs([trace], 'original')
        for kind, scale in [('faster', .8), ('slower', 1.2)]:
            x, _ = inputs([trace], kind)
            np.testing.assert_allclose(x, original*scale, atol=1e-7)
        pause, _ = inputs([trace], 'pause')
        original[0, 2, 1:] += .5
        np.testing.assert_allclose(pause, original)
        np.testing.assert_array_equal(perturb(trace, 'quantize') % 8, 0)

    def test_invalid_capture_vs_scored_rejection(self):
        def attempt(step):
            return dict(text=api.PHRASE, events=[
                dict(press=i*step, release=i*step+step/2) for i in range(len(api.PHRASE))
            ])

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copytree(api.ROOT / BUNDLE_PATH, root / BUNDLE_PATH)
            with patch.object(api, 'ROOT', root), TestClient(
                    api.app, base_url='http://127.0.0.1') as client:
                client.post('/api/session').raise_for_status()
                profile = client.post('/api/enrol', json=dict(
                    name='Synthetic', attempts=[attempt(120)]*5)).raise_for_status().json()

                def verify(**payload):
                    return client.post('/api/verify', json=dict(profile_id=profile['id'], **payload))

                invalid = attempt(120)
                invalid['events'][1]['release'] = 0
                for bad in [invalid, dict(attempt(120), text='wrong'),
                            dict(attempt(120), events=attempt(120)['events'][:-1])]:
                    response = verify(attempt=bad)
                    self.assertEqual(response.status_code, 422)
                    self.assertNotIn('accepted', response.json())
                control = verify(attempt=attempt(120)).raise_for_status().json()
                self.assertTrue(control['accepted'])
                for data in [dict(attempt=attempt(360)), dict(attempts=[attempt(120), attempt(360)])]:
                    result = verify(**data).raise_for_status().json()
                    self.assertFalse(result['accepted'])
                    self.assertGreater(result['distance'], result['threshold'])
                self.assertEqual(client.get('/api/research/recordings').json()['recordings'], [])
