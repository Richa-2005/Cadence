import importlib
from contextlib import contextmanager
import json
import shutil
import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest

import numpy as np
import torch
from fastapi.testclient import TestClient
from src.api.capture import timing_sample
from src.inference.bundle import BUNDLE_PATH
from src.models.encoder import KeystrokeEncoder
from src.api.app import Event, PHRASE


class CaptureTests(unittest.TestCase):
    def test_sorting_overlap_and_units(self):
        x, mask = timing_sample([Event(press=150,release=190),Event(press=100,release=168)])
        np.testing.assert_allclose(x[0,:2], [[.068,0,0],[.04,-.018,.05]], atol=1e-7)
        self.assertEqual(mask.sum(),2)
        self.assertTrue((x[~mask]==0).all())
        with self.assertRaises(ValueError):
            timing_sample([Event(press=10,release=5),Event(press=20,release=30)])

    def test_real_local_api_enrolment_and_verification(self):
        module = importlib.import_module('src.api.app')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'profiles.sqlite3'
            @contextmanager
            def temporary_db():
                connection = sqlite3.connect(path)
                try:
                    with connection:
                        yield connection
                finally:
                    connection.close()
            with patch.object(module, 'db', temporary_db):
                with TestClient(module.app, base_url='http://127.0.0.1') as client:
                    self.assertEqual(client.post('/api/session').status_code, 200)
                    self.assertTrue(client.get('/api/health').json()['ready'])
                    attempt=dict(text=PHRASE,events=[dict(press=i*120,release=i*120+70) for i in range(len(PHRASE))])
                    response=client.post('/api/enrol',json=dict(name='Local test',attempts=[attempt]*5))
                    self.assertEqual(response.status_code,200,response.text)
                    profile=response.json()
                    result=client.post('/api/verify',json=dict(profile_id=profile['id'],attempt=attempt))
                    self.assertEqual(result.status_code,200,result.text)
                    self.assertTrue(result.json()['accepted'])
                    self.assertAlmostEqual(result.json()['threshold'], 0.21019408793801697)
                    self.assertFalse(result.json()['decision_policy']['live_browser_calibrated'])
                    self.assertLess(result.json()['distance'],1e-5)
                    decision=client.post('/api/verify',json=dict(profile_id=profile['id'],attempt=attempt,threshold=.5))
                    self.assertEqual(decision.status_code,422)
                    bad=client.post('/api/verify',json=dict(profile_id=profile['id'],attempt={**attempt,'text':'wrong'}))
                    self.assertEqual(bad.status_code,422)
                    self.assertEqual(len(client.get('/api/profiles').json()),1)
                    phrase='every keystroke tells a story'
                    updated_attempt=dict(text=phrase,events=[dict(press=i*120,release=i*120+70) for i in range(len(phrase))])
                    updated=client.post('/api/enrol',json=dict(name='Local test',phrase=phrase,replace_profile_id=profile['id'],attempts=[updated_attempt]*5))
                    self.assertEqual(updated.status_code,200,updated.text)
                    self.assertEqual(updated.json()['id'],profile['id'])
                    records=client.get('/api/profiles').json()
                    self.assertEqual(len(records),1)
                    self.assertEqual(records[0]['phrase'],phrase)
                    self.assertEqual(client.post('/api/verify',json=dict(profile_id=profile['id'],attempt=attempt)).status_code,422)
                    self.assertEqual(client.post('/api/verify',json=dict(profile_id=profile['id'],attempt=updated_attempt)).status_code,200)
                    missing=client.post('/api/enrol',json=dict(name='Local test',phrase=phrase,replace_profile_id=999,attempts=[updated_attempt]*5))
                    self.assertEqual(missing.status_code,404)


    def test_paired_capture_consent_and_replay(self):
        module = importlib.import_module('src.api.app')
        from src.inference.compare_live import compare_recordings
        with tempfile.TemporaryDirectory() as folder:
            @contextmanager
            def temporary_db():
                connection = sqlite3.connect(Path(folder) / 'profiles.sqlite3')
                try:
                    with connection:
                        yield connection
                finally:
                    connection.close()
            with patch.object(module, 'db', temporary_db), TestClient(module.app, base_url='http://127.0.0.1') as client:
                self.assertEqual(client.post('/api/session').status_code, 200)
                attempt = dict(text=PHRASE, events=[
                    dict(press=i * 120, release=i * 120 + 70) for i in range(len(PHRASE))
                ])
                consent = dict(consent=True, participant='p1', session='day1')
                created = client.post('/api/enrol', json=dict(
                    name='Test', attempts=[attempt]*5, recording=consent
                ))
                self.assertEqual(created.status_code, 200, created.text)
                profile = created.json()['id']
                paired = dict(profile_id=profile, attempts=[attempt, attempt])
                response = client.post('/api/verify', json=paired)
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                self.assertEqual(result['attempts'], 2)
                self.assertAlmostEqual(result['distance'], sum(result['distances'])/2)
                self.assertAlmostEqual(result['threshold'], .25489183794256753)
                single = client.post('/api/verify', json=dict(profile_id=profile, attempt=attempt)).json()
                self.assertEqual(single['decision_policy']['calibration_manifest_sha256'],
                                 result['decision_policy']['calibration_manifest_sha256'])
                self.assertEqual(len(client.get('/api/research/recordings').json()['recordings']), 1)
                self.assertEqual(client.post('/api/verify', json={
                    **paired, 'attempt': attempt
                }).status_code, 422)
                # A failed recording must roll back an otherwise successful enrolment.
                bad = client.post('/api/enrol', json=dict(
                    name='Invalid', attempts=[attempt]*5,
                    recording=dict(consent=True, participant='', session='')
                ))
                self.assertEqual(bad.status_code, 422)
                self.assertEqual(len(client.get('/api/profiles').json()), 1)
                for participant in ('p1', 'p2'):
                    response = client.post('/api/verify', json={
                        **paired, 'recording': dict(
                            consent=True, participant=participant, session='day2'
                        )
                    })
                    self.assertEqual(response.status_code, 200, response.text)
                payload = client.get('/api/research/recordings').json()
                self.assertEqual(len(payload['recordings']), 3)
                # Replay tests exercise model routing, not private benchmark scores.
                assets = Path(folder) / 'replay'
                with torch.random.fork_rng(devices=[]):
                    for version, seeds in [('v1', (123, 124)), ('v2', (42, 43))]:
                        target = assets / version
                        target.mkdir(parents=True)
                        shutil.copyfile(module.ROOT / BUNDLE_PATH / 'normalizer.json', target / 'normalizer.json')
                        for seed in seeds:
                            torch.manual_seed(seed)
                            torch.save(KeystrokeEncoder().state_dict(), target / f'encoder_seed{seed}.pt')
                rows = compare_recordings(payload, assets)
                self.assertEqual(len({row['model_sha256'] for row in rows}), 4)
                self.assertEqual(len(rows), 16)
                self.assertEqual(sum(row['genuine'] for row in rows), 8)
                self.assertEqual({row['attempts'] for row in rows}, {1, 2})
                self.assertEqual(len({row['model'] for row in rows}), 4)
                self.assertEqual(client.delete('/api/research/recordings').json()['deleted'], 3)
                self.assertEqual(client.get('/api/research/recordings').json()['recordings'], [])
