"""Exercise API authorization using only disposable profiles and recordings."""
from contextlib import ExitStack
import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import src.api.app as api
from src.api.research import create_recordings_table
from src.inference.bundle import BUNDLE_PATH

ORIGIN = 'http://127.0.0.1'
RECORDS = '/api/research/recordings'
ATTEMPT = dict(text=api.PHRASE, events=[
    dict(press=i*120, release=i*120+70) for i in range(len(api.PHRASE))
])
ENROL = dict(name='Test', attempts=[ATTEMPT]*5,
             recording=dict(consent=True, participant='alias', session='day1'))


class AccessTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        shutil.copytree(api.ROOT / BUNDLE_PATH, root / BUNDLE_PATH)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(api, 'ROOT', root))
        with api.db() as conn:
            conn.execute('CREATE TABLE profiles (id INTEGER PRIMARY KEY, name TEXT, reference TEXT, rhythm TEXT)')
            conn.execute("INSERT INTO profiles VALUES (1, 'Legacy', 'private', '[]')")
            create_recordings_table(conn)
            conn.execute("INSERT INTO research_recordings "
                         "(id, stage, participant, session, profile_id, reference_key, payload) "
                         "VALUES ('old','enrolment','alias','day1',1,'old','{}')")
        self.owner = stack.enter_context(TestClient(api.app, base_url=ORIGIN))
        self.other = TestClient(api.app, base_url=ORIGIN)
        self.addCleanup(self.other.close)
        self.owner.post('/api/session').raise_for_status()
        self.profile = self.owner.post('/api/enrol', json=ENROL).raise_for_status().json()
        self.id = self.profile['id']

    def assert_denied(self):
        for method, path, data in [
            ('GET', '/api/profiles', None), ('GET', RECORDS, None), ('DELETE', RECORDS, None),
            ('POST', '/api/enrol', ENROL), ('POST', '/api/enrol', dict(ENROL, replace_profile_id=self.id)),
            ('POST', '/api/verify', dict(profile_id=self.id, attempt=ATTEMPT)),
        ]:
            with self.subTest(method=method, path=path):
                res = self.other.request(method, path, json=data)
                self.assertEqual(res.status_code, 401, res.text)

    def test_missing_forged_and_expired_sessions(self):
        self.assert_denied()
        self.other.cookies.set(api.COOKIE, 'invented')
        self.assert_denied()
        self.other.cookies.clear()
        self.other.post('/api/session').raise_for_status()
        token = self.other.cookies[api.COOKIE]
        with api.db() as conn:
            digest = hashlib.sha256(token.encode()).hexdigest()
            self.assertEqual(conn.execute('UPDATE browser_sessions SET expires=0 WHERE digest=?',
                                          (digest,)).rowcount, 1)
        self.assert_denied()
        self.other.post('/api/session').raise_for_status()
        self.assertNotEqual(self.other.cookies[api.COOKIE], token)

    def test_owner_isolation_and_scoped_deletion(self):
        self.other.post('/api/session').raise_for_status()
        other_id = self.other.post('/api/enrol', json=ENROL).raise_for_status().json()['id']
        self.assertEqual(self.owner.get('/api/profiles').json(), [self.profile])
        for data in [dict(attempt=ATTEMPT), dict(attempts=[ATTEMPT]*2)]:
            denied = self.other.post('/api/verify', json=dict(profile_id=self.id, **data))
            missing = self.other.post('/api/verify', json=dict(profile_id=999, **data))
            self.assertEqual(denied.status_code, 404)
            self.assertEqual(denied.json(), missing.json())
        replace = dict(ENROL, name='Changed', replace_profile_id=self.id)
        self.assertEqual(self.other.post('/api/enrol', json=replace).status_code, 404)
        self.assertEqual(self.other.post('/api/enrol', json=dict(replace, owner='spoof')).status_code, 422)
        self.assertEqual(self.owner.get('/api/profiles').json(), [self.profile])
        for client, expected in [(self.owner, self.id), (self.other, other_id)]:
            result = client.get(RECORDS)
            self.assertEqual(result.headers['cache-control'], 'no-store')
            self.assertEqual([r['profile_id'] for r in result.json()['recordings']], [expected])
        self.assertEqual(self.other.delete(RECORDS).json(), {'deleted': 1})
        self.assertEqual(self.other.delete(RECORDS).json(), {'deleted': 0})
        self.assertEqual(len(self.owner.get(RECORDS).json()['recordings']), 1)
        self.assertEqual(self.owner.post('/api/enrol', json=replace).status_code, 200)

    def test_legacy_data_preserved_and_unclaimed(self):
        self.assertEqual(self.owner.post('/api/verify', json=dict(profile_id=1, attempt=ATTEMPT)).status_code, 404)
        self.assertEqual(self.owner.post('/api/enrol', json=dict(ENROL, replace_profile_id=1)).status_code, 404)
        self.owner.delete(RECORDS).raise_for_status()
        with api.db() as conn:
            self.assertEqual(conn.execute('SELECT owner, reference FROM profiles WHERE id=1').fetchone(),
                             (None, 'private'))
            self.assertEqual(conn.execute('SELECT id FROM research_recordings').fetchall(), [('old',)])

    def test_origin_and_cookie_controls(self):
        for headers in [{'origin':'https://example.org'}, {'sec-fetch-site':'same-site'},
                        {'origin':'http://127.0.0.1:9999'}, {'sec-fetch-site':'cross-site'}]:
            self.assertEqual(self.owner.delete(RECORDS, headers=headers).status_code, 403)
            self.assertEqual(self.owner.get(RECORDS, headers=headers).status_code, 403)
        self.assertEqual(len(self.owner.get(RECORDS).json()['recordings']), 1)
        res = self.other.post('https://demo.example/api/session')
        cookie = res.headers['set-cookie'].lower()
        for flag in ['httponly', 'secure', 'samesite=strict', 'path=/api']:
            self.assertIn(flag, cookie)
        self.assertEqual(self.other.post('http://demo.example/api/session').status_code, 403)
