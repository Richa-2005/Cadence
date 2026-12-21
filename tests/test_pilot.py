from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from pydantic import ValidationError

from scripts.pilot import database, inspect, summarize
from src.api.research import RecordingConsent, create_recordings_table


def event(n, visit='visit2', time='2026-01-02 10:00:00'):
    return dict(participant='p01', session=visit, created_at=time, profile_id=1,
                reference_key='ref', stage='enrolment' if n == 5 else 'verification',
                sample=dict(features=[[[.07, 0, 0], [.08, .02, .09]] + [[0, 0, 0]]*68]*n,
                            mask=[[True]*2 + [False]*68]*n))


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.enrol = event(5, 'visit1', '2026-01-01 10:00:00')

    def test_window_and_visit_labels(self):
        rows = [self.enrol, event(1), event(2, 'visit1'),
                event(2, time='2026-01-02 09:59:59'), event(2)]
        self.assertEqual(summarize(rows, 'p01'), dict(
            enrolments=1, single=1, same_visit=1, under_24h=1, eligible_pairs=1))

    def test_rejects_unlinked_or_malformed_records(self):
        for change in [dict(participant='p02'), dict(profile_id=2), dict(reference_key='old'),
                       dict(created_at='2025-12-31 09:00:00'), dict(session=''),
                       dict(sample=event(3)['sample']), dict(sample=dict(mask=[], features=[]))]:
            with self.subTest(fields=list(change)), self.assertRaises(ValueError):
                summarize([self.enrol, dict(event(2), **change)], 'p01')
        for rows in [[event(2)], [self.enrol, self.enrol]]:
            with self.assertRaises(ValueError):
                summarize(rows, 'p01')

    def test_consent_requires_explicit_boolean(self):
        self.assertFalse(RecordingConsent().consent)
        for value in ['true', 1, 'yes']:
            with self.assertRaises(ValidationError):
                RecordingConsent(consent=value)

    def test_check_reads_only_requested_database(self):
        with tempfile.TemporaryDirectory() as root:
            path = database(Path(root), 'p01')
            with self.assertRaises(ValueError):
                database(Path(root), '../p01')
            path.parent.mkdir(parents=True)
            with closing(sqlite3.connect(path)) as conn, conn:
                create_recordings_table(conn)
                for i, row in enumerate([self.enrol, event(2)]):
                    conn.execute('INSERT INTO research_recordings VALUES '
                                 '(:id,:created_at,:stage,:participant,:session,:profile_id,:reference_key,:payload)',
                                 dict(row, id=str(i), payload=json.dumps(row['sample'])))
            self.assertEqual(inspect(path, 'p01')['eligible_pairs'], 1)
            other = database(Path(root), 'p02')
            with self.assertRaises(sqlite3.OperationalError):
                inspect(other, 'p02')
            self.assertFalse(other.exists())
