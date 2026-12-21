"""Consent-based local timing records for offline model comparison."""
import hashlib
import json
import uuid

from pydantic import BaseModel, Field, StrictBool


class RecordingConsent(BaseModel):
    consent: StrictBool = False
    participant: str = Field(default='', max_length=40, pattern=r'^[a-zA-Z0-9_-]*$')
    session: str = Field(default='', max_length=40, pattern=r'^[a-zA-Z0-9_-]*$')


def reference_key(reference):
    return hashlib.sha256(reference.encode()).hexdigest()


def create_recordings_table(connection):
    connection.execute(
        'CREATE TABLE IF NOT EXISTS research_recordings '
        '(id TEXT PRIMARY KEY, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, '
        'stage TEXT NOT NULL, participant TEXT NOT NULL, session TEXT NOT NULL, '
        'profile_id INTEGER NOT NULL, reference_key TEXT NOT NULL, payload TEXT NOT NULL)'
    )


def record(connection, consent, stage, profile_id, reference, features, mask):
    if not consent.consent:
        return
    if not consent.participant or not consent.session:
        raise ValueError('Recording requires a participant code and session code')
    key = reference_key(reference)
    if stage == 'verification':
        enrolled = connection.execute(
            "SELECT id FROM research_recordings WHERE stage='enrolment' "
            "AND profile_id=? AND reference_key=?", (profile_id, key)
        ).fetchone()
        if enrolled is None:
            raise ValueError('Record five enrolment attempts for this reference before recording probes')
    payload = json.dumps(dict(features=features.tolist(), mask=mask.tolist()))
    connection.execute(
        'INSERT INTO research_recordings '
        '(id, stage, participant, session, profile_id, reference_key, payload) VALUES (?, ?, ?, ?, ?, ?, ?)',
        (uuid.uuid4().hex, stage, consent.participant, consent.session, profile_id, key, payload)
    )
