"""Local demo API. Start: venv/bin/python -m uvicorn src.api.app:app --port 8000."""
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict
import hashlib
import json
import secrets
import time
from pathlib import Path
import sqlite3
import threading

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ConfigDict

from src.api.capture import timing_sample
from src.inference.bundle import BUNDLE_PATH, load_bundle
from src.api.research import RecordingConsent, create_recordings_table, record
from src.inference.service import EnrolledReference

ROOT = Path(__file__).resolve().parents[2]
PHRASE = 'the rhythm is yours'
LOCK = threading.Lock()


class Event(BaseModel):
    press: float = Field(ge=0)
    release: float = Field(ge=0)


class Attempt(BaseModel):
    text: str = Field(max_length=100)
    events: list[Event] = Field(min_length=2, max_length=500)


class EnrolRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str = Field(min_length=1, max_length=40)
    phrase: str = Field(default=PHRASE, min_length=12, max_length=60)
    replace_profile_id: int | None = None
    attempts: list[Attempt] = Field(min_length=5, max_length=5)
    recording: RecordingConsent = Field(default_factory=RecordingConsent)


class VerifyRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    profile_id: int
    attempt: Attempt | None = None
    attempts: list[Attempt] | None = Field(default=None, min_length=2, max_length=2)
    recording: RecordingConsent = Field(default_factory=RecordingConsent)


@contextmanager
def db():
    database = getattr(app.state, 'database', ROOT / 'artifacts/local_profiles.sqlite3')
    connection = sqlite3.connect(database)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def sample(attempt, phrase=PHRASE):
    if attempt.text != phrase:
        raise ValueError('Type the displayed phrase exactly')
    if len(attempt.events) < len(phrase):
        raise ValueError('Incomplete keystroke capture; please retry')
    return timing_sample(attempt.events)


@asynccontextmanager
async def lifespan(app):
    app.state.bundle = load_bundle(ROOT / BUNDLE_PATH)
    with db() as connection:
        connection.execute('CREATE TABLE IF NOT EXISTS profiles (id INTEGER PRIMARY KEY, name TEXT NOT NULL, reference TEXT NOT NULL, rhythm TEXT NOT NULL)')
        create_recordings_table(connection)
        columns = {row[1] for row in connection.execute('PRAGMA table_info(profiles)')}
        if 'phrase' not in columns:
            connection.execute("ALTER TABLE profiles ADD COLUMN phrase TEXT NOT NULL DEFAULT 'the rhythm is yours'")
        # Legacy profiles have no verifiable owner. Never assign them to a new visitor.
        if 'owner' not in columns:
            connection.execute('ALTER TABLE profiles ADD COLUMN owner TEXT')
        connection.execute('CREATE INDEX IF NOT EXISTS profiles_owner ON profiles(owner)')
        connection.execute('CREATE INDEX IF NOT EXISTS recording_profile ON research_recordings(profile_id)')
        connection.execute('CREATE TABLE IF NOT EXISTS browser_sessions '
                           '(digest TEXT PRIMARY KEY, expires INTEGER NOT NULL)')
    yield


app = FastAPI(title='Cadence local demo', lifespan=lifespan)


COOKIE = 'cadence_session'
SESSION_SECONDS = 30 * 24 * 60 * 60


@app.middleware('http')
async def protect_api(request: Request, call_next):
    if not request.url.path.startswith('/api/'):
        return await call_next(request)
    origin = request.headers.get('origin')
    site = request.headers.get('sec-fetch-site')
    if ((origin and origin != f'{request.url.scheme}://{request.url.netloc}')
            or site not in (None, 'none', 'same-origin')
            or (request.url.scheme != 'https' and request.url.hostname not in ('localhost', '127.0.0.1', '::1'))):
        return JSONResponse({'detail': 'Use the same origin as the demo'}, status_code=403)
    response = await call_next(request)
    response.headers['Cache-Control'] = 'no-store'
    return response


def session_owner(request: Request):
    token = request.cookies.get(COOKIE)
    if not token:
        return None
    digest = hashlib.sha256(token.encode()).hexdigest()
    with db() as connection:
        row = connection.execute('SELECT digest FROM browser_sessions WHERE digest=? AND expires>?',
                                 (digest, int(time.time()))).fetchone()
    return row[0] if row else None


def require_owner(request: Request) -> str:
    owner = session_owner(request)
    if owner is None:
        raise HTTPException(401, 'Browser session unavailable. Enable cookies and reload the demo.')
    return owner


@app.post('/api/session')
def start_session(request: Request, response: Response):
    if session_owner(request) is None:
        token = secrets.token_urlsafe(32)
        digest = hashlib.sha256(token.encode()).hexdigest()
        now = int(time.time())
        with db() as connection:
            connection.execute('DELETE FROM browser_sessions WHERE expires<=?', (now,))
            connection.execute('INSERT INTO browser_sessions (digest, expires) VALUES (?, ?)',
                               (digest, now + SESSION_SECONDS))
        response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, path='/api',
                            httponly=True, secure=request.url.scheme == 'https', samesite='strict')
    return health()


@app.get('/api/health')
def health():
    bundle = app.state.bundle
    return dict(ready=True, phrase=PHRASE, model='v1 · seed 123', local=True,
                paired_ready=2 in bundle.policies, bundle_version=bundle.version)


@app.get('/api/profiles')
def profiles(owner: str = Depends(require_owner)):
    with db() as connection:
        rows = connection.execute('SELECT id, name, phrase FROM profiles WHERE owner=? ORDER BY id DESC', (owner,)).fetchall()
    return [dict(id=row[0], name=row[1], phrase=row[2]) for row in rows]


@app.post('/api/enrol')
def enrol(request: EnrolRequest, owner: str = Depends(require_owner)):
    try:
        if not request.name.strip():
            raise ValueError('Enter a profile name')
        if not request.phrase.isascii() or request.phrase.strip() != request.phrase or not request.phrase.strip():
            raise ValueError('Use a phrase of 12–60 characters without leading or trailing spaces')
        if request.replace_profile_id is not None:
            with db() as connection:
                if not connection.execute('SELECT 1 FROM profiles WHERE id=? AND owner=?',
                                          (request.replace_profile_id, owner)).fetchone():
                    raise HTTPException(404, 'Profile not found')
        samples = [sample(attempt, request.phrase) for attempt in request.attempts]
        x, mask = np.concatenate([a for a, _ in samples]), np.concatenate([b for _, b in samples])
        with LOCK:
            reference = app.state.bundle.service.enrol(x, mask)
        rhythm = x[0, mask[0], 0].tolist()
        with db() as connection:
            if request.replace_profile_id is None:
                cursor = connection.execute('INSERT INTO profiles (name, reference, rhythm, phrase, owner) VALUES (?, ?, ?, ?, ?)',
                                            (request.name.strip(), json.dumps(asdict(reference)), json.dumps(rhythm), request.phrase, owner))
                profile_id = cursor.lastrowid
            else:
                profile_id = request.replace_profile_id
                cursor = connection.execute('UPDATE profiles SET name=?, reference=?, rhythm=?, phrase=? WHERE id=? AND owner=?',
                                            (request.name.strip(), json.dumps(asdict(reference)), json.dumps(rhythm), request.phrase, profile_id, owner))
                if cursor.rowcount != 1:
                    raise HTTPException(404, 'Profile not found')
            record(connection, request.recording, 'enrolment', profile_id,
                   json.dumps(asdict(reference)), x, mask)
        return dict(id=profile_id, name=request.name.strip(), phrase=request.phrase)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@app.post('/api/verify')
def verify(request: VerifyRequest, owner: str = Depends(require_owner)):
    with db() as connection:
        row = connection.execute('SELECT reference, rhythm, phrase FROM profiles WHERE id=? AND owner=?', (request.profile_id, owner)).fetchone()
    if row is None:
        raise HTTPException(404, 'Profile not found')
    try:
        if (request.attempt is None) == (request.attempts is None):
            raise ValueError('Supply one attempt or exactly two attempts')
        attempts = request.attempts if request.attempts is not None else [request.attempt]
        samples = [sample(attempt, row[2]) for attempt in attempts]
        x = np.concatenate([a for a, _ in samples])
        mask = np.concatenate([b for _, b in samples])
        policy = app.state.bundle.policies[len(attempts)]
        with LOCK:
            result = app.state.bundle.service.verify(x, mask, EnrolledReference(**json.loads(row[0])), threshold=policy['threshold'], attempts=len(attempts))
        with db() as connection:
            record(connection, request.recording, 'verification', request.profile_id, row[0], x, mask)
        return dict(**result, rhythm=x[-1, mask[-1], 0].tolist(), reference_rhythm=json.loads(row[1]),
                    decision_policy=policy,
                    note=f'Uses a frozen {policy["source"]} cutoff. Live browser calibration is pending.')
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@app.get('/api/research/recordings')
def export_recordings(owner: str = Depends(require_owner)):
    with db() as connection:
        rows = connection.execute(
            'SELECT id, created_at, stage, participant, session, profile_id, reference_key, payload '
            'FROM research_recordings WHERE profile_id IN (SELECT id FROM profiles WHERE owner=?) '
            'ORDER BY created_at, rowid', (owner,)
        ).fetchall()
    return dict(version=1, units='seconds', feature_names=['H', 'UD', 'DD'],
                recordings=[dict(zip(
                    ('id', 'created_at', 'stage', 'participant', 'session', 'profile_id',
                     'reference_key', 'sample'), (*row[:-1], json.loads(row[-1]))
                )) for row in rows])


@app.delete('/api/research/recordings')
def delete_recordings(owner: str = Depends(require_owner)):
    with db() as connection:
        cursor = connection.execute(
            'DELETE FROM research_recordings WHERE profile_id IN (SELECT id FROM profiles WHERE owner=?)',
            (owner,))
    return dict(deleted=cursor.rowcount)
