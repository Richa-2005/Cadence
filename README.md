# Cadence

**Your password is what you know. Your typing rhythm is how you move.**

Cadence is an experimental keystroke-biometric verification project. It learns
representations of typing timings, creates a reference from five enrolment
attempts, and compares a new attempt with that reference.

The local demo includes a React interface, FastAPI inference backend, and SQLite
profile storage. Model development and large-dataset experiments run on Kaggle;
using the local demo does not require a Kaggle connection or the training datasets.

## Run locally

Use CPython 3.13 and Node.js 22.12+ with npm. The tested environment is
macOS on Apple silicon, Python 3.13.0, Node 22.23.5 and npm 10.9.9.
The shell commands below run from the repository root. Internet access is
needed for the initial dependency install. Chrome is only needed for the
automated browser check.

### First-time setup

**Model availability.** This public checkout contains source code only.
The backend, full Python test suite and browser check require a separately
provided `cadence-serving-1.0.0.zip`. There is currently no public download.
The frontend tests and production build can run without model weights.

Clone the repository and install dependencies.

```sh
git clone https://github.com/Richa-2005/Cadence.git
cd Cadence
python3.13 -m venv venv
venv/bin/python -m pip install -r requirements-demo.txt
venv/bin/python -m pip check
npm ci --prefix frontend
```

The demo pins Python dependencies separately from the broader research
environment in `requirements.txt`. npm uses `frontend/package-lock.json`.
No training data, notebooks, private checkpoints or existing database are needed.

### Restore the inference assets

If you have the trusted serving archive, create the `release/` directory
and place the unmodified file at `release/cadence-serving-1.0.0.zip`.
Its SHA-256 is `5fe095cb29a80fc14746b0620a880e114adc9c79c0b7c8437caa0a293d64a92b`.
Check it on macOS with `shasum -a 256 release/cadence-serving-1.0.0.zip`.

Install the verified bundle before starting the API.

```sh
venv/bin/python -m scripts.serving_bundle install
```

The installer accepts exactly four files. It stages them locally, verifies
the manifest against the digest pinned in `src/inference/bundle.py`, checks
all file hashes and runs a CPU inference check before installing.

```text
artifacts/serving/1.0.0/
  manifest.json     # version, encoder and feature configuration, file hashes
  encoder.pt        # seed 123 encoder weights
  normalizer.json
  thresholds.json   # one- and two-probe Aalto development policies
```

Repeat installation verifies the existing directory. If it fails, check the
source version and ZIP digest. Move only the conflicting version directory
aside before retrying. Keep the separate profile database private.

**Maintainers.** To rebuild from the original research exports in
`artifacts/v1/` and `artifacts/v2/`, run `venv/bin/python -m src.inference.build_bundle`.
To reproduce the distributable from a verified installation, run
`venv/bin/python -m scripts.serving_bundle package`. It packages only the four
listed files. Never distribute the entire artifacts directory. Review model
and dataset redistribution terms before publishing. Issue a new version and
review the pinned manifest whenever weights or calibration change.

### Terminal 1: start the backend

```sh
venv/bin/python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

API documentation is available at [localhost:8000/docs](http://127.0.0.1:8000/docs).

### Terminal 2: start the frontend

```sh
npm run dev --prefix frontend -- --port 5173 --strictPort
```

Open **[localhost:5173](http://127.0.0.1:5173/)**. Keep both terminals running.
Stop either server with `Ctrl+C` in its terminal.

Vite forwards `/api` requests to `http://127.0.0.1:8000`. No separate frontend
API configuration is needed for these commands.

### Check the connection

```sh
curl http://127.0.0.1:8000/api/health
```

`"ready": true` means the model and decision policy loaded successfully. If the
page says the API is unavailable, check Terminal 1. If it says model assets are
unavailable, restore the complete matching bundle above and restart the backend.
If a port is occupied, stop the previous server before starting another instance.

## Try the demo

1. Under **Enrol**, create a profile name or choose a reference to replace.
2. Choose a random phrase or enter a 12–60 character keyboard phrase.
3. Type the phrase naturally five times, saving each attempt.
4. Under **Verify**, select the profile and type its saved phrase again.
5. Read **Accepted / Not accepted**, then inspect the explanation and timing preview.

Use a physical keyboard. Paste and held-key repeats are disabled. Corrections and
completed Shift events contribute timing information. Interrupted key capture is
cleared if focus is lost. Changing the enrolment phrase clears pending attempts;
replacing a reference requires five new attempts before the stored reference changes.

The result is an experimental comparison, not proof of identity. A slow or natural
attempt can produce different scores; a few successful manual checks do not
establish authentication accuracy.

## Model and decision policy

Each completed keystroke becomes three timings in seconds:

- **H:** release minus press for the current key.
- **UD:** current press minus previous release; negative values preserve overlap.
- **DD:** current press minus previous press.

Events are sorted by press time and padded/truncated to 70 events with a mask.
Invalid real timings are rejected. A training-fitted signed-log transform and
per-channel standardisation are applied before inference.

```text
Browser key events
  → H / UD / DD features and sequence lengths
  → normalisation
  → masked 1D CNN (3 → 32 → 64 channels)
  → packed LSTM (hidden size 64)
  → projection and L2 normalisation
  → 64-dimensional embedding
  → Euclidean distance to an enrolled reference
  → fixed backend decision
```

The encoder has 43,968 parameters. Enrolment averages five embeddings and
L2-normalises their mean. A distance of zero means identical embeddings; lower
values indicate more similar model representations. The value is not a probability
or confidence percentage.

The demo explicitly uses the seed-123 mixed model. Its backend-owned cutoffs are
**0.21019408793801697** for one attempt and **0.25489183794256753** for two
attempts. Both use the same Aalto development calibration cohort, five-sample
enrolment and **target 1% development FAR**. Users cannot override the cutoff through the UI or
verification request. The API checks asset hashes when loading this policy.

**This does not imply a 1% false-accept rate on browser input.** Live-browser typing
and custom phrases have not been calibrated. Keep this demo separate from real
account-access decisions.

## Evaluated v1 results

Both models use fixed epoch-35 mixed-training checkpoints. Five-sample enrolment
uses selection seed 42. The following are held-out results, not training metrics:

| Evaluation | Model seed 123 | Model seed 124 |
| --- | ---: | ---: |
| Aalto unseen-subject, single-session enrolment EER | 8.25% | 8.33% |
| CMU unseen-subject, cross-session enrolment EER | 18.45% | 18.54% |
| Aalto test FAR at the development 1%-FAR threshold | 0.99% | 1.00% |
| Aalto test FRR at that threshold | 58.20% | 60.00% |
| CMU test FAR at the development 1%-FAR threshold | 6.12% | 4.83% |
| CMU test FRR at that threshold | 44.05% | 49.17% |

EER is the approximate operating point where false-accept and false-reject rates
balance. Descriptive test EER thresholds were not substituted for the frozen
development thresholds. Aalto and CMU have different protocols and are not directly
comparable benchmarks. CMU shows a substantial unseen-subject generalisation gap;
strict-threshold rejection remains high. These are experimental v1 baseline results.

## Storage and privacy

Use a dedicated browser profile on a trusted machine. Opening the demo calls
`POST /api/session` to create or resume a private session. A host-only HttpOnly
cookie with SameSite Strict is valid for 30 days from creation. Use the same
hostname and browser profile on return. Tabs and people sharing that cookie
share access. Cookies are shared across ports on a host. Run only trusted
services there. Keep this demo on loopback.

The API stores a digest of the session secret. Profile listing, replacement,
verification, recording download and deletion are scoped to that session.
A missing or expired session returns 401. Another session's profile ID returns
404. There is no global recording endpoint or online account recovery.

SQLite stores labels, phrases, reference embeddings, model identifiers, timing
previews and optional volunteer timing sequences in `artifacts/local_profiles.sqlite3`.
Protect the database and downloaded files as biometric data. Clearing cookies
or reaching expiry loses access without deleting the data. Prior profiles with
no recorded owner remain on disk and cannot be claimed through the API.
Re-enroll to create a new accessible profile. Delete volunteer recordings
before clearing cookies if you want them removed.

`artifacts/`, datasets, virtual environments, dependency folders and frontend builds
are ignored by Git. The local demo has no online account authentication and should
be run on the loopback addresses shown above. Typography uses Google Fonts with
local font fallbacks; inference runs locally.

## Tests and frontend build

```sh
# Full backend tests require the ZIP and installed serving bundle.
venv/bin/python -m unittest discover -s tests -v

# Run React component tests with simulated keyboard events and mocked HTTP responses.
npm test --prefix frontend

# Type-check and produce frontend/dist/.
npm run build --prefix frontend

# End-to-end check with installed Google Chrome and a disposable local database.
venv/bin/python -m scripts.browser_check
```

The suite covers pair validity and split boundaries, cached/in-memory loading,
normalisation, encoder masking and gradients, training/resume, mining, local
inference, browser-event conversion, profile replacement and backend-owned decisions.

The frontend build alone does not start or bundle the Python model server. Use the
two-terminal development commands above for the working integrated demo.

## Project layout

```text
frontend/         React, TypeScript and Vite interface
src/api/          FastAPI endpoints, event conversion, decision policy
src/inference/    Encoder loading, enrolment and verification
src/models/       CNN–LSTM encoder and contrastive loss
src/data/         Parsers, subject splits, pairs, loading and normalisation
src/training/     Aalto trainer, resume, hard-negative mining and diagnostics
release/          Separately supplied serving ZIP (ignored)
scripts/          Bundle installer and isolated browser check
tests/            Automated checks
artifacts/        Local model assets and profiles (not tracked)
data/             Raw/processed datasets (not tracked)
```

## Development workflow and current scope

Develop and test code locally, commit it to GitHub, and pull it into Kaggle for
large-dataset or GPU work. Raw data and checkpoints do not belong in Git. The v1
notebook workflow included controlled Aalto/CMU mixing, session-separated CMU
checks, enrolment calibration and frozen-threshold test evaluation. The repository CLI `src/training/train.py` covers Aalto training with optional
mining. Reproducing the full mixed training run requires additional notebook steps.

The local interface and inference path are implemented. Next work includes
consolidating the evaluated notebook workflow, opt-in browser-data collection,
live calibration and a v2 development protocol that represents unseen users.
The already inspected v1 test sets are no longer fresh independent evidence for
changes guided by their results.

## Two-attempt verification and volunteer recordings

Choose **Verify**, select a profile, and choose **Two attempts · combined
result**. Save the first attempt, type the same prompted phrase again, and
compare. The backend averages both distances and uses a frozen two-probe
Aalto development cutoff tied to the v1 seed-123 encoder. The result shows
both distances and their average. That cutoff still needs live calibration.
Both modes use the same serving bundle. Only offline research comparisons need the additional research checkpoints.

For an evaluation pilot, expand **Volunteer recording** and enable consent
before enrolment. Use an alias such as `volunteer_01` and a session code such
as `day_1`. Existing profiles need recorded enrolment to supply the raw five
reference samples for offline replay. Return in a later session, change the
session code, choose two attempts, and record probes. When someone types
against another profile in the same supervised browser session, enter the current typist's participant code.
Use consistent session codes across the volunteer study.

Download this browser session’s recordings through that panel. The JSON contains timing
sequences in seconds, masks, participant and session codes, a profile ID,
a reference identifier and capture timestamps. Store the export privately.
The panel can delete this browser session’s volunteer records after confirmation. This turns
recording off and clears pending attempts. Enrolled profiles remain available.

Optional research replay requires the original v1 and v2 model exports, excluded from the demo. Automated replay tests use seeded temporary encoders. To score the research checkpoints on those recordings, run

```bash
venv/bin/python -m src.inference.compare_live \
  --recordings /absolute/path/cadence-recordings.json \
  --out-path artifacts/live_comparison.csv
```

The scorer uses the first probe for the one-attempt condition and averages
both probes for the two-attempt condition. It includes records with two
probes and a different session code from the recorded enrolment, producing
model fingerprints, distances and genuine/impostor labels. Collect probes
against own and other profiles to measure both errors. Split volunteer
identities into calibration and evaluation groups before choosing live
cutoffs. The CSV provides the scores needed for that comparison.

Once recordings cover distinct calibration and evaluation volunteers, pass
both groups to produce a JSON report with per-model cutoffs, achieved error
rates and counts as well as the CSV. Both the current typist and the owner
of the claimed profile must belong to the specified group. For example:

```bash
venv/bin/python -m src.inference.compare_live \
  --recordings /absolute/path/cadence-recordings.json \
  --out-path artifacts/live_comparison.csv \
  --calibration-participants volunteer_01 volunteer_02 \
  --evaluation-participants volunteer_03 volunteer_04
```

Each group needs genuine and impostor recordings. The example group size
is a software pilot. Error rates from a few volunteers have high uncertainty.
