# Cadence local interface

Complete [first-time setup](../README.md#first-time-setup), then start the model API from the repository root:

```sh
venv/bin/python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

In another terminal, start the interface:

```sh
npm run dev --prefix frontend -- --port 5173
```

Open http://127.0.0.1:5173. Vite proxies `/api` to the local API. The backend
requires the [versioned serving bundle](../README.md#restore-the-inference-assets)
in `artifacts/serving/1.0.0/`. The installer restores this ignored directory from the separately supplied model ZIP. Profile references and a hold-time preview
are stored in `artifacts/local_profiles.sqlite3`. The demo has no online account
authentication and is intended for loopback/local use. Access is scoped to a
30-day browser cookie. Use a dedicated browser profile. See [storage and
privacy](../README.md#storage-and-privacy) for expiry and legacy profiles.

Choose or randomise a 12–60 character reference phrase and type it five times
to enrol, then make a separate verification attempt. To replace an existing
reference, select it under enrolment or choose Change my reference. Its old
reference stays active until all five replacement attempts have been submitted. Physical-keyboard timing capture retains completed Shift/Backspace
keystrokes, ignores repeats, sorts press times stably, and converts milliseconds
to seconds. Partial key capture is cleared if focus is lost. Pasting is disabled.
The first 70 completed key events are used, matching training truncation.
Browser capture has not been calibrated against production conditions.

Scores are Euclidean distances, not probabilities. The backend selects a frozen
Aalto development cutoff for one attempt or the mean distance of two attempts.
Both target 1% development FAR. Browser performance remains uncalibrated.
The API checks the bundle and rejects request-supplied thresholds.
The illustrative waveforms in the explanation are not model
outputs. Results show hold-time previews; the actual score uses all three timing
channels and the averaged enrolment embedding.

Typography loads from Google Fonts with readable local fallbacks. Build with
`npm run build --prefix frontend`. Backend tests: `venv/bin/python -m unittest
discover -s tests -v` from the repository root.
