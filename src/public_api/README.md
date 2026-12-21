# D1 · Stateless inference adapter

**Local evaluation only.** The D1 backend passed the local checks below. Public enrolment and remote inference remain disabled pending dataset and model usage clearance, provider permission to process biometric timings, and hosted acceptance testing. No deployment, public frontend, ONNX conversion or new model was created.

## Architecture and files

Previously, [the local app](../api/app.py#L74) opened SQLite during startup. Its session-bound enrolment stores the reference, phrase and rhythm. Verification reads that profile and optionally records samples. That LOCAL_RESEARCH flow still runs unchanged.

The separate entry point now takes five timing sequences and one or two probes in a single POST. It constructs an in-memory reference per request and returns a decision. The backend does not own a persistent enrolment. A future PUBLIC_INTERACTIVE client would keep the five samples in tab memory and resend them on each explicit comparison. PUBLIC_SHOWCASE requires no API. Neither website mode was implemented in D1.

Five new files, no edits to existing source or release files.

| File | Responsibility |
|---|---|
| [app.py](app.py#L26) | compare (26–35) invokes the existing service. create_app (38–49) validates the bundle on startup. Routes (55–97) have no local research router, docs, session or static mount. |
| [schema.py](schema.py#L9) | Limits (9–15), duplicate-key rejection and JSON decoding (22–31), decode_samples (34–70) checks timing consistency and constructs float32 inputs and masks. |
| [test_public_api.py](../../tests/test_public_api.py#L67) | Startup and isolation (67–87), parity and frozen cutoffs (88–158), invalid input and privacy (159–208), isolated storage audit (209 onward). |
| [benchmark_stateless.py](../../scripts/benchmark_stateless.py#L44) | Synthetic inputs, service and real HTTP timings (18–79), loopback server lifecycle (82 onward). |
| This README | Contract, examples, operating instructions, measurements and acceptance record. |

The pinned [bundle loader](../inference/bundle.py#L55) checks the manifest, configuration, member hashes, paired policy identity and smoke inference before readiness. The [service](../inference/service.py#L40) runs the existing encoder in evaluation mode. [TimingNormalizer.transform](../data/normalization.py#L38) applies the training-fitted signed log and scaling exactly once. InferenceService.enrol (64–73) normalises the five-vector mean. InferenceService.verify (75–90) computes Euclidean distances, averages if paired, then accepts at or below the corresponding frozen cutoff. Neither threshold is supplied by the client. The response omits distances, threshold values, timing previews and embeddings. These diagnostics are unnecessary for a binary demonstration and would reveal extra information about the model.

## Run on this machine

From the repository root use the existing Python 3.13 environment and authorised serving bundle. On a new machine follow [local setup](../../README.md#first-time-setup) and the [bundle installation instructions](../../README.md#restore-the-inference-assets) first. No database, pilot or frontend is needed. Leave the bind address and logging options as shown.

```sh
venv/bin/python -B -m uvicorn src.public_api.app:app --host 127.0.0.1 --port 8011 --no-access-log
```

For the original research app keep using src.api.app:app and the usual local setup. Do not expose the D1 command via a tunnel, public interface or reverse proxy. Stop with Ctrl+C.

## API contract

| Method and route | Success |
|---|---|
| GET /healthz | 200 with `{"ok":true}` if the process can respond |
| GET /readyz | 200 with `{"ready":true,"version":"1.0.0"}` after validation |
| POST /v1/verify | 200 with exactly version (string), attempts (1 or 2) and accepted (boolean). A negative decision is a successful comparison. |

Startup fails closed on a missing or incompatible bundle. A server that has not started may be unreachable. If the app receives readiness or verification requests without an initialised bundle it returns 503. No public enrolment endpoint, session, cookies, arbitrary embeddings, profile or export access. D1 does not enable cross-origin requests.

**Body.** Send uncompressed UTF-8 application/json up to 65,536 bytes. Exactly three fields, with unique keys. No query string on verification.

| Field | Required value |
|---|---|
| version | String `"1.0.0"` matching the active release |
| enrollment | Array of exactly five samples |
| probes | Array of one or two samples |

A sample is 12–70 unpadded rows of three finite JSON numbers in **microseconds**, including fractions. Row order is ascending press time with stable ties. Each row is [H, UD, DD]. H is release minus press, UD is press minus previous release, DD is press minus previous press. First UD and DD must be zero. H and DD must be nonnegative. Negative UD preserves overlap. Later UD equals DD minus the prior H within 0.001 µs. Each absolute interval is at most 60 seconds and every release is within 120 seconds of the first press. No clipping. These are adapter input bounds, not changes to local research eligibility.

The caller must perform phrase checks, sort and keep the first 70 completed events as in [timing_sample](../api/capture.py#L5). The adapter cannot verify typed text or freshness. Do not send text, key names, absolute timestamps, IDs, padded values, masks or thresholds. The adapter converts to seconds before float32 casting, pads to 70 and constructs the mask from row counts.

**Errors** have one field, e.g. `{"error":"invalid_samples"}`. Responses carry Cache-Control no-store. The adapter uses bounded body parsing to avoid the default reflective validation errors. It neither logs payloads nor returns internal exception messages.

| HTTP | Code |
|---|---|
| 400 | invalid_request (malformed UTF-8/JSON, duplicate keys or query on verification) |
| 404 / 405 | not_found / method_not_allowed |
| 409 | version_mismatch |
| 413 / 415 | too_large / unsupported_media_type |
| 422 | invalid_samples (schema, timing or count violation) |
| 500 / 503 | inference_failed / not_ready |

### Verified examples

In another terminal, use the synthetic traces below. No text or personal data is required.

```sh
venv/bin/python - <<'PY'
import httpx

def sample(k):
    return [[70000*k, 0, 0]] + [[70000*k, 50000*k, 120000*k]] * 18

with httpx.Client(base_url='http://127.0.0.1:8011', trust_env=False) as client:
    print(client.get('/readyz').json())
    for probes in [[sample(1)], [sample(1), sample(3)]]:
        body = {'version': '1.0.0', 'enrollment': [sample(1)]*5, 'probes': probes}
        print(client.post('/v1/verify', json=body).json())
PY
```

Observed JSON from the installed model, with one deliberately slowed probe in the second request.

```json
{"version":"1.0.0","attempts":1,"accepted":true}
```

```json
{"version":"1.0.0","attempts":2,"accepted":false}
```

## Verification record

```sh
venv/bin/python -B -m unittest discover -s tests -p test_public_api.py -v
venv/bin/python -B -m unittest discover -s tests
npm test --prefix frontend
npm run build --prefix frontend
venv/bin/python -B -m scripts.browser_check
venv/bin/python -B -m scripts.benchmark_stateless
```

**Parity criteria fixed before testing.** Equal masks, zero padding, exact selected thresholds and decisions. Absolute tolerance 1e-7 seconds on raw timings and 1e-6 on normalised features, embeddings, centroid coordinates, individual and average distances. Zero relative tolerance. This allows small float32 conversion effects with the same CPU model without permitting a decision flip. The separate 1e-5 boundary test checks proximity to each cutoff, not allowable decision error.

- All nine D1 tests passed. Direct reference inputs came from synthetic press/release events through timing_sample. Cases included lengths 12, 13, 19, 69 and 70, ties, zero hold, overlap, variable padding, acceptance and rejection. Synthetic neighbours on both sides of each real cutoff matched the original service. Test-only observation of the service captured intermediate results without exposing an HTTP diagnostic mode.
- Malformed values, non-finite numbers, invalid dimensions/counts, extra fields, bad versions, invalid artifacts, excessive size, malformed JSON and injected inference exceptions were checked. The D0 failure pattern was exercised with a sensitive marker in a bad nested input. Validation and exceptions returned fixed codes. Captured application logs and stdout/stderr had no tested sensitive markers. A separate Uvicorn process check also found no markers in its output.
- A fresh interpreter audited startup and both successful modes for Python file opens with write flags, temporary files/directories and SQLite connections. No such events occurred and the local application module was absent. This covers application behaviour visible to Python audit hooks. It cannot guarantee immediate RAM erasure or prove that the OS, native libraries, future proxies or hosts never retain data.
- All 72 backend tests passed (63 existing plus nine new), nine frontend tests passed and the production build succeeded. Chrome 153 against the separate disposable local app passed both modes, recording consent, return visits, isolation and permitted deletion. The local research tests intentionally use temporary fixtures. TestClient emitted an httpx deprecation warning.

### Local benchmark

macOS arm64, Python 3.13, PyTorch 2.13 CPU, four Torch threads. Synthetic timing sequences, seed 123. Median / p95 elapsed milliseconds for 60 sequential trials after five warmups per operation. Comparison includes enrolment, normalisation, both encoder calls, scoring and decision. HTTP uses a persistent loopback httpx client and Uvicorn in the same process with pre-encoded JSON. Includes transport, validation and response decoding. Excludes TLS, external network, browser capture and client-side payload construction.

| Events per sample | Probes | Compact JSON bytes | Comparison ms | HTTP ms |
|---:|---:|---:|---:|---:|
| 19 | 1 | 2,442 | 0.718 / 0.762 | 1.382 / 1.512 |
| 19 | 2 | 2,836 | 0.809 / 0.849 | 1.407 / 1.526 |
| 70 | 1 | 9,018 | 1.480 / 1.545 | 2.329 / 2.394 |
| 70 | 2 | 10,508 | 1.785 / 1.882 | 2.682 / 2.958 |

- Single-sample embedding including normalisation took 0.256 / 0.279 ms at 19 events and 0.494 / 0.518 ms at 70. Five-sample enrolment took 0.445 / 0.513 and 0.967 / 0.985 ms respectively.
- First bundle load after imports including smoke inference took 3.119 ms. Ten warm loads after five warmups gave 1.202 / 1.254 ms. Separate fresh CLI process launch to a successful readiness response took approximately 665 ms in one run.
- RSS at readiness was 220.94 MiB. Peak process RSS from macOS /usr/bin/time -l was 237.64 MiB, including benchmark client, repeated model loads and concurrent trials. psutil is optional for live RSS reporting.
- Four simultaneous paired requests completed in 4.979 / 5.261 ms per whole burst at 19 events and 7.538 / 7.678 ms at 70. Twenty bursts per length after five warmups. This is a local smoke test, not a capacity guarantee.

## Manual acceptance and next gate

1. With the authorised bundle installed, start only the loopback command above. Confirm health, readiness and version. Check that /docs and /api/profiles return 404.
2. Run the two examples. Confirm only the three documented response fields appear and no cookie is set.
3. Replace one timing value with a synthetic string marker. Confirm 422, no reflected value, no-store and no marker in logs. Try an unsupported version and expect 409.
4. Run the targeted tests for the temporary artifact corruption and persistence checks. Do not modify the real bundle. Stop the server and rerun the local regression commands if needed.

**Remaining limits.** A caller can replay or fabricate all samples. This is a comparison, not authentication. Neither browser accuracy nor a hosting provider has been validated. No new visitor-facing consent, persistent browser storage, CORS deployment policy, rate limiting, worker admission controls or operational deadlines are included. Do not expose this entry point. Server logs outside the tested invocation and upstream data handling require separate review.

**D2 requires explicit approval.** First agree on shared JS fixtures matching the microsecond contract, user consent for resending all five timing sequences, memory-only ownership, reset and failure handling. Keep the showcase independent. The future Try section must explain that public enrolment and remote inference are disabled pending dataset usage and provider biometric-processing permissions. A disabled button alone cannot restrict an API. Keep the backend undeployed.

## D1 acceptance matrix

| Requirement | Status | Evidence |
|---|---|---|
| Isolated app, no research or artifact endpoints | PASS | Route allowlist, cold process import and HTTP checks |
| Pinned model, normalizer, policies and startup rejection | PASS | Loader and missing/tampered bundle tests |
| Valid one- and two-probe requests | PASS | In-process and loopback examples |
| Variable lengths, masks, padding and numeric validation | PASS | Boundary and malformed sample tests |
| Embeddings, centroids, distances and decisions | PASS | Direct-service parity and cutoff neighbours |
| Minimal output, no reflected values or sensitive application logs | PASS | Validation, exception, debug and CLI canaries |
| No application-level biometric database or temporary files | PASS | Isolated Python audit and source review |
| Existing local research functionality | PASS | Backend/frontend suites, build and Chrome |
| Local performance and payload measurements | PASS | Synthetic benchmark above |
| Hosted performance, data-handling permissions and infrastructure retention | NOT VERIFIED | Outside D1. Deployment blocked |
| Future browser transport and memory/reset behaviour | NOT VERIFIED | D2 not started |
