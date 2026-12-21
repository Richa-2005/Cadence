# Cadence · Static showcase

**[Cadence is live on Cloudflare Pages](https://cadence-ml.pages.dev/).** Direct Upload serves static files only. The site collects no typing samples and performs no verification. The React application and stateless inference adapter run locally with a private serving bundle.

## Build and preview

Run from the repository root with Node 22 (tested 22.23.5). The build uses only Node built-ins. No npm install, Python model, variables, secrets, account or database is required to build.

```sh
node frontend/showcase/build.mjs
node frontend/showcase/build.mjs --inspect
python3 -m http.server 4174 --bind 127.0.0.1 --directory frontend/dist-showcase
```

Open [the loopback preview](http://127.0.0.1:4174/) and stop the server with Ctrl+C. Python is only a convenient local file server. To repeat the browser test after building, use the existing frontend development dependencies, installed Chrome and Python 3.

```sh
node frontend/e2e/showcase.mjs
```

An optional path argument saves screenshots outside the release output. Tests start and stop their own loopback static server. Do not put screenshots inside dist-showcase.

### Cloudflare Pages deployment settings

| Setting | Value |
|---|---|
| Root | Repository root in a reviewed source checkout |
| Framework | None |
| Build command | `node frontend/showcase/build.mjs` |
| Output | `frontend/dist-showcase` only |
| Runtime | Node 22 for builds, none on the server at request time |
| Paths | Root document with fragment anchors, relative media, no client router, Functions, redirects or proxy |
| Configuration | No secrets or public API origin. No analytics, third-party scripts or web fonts. No worker or inference backend. |

Prefer a reviewed direct upload of the six-file output if repository access is unnecessary. Do not point hosting at the project root, frontend, frontend/dist, the showcase source, docs, data, release, artifacts or media directories. The existing app's build command produces a different site. Check [Pages build configuration](https://developers.cloudflare.com/pages/configuration/build-configuration/), [asset limits](https://developers.cloudflare.com/pages/platform/limits/) and [custom headers](https://developers.cloudflare.com/pages/configuration/headers/) before future uploads. Each file is below the 25 MiB cap. Local Python serving does not apply Pages response-header rules. The page also declares a restrictive meta content security policy.

## Implementation and inventory

The local React application imports capture, cookies and profile APIs. A small static entry avoids that dependency graph, React runtime packaging, Vite public-directory copying and environment substitution. Native buttons, SVG, details, fragment links and video controls are sufficient. The product keeps the warm paper, rust, green, pulse mark, serif headlines and existing headline, using system fonts. No typed input or simulated verification. The word “type” is a predetermined illustration.

| Source changes | Purpose |
|---|---|
| Modified `.gitignore` | Added only the isolated output directory exclusion. Preserved pre-existing changes. |
| New `frontend/showcase/index.html`, `site.css`, `mark.svg` | Overview and navigation, eight-step pipeline, shared training and verification diagrams, model evaluation, engineering, demo, limitations, restricted Try notice and references |
| New `frontend/showcase/site.js`, `results.js` | Synthetic overlap/pause timeline, local CPU times and measured protocol comparisons |
| New `frontend/showcase/demo.html`, `demo.js` | Click-to-load C17 player, caption context, written walkthrough and failure state |
| New `frontend/showcase/build.mjs`, `inventory.json`, `_headers` | Explicit assembly, hashes, output inspection and Pages policies |
| New `frontend/e2e/showcase.mjs` | Static-site browser acceptance and evidence checks |
| New `frontend/showcase/README.md` | This implementation report and operating guide |

The original [recording](../../media/cadence-demo.mp4) was reused unchanged. No existing app, backend, research report, private checklist, model or threshold was edited in D4-A.

### Production files inspected

| File | Bytes | Source |
|---|---:|---|
| index.html | 18,462 | Page with the local demonstration section inserted |
| site.js | 5,749 | Three reviewed browser scripts concatenated |
| site.css | 11,814 | Local CSS |
| mark.svg | 262 | Original vector brand mark |
| _headers | 329 | Static host policy |
| cadence-demo.mp4 | 2,341,364 | SHA-256 pinned C17 recording |
| **Total** | **2,377,980** | **36,616 bytes excluding the video** |

[Inventory](inventory.json) pins every output digest. [Build assembly](build.mjs#L14) reads only named files. Inspection checks exact membership, regular files, byte equality, hashes, file size, and markers for routes, tracking, storage, secret material and model references. Unexpected output files stop the build. After an intentional change, compare `node frontend/showcase/build.mjs --digests` against the inventory and review the source and generated differences before updating hashes. Do not blindly refresh a mismatched inventory. A hash check establishes file identity, not publication rights.

A clean copy containing just the build inputs and clip produced identical bytes with a synthetic VITE secret set. The unlisted-file negative check failed closed. Each generated file was also checked against actual serving member bytes and selected secret, SQLite and cookie markers. No matches. Only the captioned synthetic recording is binary. No model, normalizer, raw dataset, volunteer trace, research export, local profile, database, source map or environment file appears in the six-file output.

## Final refinement

The hero identifies the verification task and the Siamese CNN–LSTM. The system flow and the two architecture diagrams are semantic HTML and CSS. The training and scoring paths use separate illustrations. Layer details and experimental methods expand on demand. The public access notice has no launch promise.

The matched Aalto chart uses the original [probe comparison](../../README.md) and [replay](../../scripts/compare_probes.py). Of 1,000 genuine trials, 579 were rejected with one probe and 470 with two. Both rejected 405, so 174 improved, 65 reversed and 356 were accepted in both modes. Impostor trials reuse identities. The change measures both scoring and recalibration. No participant data or plot exports enter the chart.

Richa Gupta’s implementation credit follows commits 1cda42d (normalisation), 1227445 (pair generation), 31b530d (encoder and loss), 40de183 (training), a21016d (application) and fec2305 (serving). These are applications of established methods.

## Technical evidence

| Showcase content | Repository evidence |
|---|---|
| Overview and timing illustration | [Local event handling](../src/main.tsx#L85) and [conversion](../../src/api/capture.py#L5). Diagram intervals are deliberately synthetic and labelled. No keyboard listener. |
| Pipeline and dimensions | [Encoder](../../src/models/encoder.py#L17), [shared branches](../../src/models/encoder.py#L48), [loss](../../src/models/loss.py#L22), [normalisation](../../src/data/normalization.py#L38), [enrolment and verification](../../src/inference/service.py#L64). Recounted 43,968 parameters in the loaded 1.0.0 bundle. |
| Pairing and training | [Pair generation](../../src/data/pair_generation.py#L163), [training loop](../../src/training/train.py#L24), [methodology](../../README.md#datasets-and-training) and the local v1 study guide, sections 6–10. Historical notebook continuation is separate from the local training CLI. |
| Experimental chart | [Original Aalto](../../README.md#1-aalto-single-session-benchmark), [CMU](../../README.md#2-cmu-cross-session-benchmark), [matched Aalto](../../README.md#3-aalto-paired-probe-confirmation) and [typing effort](../../README.md#one-probe-versus-two). Only v1 seed 123 is shown. Every displayed FAR, FRR and protocol cutoff is checked against the corresponding README row. |
| Serving and timing | [Bundle validation](../../src/inference/bundle.py#L55), [D1 verification and measurements](../../src/public_api/README.md#verification-record) and [benchmark](../../scripts/benchmark_stateless.py#L44). The chart uses D1 medians for 19 and 70 events. D0 was a separate pre-adapter measurement and is not mixed into HTTP results. |
| Limitations | [Research limitations](../../README.md#experimental-limitations) and [failure analysis](../../FAILURE_CASES.md). Results are offline. Browser performance, hardware changes and spoof resistance remain unresolved. |

The chart compares measured operating points with labelled scales. No ROC or distribution was reconstructed from summary points. No image exports from the research workspace enter the site. Standard benchmark rows are separated from paired confirmation, which uses distinct calibrated policies. The 109 fewer genuine rejections are 579 minus 470 on 1,000 matched cases. The 9.61 seconds are additional active typing time, not browser completion time.

Dataset credits appear on-page for Dhakal, Feit, Kristensson and Oulasvirta (CHI 2018) and Killourhy and Maxion (DSN 2009). The sticky navigation uses fragment anchors. Four citation and dataset links plus the LinkedIn and GitHub profiles open only on user navigation. A project repository link remains excluded. No filesystem paths or private source links are embedded there.

## Recording review

The approved input is `media/cadence-demo.mp4`, H.264, 1440 × 1020, 78.625 seconds. It depicts the actual local application with synthetic Chrome input and an isolated database. The site distinguishes recording deletion from profile deletion. The accessible text walkthrough remains if video loading fails.

Before any replacement or public publication, verify the following.

1. Use a disposable browser and database with the pinned bundle. Hide account details, personal paths, credentials, notifications and developer tools. Use only synthetic data.
2. Show the optional recording consent, five enrolment samples, successful reference creation and recording switching off.
3. Show both modes, the real outcomes and their calibrated cutoffs. Check the recorded decisions against the service. Avoid any claim about volunteer or live accuracy.
4. Show deletion of the session’s optional recording and check that the profile remains. Do not imply that recording deletion removes enrolment.
5. Review the entire captioned clip, timing, metadata and absence of private content. Check playback and media failure on phone and desktop. Obtain approval of the exact digest and update the walkthrough if the clip changes.

## Verification and deployment limits

Chrome 153 checked 1710 × 985, 1440 × 950, 1280 × 720, 821 × 850, 768 × 1024, 390 × 844 and 320 × 720 viewports, with no research or inference backend needed. The browser harness checked eight sections, sticky header and anchor offsets, profile link destinations, keyboard focus and activation, expandable details, both timing illustrations, all three protocol views, both benchmark sizes, no form controls, click-to-load playback, restricted notice and missing-media fallback. Normal runs produced no console warnings or errors. The deliberate missing-video test separately forced a network failure. Layout checks found no horizontal overflow or clipped tested controls. Computed HTML text/background colour checks passed 4.5:1 on the exercised screens. Screenshots were reviewed separately. These are Chrome viewport checks, not physical-device, assistive-technology or all-browser certification.

The only observed fetches were same-origin GET requests for /, /site.css, /site.js, /mark.svg and, after playback was requested, /cadence-demo.mp4. No query data, account flow, biometric capture, external traffic, API calls, cookies, local/session storage, IndexedDB or Cache Storage entries were observed. Normal browser HTTP caching of public assets is distinct from biometric storage.

Local regression runs passed 72 backend tests including all nine D1 tests, nine React tests, the original Vite production build and the separate showcase build. The benchmark verifier matched all 16 README rows. The paired comparison verifier checked decision changes and sample durations. The existing local workflow was not redesigned. No live public verification test was performed.

**Practical licensing assessment.** The original Aalto archive readme permits attributed non-commercial research or project use. CMU encourages research and extension, although a separate licence was not verified. No separate approval requirement was identified for these original aggregate charts or synthetic recording. This assessment is neither formal legal clearance nor explicit dataset-owner authorisation for publication. It does not cover model distribution or live inference.

**Hosted checks.** All five public files matched the approved hashes. Pages applied the sixth file, `_headers`, as response rules. Playback and replay worked. [Pages returns full responses for range requests](https://developers.cloudflare.com/pages/configuration/serving-pages/), so seeking restarted playback in Chromium. Seeking worked in the tested macOS WebKit environment.

**Policy limits.** The applicability of free-tier video delivery terms to the embedded recording remains unresolved. Public enrolment and remote inference remain deferred pending clarification of dataset and model usage rights and hosting-provider policies for biometric processing.

| Acceptance area | Status |
|---|---|
| Independent static build, responsive navigation and restricted Try | PASS |
| Synthetic visualisation, measured research views and CPU benchmarks | PASS |
| Local clip playback, correct deletion wording and failure fallback | PASS |
| Six-file inventory, isolation and network checks | PASS |
| Local frontend/backend regressions and D1 tests | PASS |
| Hosted integrity and security headers | PASS |
| Video seeking | Browser-dependent limitation |
| Remote biometric processing | Disabled |
