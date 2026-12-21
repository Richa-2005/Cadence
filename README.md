# Cadence v1.0 · Keystroke verification

**[Explore the live showcase](https://cadence-ml.pages.dev/)** · [Watch the recorded workflow](https://cadence-ml.pages.dev/#demo) · [Evaluation](#evaluated-v1-results) · [Run locally](#run-locally)

Cadence tests whether a new typing sample matches **one claimed identity**. A Siamese CNN–LSTM learns a distance between keystroke rhythms. A new typist can enrol with five samples without retraining the network.

**Is a second sample worth the effort?** On a matched offline test with 1,000 Aalto typists, the two-probe policy rejected **109 fewer genuine attempts**. The second sample added a median **9.61 seconds** of typing. Even then, almost half of genuine attempts failed.

| Local serving model · v1 seed 123 | False rejection rate | False acceptance rate | Balanced accuracy |
| --- | ---: | ---: | ---: |
| One probe | 57.90% | 0.9997% | 70.55% |
| Two probes | 47.00% | 0.9578% | 76.02% |

Both policies targeted 1% false acceptance on calibration data. The [matched test](#3-aalto-paired-probe-confirmation) compares the entire policy change, including the cutoff. Browser accuracy remains unknown.

The public site is static. Its [79-second recording](media/cadence-demo.mp4) shows the actual local application using synthetic inputs. The trained model is private. **Do not use Cadence to grant account access.**

## Architecture

Two people can type the same words with different holds, pauses and overlaps. Cadence uses those intervals to compare a probe (a fresh sample) with a saved reference. Keeping the reference separate from the model lets the same encoder serve new users.

[![Local verification from browser timing events through the encoder to a decision, with a separate enrolment path.](figures/architecture.svg)](figures/architecture.svg)

The [React and TypeScript client](frontend/src/main.tsx) captures press and release times in milliseconds. [FastAPI](src/api/app.py) checks the session and phrase. The encoder sees timing features only.

## Model and decision policy

[![Siamese training with a shared CNN–LSTM and two unit embeddings compared by contrastive loss.](figures/model-architecture.svg)](figures/model-architecture.svg)

The [PyTorch encoder](src/models/encoder.py) has **43,968 trainable parameters**. Two width-three convolutions expand the channels from 3 to 32 to 64. After each convolution the encoder applies ReLU, dropout during training and a mask so padded activations cannot enter the next layer. A packed LSTM skips padding. A linear projection maps its final 64-dimensional hidden state to a 64-dimensional vector, then L2 normalisation gives it unit length.

The [inference service](src/inference/service.py) keeps the weights fixed.

1. **Enrol.** Encode five samples, average their vectors and L2-normalise the mean to get a reference.
2. **Compare.** Compute the Euclidean distance from each probe to that reference. With two probes, average the two distances.
3. **Decide.** Accept scores at or below the cutoff for the probe count. A smaller distance indicates a closer match. It is not a probability.

[Bundle 1.0.0](src/inference/bundle.py) pairs the mixed Aalto/CMU v1 encoder (seed 123, epoch 35) with its normaliser, feature configuration and calibrated policies. Startup verifies the pinned manifest and file hashes and runs a CPU inference check. The [paired Aalto cutoffs](#3-aalto-paired-probe-confirmation) are **0.210194** for one probe and **0.254892** for two, rounded here.

## Datasets and training

| Dataset | Task | How the split controls leakage |
| --- | --- | --- |
| [Aalto](src/data/parse_aalto.py) | Sentence typing in a single session | Training, validation and test sets contain different typists. |
| [CMU](src/data/parse_cmu.py) | Repeated fixed password across sessions | Ten development users supply training and calibration in separate sessions. The 41 test users appear in neither. |

**Preprocessing.** [Browser capture](src/api/capture.py) orders completed keys by press time and converts intervals to seconds. Each row contains hold time (release minus press), up–down time (press minus previous release) and down–down time (press minus previous press). Overlap gives a negative up–down interval. Both transitions start at zero.

The input holds up to 70 events with a padding mask. [Validity checks](src/data/validity.py) reject non-finite observations, negative holds and negative intervals between successive presses. The [shared normaliser](src/data/normalization.py) applies a signed logarithm and per-channel standardisation fitted on Aalto training data. Padding and missing first transitions stay zero. CMU and browser inputs reuse the same fit.

**Pair generation.** [Split by subject](src/data/splits.py) before [sampling pairs](src/data/pair_generation.py) within each dataset and partition. Genuine pairs draw distinct samples from one person. Impostor pairs draw from two different people. Cross-session sampling can require two sessions for a genuine pair.

**Learning a distance.** Both branches share all weights. For Euclidean distance `d`, [contrastive loss](src/models/loss.py) contributes `d²` for a genuine pair and `max(0, margin − d)²` for an impostor pair. The [training loop](src/training/train.py) averages across the batch and updates the shared encoder. Its Aalto path rejects overlapping training and validation identities and keeps validation pairs fixed. The margin controls learning. Calibration separately determines which scores to accept.

## Evaluated v1 results

**FAR** is the fraction of impostor decisions accepted. **FRR** is the fraction of genuine decisions rejected. Lowering the cutoff makes acceptance harder for both groups. Each experiment selects cutoffs on development data, freezes them and measures both rates on held-out users.

**Equal error rate (EER)** summarises the point where FAR and FRR are closest as the cutoff varies. The historical tables give the mean of the two rates at that point on the pooled test scores, independently of the frozen operating points. It repeats across targets for a given model. All displayed cutoffs are rounded.

<details>
<summary>Historical benchmarks · How do stricter cutoffs transfer to unseen typists?</summary>

### 1. Aalto single-session benchmark

The original Aalto split contained 130,243 training, 16,280 validation and
16,281 test users. Validation supplied the cutoffs. Of the unseen test users,
16,279 had enough valid samples and two were excluded. Selection seed 42
reserved five samples per user. Each remaining probe was scored against
its owner and one randomly chosen wrong identity. That yielded **162,667
genuine and 162,667 impostor decisions** per model in one collection session.

| Model seed | Test EER | Dev FAR target | Cutoff | Test FAR | Test FRR |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 123 | 8.25% | 1.0% | 0.209250 | 0.9873% | 58.20% |
| 123 | 8.25% | 0.1% | 0.096147 | 0.1076% | 91.40% |
| 124 | 8.33% | 1.0% | 0.203007 | 0.9971% | 60.00% |
| 124 | 8.33% | 0.1% | 0.091395 | 0.0959% | 92.01% |

The stricter 0.1% target pushed genuine rejection above 91% for both seeds.
These single-session results cannot establish cross-day stability.

[![Original Aalto operating points and interval masses for both v1 seeds.](figures/aalto-original.png)](figures/aalto-original.png)

Only sparse threshold summaries survive for this experiment. The plot shows measured points and interval masses. A full ROC curve cannot be recovered from them.

### 2. CMU cross-session benchmark

The ten development users contributed training sessions 1–6. Calibration
used their reserved sessions 7 and 8. The test split contained **41 different
users** typing the same fixed password. For each user, selection seed 42
chose five session-7 samples. All 50 session-8 probes were scored against
the owner and all 40 other references, giving **2,050 genuine and 82,000
impostor decisions** per model.

| Model seed | Test EER | Dev FAR target | Cutoff | Test FAR | Test FRR |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 123 | 18.45% | 1.0% | 0.344227 | 6.1232% | 44.05% |
| 123 | 18.45% | 0.1% | 0.204624 | 1.4049% | 74.20% |
| 124 | 18.54% | 1.0% | 0.313596 | 4.8305% | 49.17% |
| 124 | 18.54% | 0.1% | 0.199069 | 1.2366% | 73.95% |

At the 1% development target, unseen-user FAR reached 4.83–6.12%. The
change in users, session structure and impostor sampling limits direct
comparison with Aalto. The demo uses Aalto cutoffs throughout.

[![CMU cross-session ROC curves, error trade-offs and score distributions for both v1 seeds.](figures/cmu.png)](figures/cmu.png)

Both historical tables use the mixed v1 checkpoints. The CMU password task, session gap and exhaustive impostor comparisons differ from Aalto. These differences prevent a direct ranking by EER.

</details>

### 3. Aalto paired-probe confirmation

**This is the protocol used to calibrate the local application.** It holds identities and the first probe fixed across modes.
The original trial manifest (seed 42) supplied 1,000 calibration users from
validation. The confirmation manifest (seed 46) selected 1,000 users from
the original Aalto test partition, disjoint from earlier comparison cohorts.
That partition had already been inspected in aggregate for v1.

Each user supplied five reference samples and five separate probe candidates.
One designated probe was compared with its owner and all 999 other references.
Two-probe scoring averages its distance and the distance of the next distinct
probe from the same typist, wrapping to the first slot when needed. Both modes
therefore have **1,000 genuine and 999,000 impostor decisions** per model.
Each model and mode uses its own cutoff targeting 1% calibration FAR.

| Model | Seed | Probes | Cutoff | False accepts | False rejects | Test FAR | Test FRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 | 123 | 1 | 0.210194 | 9,987 | 579 | 0.9997% | 57.90% |
| v1 | 123 | 2 | 0.254892 | 9,568 | 470 | 0.9578% | 47.00% |
| v1 | 124 | 1 | 0.205671 | 9,693 | 588 | 0.9703% | 58.80% |
| v1 | 124 | 2 | 0.250888 | 9,296 | 484 | 0.9305% | 48.40% |
| v2 | 42 | 1 | 0.209293 | 9,823 | 579 | 0.9833% | 57.90% |
| v2 | 42 | 2 | 0.254879 | 9,700 | 453 | 0.9710% | 45.30% |
| v2 | 43 | 1 | 0.208991 | 10,140 | 580 | 1.0150% | 58.00% |
| v2 | 43 | 2 | 0.254763 | 9,922 | 471 | 0.9932% | 47.10% |

Only **v1 seed 123** supplies the demo decisions. Its one-probe cutoff
differs from the original Aalto benchmark because the calibration users
and trial rules differ. The two-probe workflow reduced FRR by **10.9
percentage points** for that seed at the cost of a second typing attempt.
The v2 rows are Aalto-only research models trained with hard negatives.
They use different training histories, so this comparison cannot isolate
the effect of hard-negative sampling.

The paired reports average per-user EER with only one genuine decision
per user. That statistic is too coarse to compare with the pooled EER above.
The impostor comparisons reuse identities and probes. A million comparisons
do not provide a million independent observations.

[![Aalto v1 seed 123. One probe and the mean of two distances, with ROC curves, FAR and FRR, score distributions and operating points.](figures/paired-v1-123.png)](figures/paired-v1-123.png)

The curves show how errors change across possible cutoffs. The table above reports the decisions at the preselected cutoffs. Nearby test points in the figure illustrate sensitivity only.

### One probe versus two

Of 1,000 genuine decisions, **174 changed from rejected to accepted** and **65 changed in the opposite direction**. Another 405 were rejected both times. The net improvement of 109 combines a second sample, distance averaging and recalibration.

The second sample took a median 9.61 seconds. Aalto probes can contain different text. These timings exclude prompts, retries and the gap between samples, so they cannot predict completion time for the browser’s repeated phrase.

<details>
<summary>Decision changes, class imbalance and typing time across checkpoints</summary>

The table uses the [paired confirmation trials](#3-aalto-paired-probe-confirmation)
and the exact cutoffs behind the FAR and FRR results above. **Balanced
accuracy** gives equal weight to genuine acceptance and impostor rejection:
`1 − (FAR + FRR) / 2`. Raw accuracy weights every decision equally. With
999 impostor comparisons per genuine decision, rejecting every attempt
would give 99.9% raw accuracy and 50% balanced accuracy.

| Model | Seed | Balanced, 1 | Balanced, 2 | Raw, 1 | Raw, 2 | Rejected → accepted | Accepted → rejected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 | 123 | 70.55% | 76.02% | 98.9434% | 98.9962% | 174 | 65 |
| v1 | 124 | 70.11% | 75.33% | 98.9719% | 99.0220% | 174 | 70 |
| v2 | 42 | 70.56% | 76.86% | 98.9598% | 98.9847% | 186 | 60 |
| v2 | 43 | 70.49% | 75.95% | 98.9280% | 98.9607% | 175 | 66 |

The last two columns count genuine decisions only. Balanced accuracy rose
for all four checkpoints. Each row uses the same people, so the four rows
do not represent four independent populations.

**Typing effort.** The second sample added a median 9.61 seconds of active
typing in this dataset. Each duration runs from the first key press to
the last release, including pauses within the sample. Both-probe totals
sum the two durations per person before taking percentiles.

| Aalto sample | Median duration | Middle 50% |
| --- | ---: | ---: |
| First probe | 9.71 s | 6.27–14.89 s |
| Second probe | 9.61 s | 6.31–14.30 s |
| Both probes | 19.57 s | 13.97–29.01 s |

</details>

### Evidence and replay

<details>
<summary>Which results can be reconstructed from the private exports?</summary>

Run `venv/bin/python -m scripts.verify_results` from the repository root
after [Python setup](#first-time-setup), with the installed bundle and the original private evaluation exports.
The [verification script](scripts/verify_results.py) checks the file hashes
and compares the three tables with the following evidence.

| Protocol | Evidence and verification depth |
| --- | --- |
| Original Aalto | Checked `artifacts/v1/aalto_final_test_v1.json` against `enrolment_calibration_v1.json` and the frozen manifest. The original per-probe assignments are unavailable for independent replay. |
| CMU | Recomputed EER, FAR and FRR from `data/processed/cmu_heldout_test_v1/` with both v1 encoders. The seed-42 sampler visits sorted subjects and preserves stored row order within each subject. |
| Paired Aalto | Replayed [scoring](src/training/aalto_v2_evaluate.py) using the original calibration embeddings and confirmation test embeddings under `artifacts/v2/evidence/`. Checked the eight reports in `aalto_v2_paired_confirmation/` and both serving cutoffs. |

The paired trial manifest inherits a 50-event metadata field. The
[exporter](src/training/aalto_v2_export.py) uses 70 events for v1 and the
checkpoint configuration for these 70-event v2 models. Replay starts
from the saved embeddings. It does not retrain models or regenerate them
from raw keystrokes.

Run `venv/bin/python -m scripts.compare_probes` for the [matched comparison](scripts/compare_probes.py). This additionally needs the original Aalto archive at `data/raw/aalto/Keystrokes.zip`. It checks both modes and re-encodes the 2,000 timed probes for comparison with saved embeddings. The [figure generator](scripts/plot_results.py) keeps the separate single-probe comparison cohort out of the paired results.

</details>

## Local inference and performance

| Component | Where the reference lives | What the user receives |
| --- | --- | --- |
| [Local application](src/api/app.py) | SQLite, scoped to the browser session | A decision, distance and cutoff for the saved profile |
| [Stateless adapter](src/public_api/app.py) | Rebuilt from five samples in memory on each request | Bundle version, probe count and decision only |
| [Public showcase](frontend/showcase/README.md) | No enrolment or reference | Static diagrams, aggregate results and a recorded walkthrough |

The stateless path trades repeated computation and transfer of sensitive inputs for avoiding persistent server-side profiles. [Parity tests](tests/test_public_api.py) compare intermediate values against direct inference and require identical decisions near the cutoffs.

**Local CPU latency in milliseconds, median / p95.** The [benchmark](scripts/benchmark_stateless.py) used synthetic inputs on macOS ARM64 with four PyTorch threads, five warmups and 60 sequential trials per operation.

| Events per sample | Probes | Rebuild reference and compare | Loopback HTTP including comparison |
| ---: | ---: | ---: | ---: |
| 19 | 1 | 0.718 / 0.762 | 1.382 / 1.512 |
| 19 | 2 | 0.809 / 0.849 | 1.407 / 1.526 |
| 70 | 1 | 1.480 / 1.545 | 2.329 / 2.394 |
| 70 | 2 | 1.785 / 1.882 | 2.682 / 2.958 |

HTTP includes validation, transport and response decoding over a persistent local connection. Browser capture, TLS and internet latency are excluded. See the [measurement record](src/public_api/README.md#local-benchmark) for scope and methodology.

## Repository map

| Path | Responsibility |
| --- | --- |
| [src/data](src/data) | Dataset parsers, splits, validity rules, normalisation and pair sampling |
| [src/models](src/models) · [src/training](src/training) | Encoder, loss, training, mining, trial generation and evaluation |
| [src/inference](src/inference) | Bundle validation, enrolment and verification |
| [src/api](src/api) · [src/public_api](src/public_api) | Session-based application and local stateless adapter |
| [frontend/src](frontend/src) · [frontend/showcase](frontend/showcase) | Local React application and independent static site |
| [tests](tests) · [frontend/e2e](frontend/e2e) · [scripts](scripts) | Regression checks, browser workflows and evidence replay |

## Run locally

Run commands from the repository root. The examples use a macOS shell, Node.js 22.12+ with npm and CPython 3.13 for Python tasks.

### First-time setup

**Without weights or datasets**, build the static site using Node alone. Serve only the generated directory on loopback and open [the local showcase](http://127.0.0.1:4174/).

```sh
node frontend/showcase/build.mjs
node frontend/showcase/build.mjs --inspect
python3 -m http.server 4174 --bind 127.0.0.1 --directory frontend/dist-showcase
```

Stop the server with Ctrl+C. The separate React client can be tested with mocked API responses and built without inference assets.

```sh
npm ci --prefix frontend
npm test --prefix frontend
npm run build --prefix frontend
```

**For Python work**, install the pinned demo and test dependencies.

```sh
python3.13 -m venv venv
venv/bin/python -m pip install -r requirements-demo.txt
venv/bin/python -m pip check
```

You can exercise the encoder, normaliser and pair sampler with synthetic fixtures before obtaining any private artifacts.

```sh
venv/bin/python -m unittest tests.test_encoder tests.test_normalization tests.test_pair_pipeline
```

### Restore the inference assets

The trained encoder, fitted normaliser and serving archive are private. There is no public download. If you already have the trusted bundle, place it at `release/cadence-serving-1.0.0.zip` and run the installer before starting the API.

```sh
venv/bin/python -m scripts.serving_bundle install
venv/bin/python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

In a second terminal, start the client with `npm run dev --prefix frontend -- --port 5173 --strictPort`. Open [the local application](http://127.0.0.1:5173/). Vite proxies API requests to port 8000. Use a dedicated browser profile, enrol with five samples and try both modes. Keep both services on loopback.

To run the [stateless adapter](src/public_api/README.md) independently, start it with the same bundle.

```sh
venv/bin/python -B -m uvicorn src.public_api.app:app --host 127.0.0.1 --port 8011 --no-access-log
```

### Reproducing the methodology

Obtain the [original datasets](#datasets-and-acknowledgements) independently under their respective terms. Start with the [Aalto parser](src/data/parse_aalto.py) and [CMU parser](src/data/parse_cmu.py). Create subject splits, fit a new training-only normaliser and generate fixed validation pairs before training. Inspect the command interfaces without processing data.

```sh
venv/bin/python -m src.data.parse_aalto --help
venv/bin/python -m src.data.splits --help
venv/bin/python -m src.data.normalization --help
venv/bin/python -m src.data.pair_generation --help
venv/bin/python -m src.training.train --help
```

The training CLI supports an Aalto-only run, checkpoint resume and optional hard-negative mining. Use `--device cpu` on machines without CUDA. The historical mixed run used additional notebook steps outside this repository. A newly trained model needs its own calibration, evaluation and versioned bundle. The current loader pins the original manifest. A public checkout alone cannot recreate the exact v1 weights or independently replay every published result.

## Tests and frontend build

The [frontend checks](#first-time-setup) cover the React workflow. With the original ZIP and installed bundle, run the Python suite. The Chrome workflow also requires the React build, npm dependencies and installed Google Chrome.

```sh
venv/bin/python -m unittest discover -s tests
venv/bin/python -m scripts.browser_check
```

The v1 review ran **72 Python tests and 9 React tests**. Coverage includes [training–serving preprocessing parity](tests/test_preprocessing_parity.py), [incompatible bundles](tests/test_serving_bundle.py), [session isolation](tests/test_access_control.py) and [stateless inference](tests/test_public_api.py). The browser check uses synthetic events and a disposable database. Software checks cannot establish biometric accuracy.

## Storage and privacy

The [public site](https://cadence-ml.pages.dev/) collects no typing samples and runs no inference. The recorded demo shows optional recording deletion with the enrolled profile retained. Some browsers restart the video when seeking because [Cloudflare Pages returns full responses to range requests](https://developers.cloudflare.com/pages/configuration/serving-pages/).

The local application stores phrases, reference embeddings, timing previews and optional recordings in SQLite. A browser session cookie controls access. Clearing it loses access without removing the stored data. Protect local databases and exports as biometric data. The local React client also requests Google Fonts.

Public interactive verification remains deferred pending clarification of dataset use and hosting-provider biometric processing policies. The stateless adapter is implemented locally and has no public endpoint.

## Experimental limitations

- **Transfer to browsers.** Aalto sentence pairs can differ in text. CMU uses a fixed password. Neither establishes accuracy across everyday devices, sessions or keyboard changes.
- **Rejections and replay.** The [failure analysis](FAILURE_CASES.md) examines typing speed and reference consistency. Genuine rejections remain frequent and false accepts still occur. Client timings can be replayed. Offline impostor comparisons do not establish spoof resistance.
- **Next validation.** The [consented two-visit pilot](PILOT.md) is designed to measure genuine retries and effort. No volunteer outcomes are reported. Estimating browser FAR would require separate impostor trials. Further threshold tuning needs fresh participants and a separate held-out evaluation.

## Datasets and acknowledgements

Cadence is an independent, non-commercial project by [Richa Gupta](https://github.com/Richa-2005). The original datasets and trained artifacts are excluded from the repository.

- [Aalto 136M Keystrokes](https://userinterfaces.aalto.fi/136Mkeystrokes/) — Vivek Dhakal, Anna Maria Feit, Per Ola Kristensson and Antti Oulasvirta. [Observations on Typing from 136 Million Keystrokes](https://doi.org/10.1145/3173574.3174220). CHI ’18, ACM, 2018, pp. 1–12. The archive permits attributed non-commercial research and project use.
- [Carnegie Mellon Keystroke Dynamics Benchmark](https://www.cs.cmu.edu/~keystroke/) — Kevin S. Killourhy and Roy A. Maxion. [Comparing Anomaly-Detection Algorithms for Keystroke Dynamics](https://doi.org/10.1109/DSN.2009.5270346). DSN ’09, IEEE, 2009, pp. 125–134. The benchmark encourages research and extension. A separate formal dataset licence has not been verified.
