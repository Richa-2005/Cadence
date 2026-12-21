# When Cadence rejects a typing sample

The strongest warning sign in the original data was inconsistent enrollment.
The least consistent quarter of users had 78.4% genuine rejections compared
with 27.6% in the most consistent quarter. This is an exploratory association,
so the demo still accepts five valid samples without screening for consistency.

## Observed differences

These are the same 1,000 Aalto users and first probes as the
[paired confirmation](README.md#3-aalto-paired-probe-confirmation), v1 seed 123.
Each user contributes one genuine decision. The first three rows group users
by their probe’s median time between presses relative to the median of their
five enrollment medians. The next four regroup the same users by the mean
distance of their five enrollment embeddings from the normalized reference.
Q1 has the smallest spread. Text, length and typing conditions can vary.

| Group | Users | Genuine rejections | FRR |
| --- | ---: | ---: | ---: |
| Shorter than 80% | 32 | 23 | 71.9% |
| 80% to 120% | 883 | 488 | 55.3% |
| Longer than 120% | 85 | 68 | 80.0% |
| Spread Q1 | 250 | 69 | 27.6% |
| Spread Q2 | 250 | 139 | 55.6% |
| Spread Q3 | 250 | 175 | 70.0% |
| Spread Q4 | 250 | 196 | 78.4% |

## Controlled timing changes

Each row starts from the unchanged trials. We expected a constant clock
offset to cancel out and changes in relative timing to affect distances.
The frozen cutoffs are 0.210194 for one probe and 0.254892 for two, rounded
here. Each row has 1,000 genuine and 999,000 impostor decisions. New and
reversed rejections are genuine decisions compared with the unchanged
baseline for that mode. False accepts count incorrect identity matches.

| Change | Probes | Genuine rejections | New | Reversed | False accepts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 1 | 579 | 0 | 0 | 9,987 |
| 20% shorter intervals | 1 | 985 | 410 | 4 | 9,433 |
| 20% longer intervals | 1 | 981 | 407 | 5 | 9,611 |
| 500 ms pause halfway | 1 | 583 | 32 | 28 | 9,965 |
| One slower enrolment | 1 | 637 | 106 | 48 | 9,854 |
| Two slower enrolments | 1 | 770 | 255 | 64 | 9,915 |
| All events 20 ms later | 1 | 579 | 0 | 0 | 9,987 |
| Releases only 20 ms later | 1 | 958 | 395 | 16 | 8,869 |
| Round timestamps to 8 ms | 1 | 576 | 8 | 11 | 10,019 |
| Original pair | 2 | 470 | 0 | 0 | 9,568 |
| Slower second probe | 2 | 893 | 436 | 13 | 2,038 |
| Pause in second probe | 2 | 485 | 27 | 12 | 9,483 |

- Speed tests multiply all relative press and release times by 0.8 or 1.2,
  including holds. A uniform change is more extreme than natural variation.
  The slower enrollment rows stretch the first one or two of five samples.
- The pause shifts the second half of the events together. The small net
  increase of four single-probe rejections hides 32 new and 28 reversed ones.
- For pairs only the second probe changes. Stretching it raised rejections
  from 470 to 893. Averaging helps on the original cohort but can penalize
  a good first sample when the second differs sharply.
- The clock offset preserved every genuine decision. Delaying only releases
  increased holds and shortened release-to-next-press gaps. Rounding events
  to an 8 ms grid changed 19 genuine outcomes. These are simulated timing
  effects, not measured properties of any keyboard.

## Keyboard changes

Aalto reports one keyboard category per person. The table counts genuine
rejections on unmodified samples. The smaller categories are pooled.

| Reported keyboard | Users | One probe | Two probes |
| --- | ---: | ---: | ---: |
| laptop | 547 | 338 | 262 |
| full | 433 | 233 | 200 |
| other | 20 | 8 | 8 |

Different people contributed to each group. These counts cannot establish
what happens when one person switches devices. The [optional pilot check](PILOT.md#optional-keyboard-check)
addresses that question separately.

## Capture errors versus decisions

| Scenario | Expected behavior | Verified outcome |
| --- | --- | --- |
| Focus lost with a key down | Discard incomplete timing | Chrome cleared the field and requested a retry |
| Wrong phrase | Block submission | Chrome showed an error. No profile or recording was created |
| Wrong text, missing key or release before press sent to API | Reject invalid input before scoring | HTTP 422 without an acceptance field |
| Synthetic 120 ms press spacing and 60 ms holds repeated at verification | Match the identical reference | HTTP 200, accepted |
| Triple both intervals on a valid probe | Score the changed rhythm | HTTP 200, rejected alone and when averaged with the unchanged probe |

Retry invalid captures from the beginning. Keep scored rejections in
evaluation counts. A rejected probe does not prove the typist was an impostor.

## Reproduce

Run `venv/bin/python -m scripts.failure_cases` with the [private evaluation
inputs](README.md#evidence-and-replay), installed serving bundle and
`data/raw/aalto/Keystrokes.zip`. The script checks 7,000 original embeddings
within absolute tolerance 0.00001, replays the baseline counts, and checks
all 1,000 slowed single-probe decisions through the serving code. It uses
up to 70 events per sample. No test results were used to retune cutoffs.
Run [the API tests](tests/test_failure_cases.py) and the
[Chrome rehearsal](PILOT.md#rehearsal-without-volunteers) for capture checks.
