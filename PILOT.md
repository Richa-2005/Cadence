# Cadence browser pilot

**Status — collection workflow tested with synthetic events only.** This is
a proposed feasibility study for 3–5 adult volunteers. No human results are
reported. Use one device and keyboard per person across visits. The question
is whether returning typists can complete two probes against their saved
reference. This pilot measures genuine attempts only. It cannot estimate
false accepts, fit a cutoff or establish authentication accuracy.

## Before inviting anyone

1. Complete [setup and model installation](README.md#first-time-setup), then
   run `npm run build --prefix frontend`. Use a trusted local device with
   restricted storage outside shared or synced folders. Keep the server on
   loopback. Do not collect data on a publicly accessible instance.
2. Give each person a random unused code from `p01` to `p99`. Use a
   dedicated, persistent browser profile for each person, separate from the
   normal demo. Never put a real name, password, email or contact list in
   Cadence. Hand the volunteer their code so they can withdraw.
3. Set a deletion date before collecting anything. The proposed limit is
   14 days from enrollment, including exports, copies and notes. The
   operator must perform deletion. The app does not enforce that deadline.
4. Explain the following in plain language at both visits. Allow questions.
   Proceed only if the person freely agrees. Record the code, visit,
   agreement and deletion deadline in a private study log. Do not record
   identifiers or refusal reasons.

> We are testing whether a typing rhythm can be compared across visits.
> Participation is optional. You can decline, pause or stop without penalty.
> The app saves a local profile containing the study phrase, an alias,
> a mathematical representation of your typing and a timing preview.
> With your permission, it also saves key timing sequences, visit codes,
> timestamps and a reference identifier. These are sensitive biometric
> data. The operator will use them locally for this pilot and report only
> aggregate counts. The demo makes mistakes and controls no account access.
> You can ask the operator to erase your data using your code before
> aggregation. We will remove individual records by the agreed date.

Do not use normal enrollment as a substitute for consent. Turning off
volunteer recording still permits ordinary profile storage. If the person
declines, do not start enrollment.

## Visit 1 · create the reference

Run from the repository root, substituting the assigned code in every command.

```sh
venv/bin/python -m scripts.pilot serve p01
```

Open [the pilot](http://127.0.0.1:8010/) in the assigned browser profile.
The launcher stores this person's database in
`artifacts/pilot/p01/pilot.sqlite3`. Stop the server with Ctrl+C before
switching people. Use a new code if a previous study has already used one.

1. Select **Enrol** and **New profile**. Enter `p01` as the profile label.
   Keep the default phrase **the rhythm is yours** for all participants.
2. Expand **Volunteer recording**. Have the volunteer check the consent
   box themselves. Enter `p01` as the typist and `visit1` as the visit.
   Check the recording indicator before typing.
3. Type the phrase naturally five times using a physical keyboard. Save
   each attempt and select **Create my reference** on the fifth. Confirm
   that five samples were saved and recording switched off.
4. Close the page, stop the server and check collection locally.

```sh
venv/bin/python -m scripts.pilot check p01
```

Expect one enrollment and zero eligible pairs. Keep the browser profile
and cookie intact. The browser cookie controls access for 30 days. Visit
codes describe separate collection occasions within that same ownership
session. Neither the cookie nor a changed code proves a separate visit.

## Visit 2 · verify after 24 hours

Schedule the return 24–72 hours later, before the deletion date. Restart
the same command, browser profile and URL. Reconfirm consent. If the
reference is unavailable, log an incomplete visit. Do not overwrite it or
silently enroll a new reference.

1. Select **Verify**, the assigned profile and **Two attempts · combined
   result**. Check that recording starts off.
2. Opt in again, enter the same typist code and use `visit2`. Save the
   first attempt and submit the second. Count one decision, including a
   rejection. Do not retry just to get acceptance.
3. Target three paired decisions per person. Opt in again for each pair.
   Keep `visit2` unchanged. Record completion time, interrupted captures,
   retries, keyboard changes and outcomes privately. Stop if requested.
4. Stop the server and repeat the check command. Expect one enrollment
   and three eligible pairs for a complete participant. Use actual counts
   for partial visits. No file download is necessary.

### Timing and retry log

For each planned pair, start a timer at the first key press. Note the
elapsed time when the first attempt is saved and stop when the combined
decision appears. Include pauses and capture retries in elapsed time.
Count a retry when the typist restarts an incomplete or invalid capture.
Record the stage (first or second), interruptions and abandoned pairs
separately. A required second probe or a completed rejection is not a
retry. Report completion counts and median added time from first save to
result for completed pairs, alongside the number of abandoned pairs.
This measures the extra stage within a paired workflow. A separate
one-attempt timing experiment would be needed to compare end-to-end
latencies directly.

| Private log field | What to record |
| --- | --- |
| Trial | Assigned code, visit code, pair number |
| Elapsed seconds | First save, final result or abandonment |
| Retry counts | First capture, second capture |
| Outcome | Accepted, rejected or abandoned |
| Exceptions | Interruption or device change, without personal details |

### Eligibility checks

The [checker](scripts/pilot.py) reads the assigned database in read-only
mode. It checks code and reference consistency, sample shape, masks and
timing validity. It counts single probes and same-visit pairs separately.
A changed visit code with less than 24 hours elapsed is counted under
`under_24h`. A later visit code with at least 24 hours elapsed qualifies
under `eligible_pairs`. Confirm the visit in the private log as well.
The checker does not infer consent from a timestamp. Exclude mismatched,
withdrawn or unconfirmed visits and report exceptions. Do not use the
general research replay tool's different-code filter alone for this pilot.

## Withdrawal, retention and reporting

Stop collection immediately on withdrawal. **Delete volunteer recordings**
only clears the current cookie owner's research samples. It retains the
profile. For full removal, stop the pilot server, verify the assigned code,
remove that participant's entire pilot directory including SQLite sidecars,
clear the dedicated browser profile and remove any downloaded JSON, derived
files, backups and individual notes. Confirm removal before recording only
an aggregate withdrawal count. Do this for everyone by the agreed deadline.
Do not remove the demo database or another participant's directory.

Report participant counts, never individual aliases or timings. Keep
synthetic tests out of the study. If no one returns, report that fact and
leave cross-visit error rates unestimated.

| Aggregate to report | Collection status |
| --- | --- |
| Consented / enrolled / returned / withdrew | Pending |
| Eligible two-probe decisions / genuine rejections | Pending |
| Single probes / same visit / under 24 hours / other exclusions | Pending |
| Interrupted attempts, retries and time to complete | Pending |
| Device changes, missed visits and deviations | Pending |
| Individual data removal confirmed | Pending |

## Rehearsal without volunteers

After building, run `venv/bin/python -m scripts.browser_check` with Chrome
installed. It uses a disposable directory, synthetic keyboard events and a
restored browser context. It checks consent reset, opt-out, sample linkage,
download, isolation and deletion. The simulated return happens within
minutes and must yield **zero** eligible next-day pairs.

## Optional keyboard check

Ask separately before this extra task. Keep the primary visit unchanged.
Afterward, if the volunteer agrees, use the same reference, browser,
computer and phrase for one paired decision on the original keyboard
and one on a second physical keyboard. Alternate which keyboard goes
first across volunteers. Keep volunteer recording off for these extra
attempts. With permission, log only the two decisions and interruptions
under the assigned code. Do not save hardware identifiers. Apply the
same withdrawal and deletion deadline. Count switches in both directions
separately from primary outcomes and report missing pairs. A small pilot
cannot establish general hardware compatibility.
