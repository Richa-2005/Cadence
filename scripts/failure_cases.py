"""Offline v1 sensitivity checks on fixed Aalto trials. Print aggregate counts only."""
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd

from scripts import verify_results as ev
from scripts.compare_probes import changes, probe_ids
from src.api.capture import timing_sample
from src.training.aalto_v2_evaluate import score_v2_cohort


def perturb(times, condition):
    """Change press/release pairs together unless testing a release-specific delay."""
    t = np.asarray(times, dtype=float).copy()
    t -= t[0, 0]
    if condition == 'faster':
        t *= .8
    elif condition == 'slower':
        t *= 1.2
    elif condition == 'pause':
        t[len(t)//2:] += 500
    elif condition == 'offset':
        t += 20
    elif condition == 'release':
        t[:, 1] += 20
    elif condition == 'quantize':
        t = np.rint(t / 8) * 8
    elif condition != 'original':
        raise ValueError('Unknown timing condition')
    return t


def inputs(traces, condition):
    batch = [timing_sample([SimpleNamespace(press=p, release=r) for p, r in perturb(t, condition)])
             for t in traces]
    features, masks = zip(*batch)
    return np.concatenate(features), np.concatenate(masks)


def embed(service, traces, condition):
    return service.embed(*inputs(traces, condition)).astype(np.float64)


def verify_slowdown(bundle, entries, traces, accepted):
    # Independent cross-check through the per-profile serving path.
    for row, decision in zip(entries, accepted, strict=True):
        enrol = [traces[s] for s in row['enrolment_sample_ids']]
        reference = bundle.service.enrol(*inputs(enrol, 'original'))
        x, mask = inputs([traces[probe_ids(row)[0]]], 'slower')
        result = bundle.service.verify(x, mask, reference, threshold=bundle.policies[1]['threshold'])
        ev.check(result['accepted'] == decision, 'service slowdown decision')


def natural_groups(entries, traces, lookup):
    ratios, spreads = [], []
    for row in entries:
        ids = row['enrolment_sample_ids']
        first = probe_ids(row)[0]
        gaps = [np.median(np.diff(traces[s][:, 0])) for s in ids + [first]]
        typical = np.median(gaps[:5])
        ev.check(typical > 0, 'positive median enrolment interval')
        ratios.append(gaps[-1] / typical)
        vectors = np.stack([lookup[s] for s in ids])
        center = vectors.mean(axis=0)
        center /= np.linalg.norm(center)
        spreads.append(np.linalg.norm(vectors - center, axis=1).mean())
    ratios = np.asarray(ratios)
    yield 'Shorter than 80%', ratios < .8
    yield '80% to 120%', (ratios >= .8) & (ratios <= 1.2)
    yield 'Longer than 120%', ratios > 1.2
    for i, indices in enumerate(np.array_split(np.argsort(spreads, kind='stable'), 4)):
        yield f'Spread Q{i+1}', indices


def load_events(entries):
    traces = {}
    with ZipFile(ev.ROOT / 'data/raw/aalto/Keystrokes.zip') as archive:
        with archive.open('Keystrokes/files/metadata_participants.txt') as source:
            metadata = pd.read_csv(source, sep='\t', usecols=['PARTICIPANT_ID', 'KEYBOARD_TYPE'],
                                   dtype=str).set_index('PARTICIPANT_ID')
        keyboards = []
        for row in entries:
            subject = row['subject_id'].removeprefix('aalto_')
            keyboards.append(metadata.at[subject, 'KEYBOARD_TYPE'])
            with archive.open(f'Keystrokes/files/{subject}_keystrokes.txt') as source:
                df = pd.read_csv(source, sep='\t', dtype={'TEST_SECTION_ID': str},
                                 usecols=['TEST_SECTION_ID', 'PRESS_TIME', 'RELEASE_TIME'],
                                 on_bad_lines='skip')
            sections = df.sort_values('PRESS_TIME', kind='stable').groupby('TEST_SECTION_ID')
            for sample in row['enrolment_sample_ids'] + list(probe_ids(row)):
                group = sections.get_group(sample.rsplit('_', 1)[1])
                traces[sample] = group[['PRESS_TIME', 'RELEASE_TIME']].to_numpy()[:70]
    return traces, np.array(keyboards)


def analyze():
    bundle = ev.load_bundle(ev.ROOT / ev.BUNDLE_PATH)
    entries = ev.read(ev.PAIRED / 'trials.json')['cohorts']['test']
    with np.load(ev.PAIRED / 'v1_seed123_test_only_embeddings.npz') as data:
        lookup = dict(zip(data['sample_id'].astype(str), data['embeddings'].astype(np.float64)))
    traces, keyboards = load_events(entries)
    originals = embed(bundle.service, traces.values(), 'original')
    np.testing.assert_allclose(originals, np.stack([lookup[s] for s in traces]), rtol=0, atol=1e-5)

    def score(vectors, n):
        g, i = score_v2_cohort(entries, vectors, 'normalized_centroid', n)
        cutoff = bundle.policies[n]['threshold']
        return g.ravel() <= cutoff, int((i <= cutoff).sum())

    baseline = {}
    for n in (1, 2):
        accepted, fa = score(lookup, n)
        saved = ev.read(ev.PAIRED / f'v1_seed123_{n}_attempts.json')
        ev.check((int((~accepted).sum()), fa) == (saved['false_rejects'], saved['false_accepts']),
                 'unmodified test decisions')
        baseline[n] = accepted
    slots = {
        'first': [probe_ids(row)[0] for row in entries],
        'second': [probe_ids(row)[1] for row in entries],
        'enrol1': [row['enrolment_sample_ids'][0] for row in entries],
        'enrol2': [row['enrolment_sample_ids'][1] for row in entries],
    }
    # Every scenario starts from the same saved embeddings. Only changed traces are re-encoded.
    cases = [
        ('Original', 1, 'original', []),
        ('20% shorter intervals', 1, 'faster', ['first']),
        ('20% longer intervals', 1, 'slower', ['first']),
        ('500 ms pause halfway', 1, 'pause', ['first']),
        ('One slower enrolment', 1, 'slower', ['enrol1']),
        ('Two slower enrolments', 1, 'slower', ['enrol1', 'enrol2']),
        ('All events 20 ms later', 1, 'offset', ['first']),
        ('Releases only 20 ms later', 1, 'release', ['first']),
        ('Round timestamps to 8 ms', 1, 'quantize', ['first']),
        ('Original pair', 2, 'original', []),
        ('Slower second probe', 2, 'slower', ['second']),
        ('Pause in second probe', 2, 'pause', ['second']),
    ]
    for name, n, condition, selected in cases:
        ids = [s for slot in selected for s in slots[slot]]
        vectors = lookup.copy()
        if ids:
            values = embed(bundle.service, [traces[s] for s in ids], condition)
            vectors.update(zip(ids, values))
        accepted, fa = score(vectors, n)
        if condition == 'slower' and selected == ['first']:
            verify_slowdown(bundle, entries, traces, accepted)
        recovered, lost = changes(baseline[n], accepted)
        rejected = int((~accepted).sum())
        yield f'| {name} | {n} | {rejected} | {lost} | {recovered} | {fa:,} |'
    for name, group in natural_groups(entries, traces, lookup):
        outcomes = baseline[1][group]
        count = int((~outcomes).sum())
        yield f'| {name} | {outcomes.size} | {count} | {count/outcomes.size:.1%} |'
    for key in ('laptop', 'full', 'other'):
        group = keyboards == key if key != 'other' else ~np.isin(keyboards, ['laptop', 'full'])
        counts = [int((~baseline[n][group]).sum()) for n in (1, 2)]
        yield f'| {key} | {group.sum()} | {counts[0]} | {counts[1]} |'


def main():
    ev.main()
    rows = list(analyze())
    print(*rows, sep='\n')


if __name__ == '__main__':
    main()
