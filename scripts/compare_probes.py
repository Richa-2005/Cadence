"""Compare matched Aalto decisions and measure the additional sample duration."""
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd

from scripts import verify_results as ev
from src.api.capture import timing_sample
from src.training.aalto_v2_evaluate import score_v2_cohort


def probe_ids(entry):
    probes = entry['probe_sample_ids']
    first = entry['impostor_probe_sample_id']
    return first, probes[(probes.index(first) + 1) % len(probes)]


def decisions(genuine, impostor, threshold):
    if any(not a.size or not np.isfinite(a).all() for a in (genuine, impostor)):
        raise ValueError('Both classes need finite distances')
    accepted = genuine.ravel() <= threshold
    false_accepts = np.count_nonzero(impostor <= threshold)
    correct = accepted.sum() + impostor.size - false_accepts
    return dict(genuine=accepted, false_accepts=false_accepts,
                accuracy=correct / (genuine.size + impostor.size),
                balanced=(accepted.mean() + 1 - false_accepts / impostor.size) / 2)


def changes(first, paired):
    if first.shape != paired.shape:
        raise ValueError('Need matching genuine trials')
    return np.count_nonzero(~first & paired), np.count_nonzero(first & ~paired)


def compare(entries, model):
    with np.load(ev.PAIRED / f'{model}_embeddings.npz') as data:
        lookup = dict(zip(data['sample_id'].astype(str), data['embeddings'].astype(np.float64)))
    results = []
    for n in (1, 2):
        saved = ev.read(ev.PAIRED / f'{model}_{n}_attempts.json')
        point = ev.read(ev.DEV / f'{model}_{n}_attempts.json')['calibration']
        ev.check(point == saved['calibration'] and point['target_far'] == .01, model)
        g, i = score_v2_cohort(entries, lookup, 'normalized_centroid', n)
        ev.check((g.size, i.size) == (1000, 999000), model)
        result = decisions(g, i, point['threshold'])
        ev.check(result['false_accepts'] == saved['false_accepts']
                 and (~result['genuine']).sum() == saved['false_rejects'], model)
        results.append(result)
    one, two = results
    recovered, lost = changes(one['genuine'], two['genuine'])
    version, seed = model.split('_seed')
    return (f"| {version} | {seed} | {one['balanced']:.2%} | {two['balanced']:.2%} | "
            f"{one['accuracy']:.4%} | {two['accuracy']:.4%} | {recovered} | {lost} |")


def durations(entries):
    # Read only the section IDs and timestamps. Count the entire typing effort
    # even if the model truncates a sample to the first 70 events.
    seconds, features, masks, ids = [], [], [], []
    with ZipFile(ev.ROOT / 'data/raw/aalto/Keystrokes.zip') as archive:
        for entry in entries:
            subject = entry['subject_id'].removeprefix('aalto_')
            with archive.open(f'Keystrokes/files/{subject}_keystrokes.txt') as source:
                records = pd.read_csv(source, sep='\t', usecols=[
                    'TEST_SECTION_ID', 'PRESS_TIME', 'RELEASE_TIME'],
                    dtype={'TEST_SECTION_ID': str}, on_bad_lines='skip')
            for sample in probe_ids(entry):
                group = records[records.TEST_SECTION_ID == sample.rsplit('_', 1)[1]]
                events = [SimpleNamespace(press=r.PRESS_TIME, release=r.RELEASE_TIME)
                          for r in group.itertuples()]
                x, mask = timing_sample(events)
                features.append(x[0])
                masks.append(mask[0])
                ids.append(sample)
                seconds.append((group.RELEASE_TIME.max() - group.PRESS_TIME.min()) / 1000)
    service = ev.load_bundle(ev.ROOT / ev.BUNDLE_PATH).service
    replay = service.embed(np.stack(features), np.stack(masks))
    with np.load(ev.PAIRED / 'v1_seed123_test_only_embeddings.npz') as data:
        lookup = dict(zip(data['sample_id'].astype(str), data['embeddings']))
        expected = np.stack([lookup[s] for s in ids])
    delta = np.max(np.abs(replay - expected), axis=1)
    ev.check(np.all(delta <= 1e-5), f'probe embeddings ({sum(delta > 1e-5)} mismatches)')
    print(f'{len(ids)} probe embeddings matched, max absolute difference {delta.max():.3g}')
    return np.array(seconds).reshape(-1, 2)


def main():
    ev.main()
    entries = ev.read(ev.PAIRED / 'trials.json')['cohorts']['test']
    rows = [compare(entries, model) for model in
            ('v1_seed123', 'v1_seed124', 'v2_seed42', 'v2_seed43')]
    times = durations(entries)
    for label, values in [('First probe', times[:, 0]), ('Second probe', times[:, 1]),
                          ('Both probes', times.sum(axis=1))]:
        low, median, high = np.percentile(values, [25, 50, 75])
        rows.append(f'| {label} | {median:.2f} s | {low:.2f}–{high:.2f} s |')
    print(*rows, sep='\n')
    section = (ev.ROOT / 'README.md').read_text().split('### One probe versus two\n', 1)[1]
    section = section.split('\n##', 1)[0]
    reported = [line for line in section.splitlines()
                if line.startswith(('| v', '| First probe', '| Second probe', '| Both probes'))]
    ev.check(reported == rows, 'paired accuracy and timing tables')


if __name__ == '__main__':
    main()
