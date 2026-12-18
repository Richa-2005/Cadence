"""Generate CMU development folds and score fixed, no-CMU-training controls."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from src.data.normalization import TimingNormalizer
from src.data.validity import check_lengths, valid_sequences
from src.models.encoder import SiameseNetwork
from .diagnostics import operating_points
from .metrics import verification_metrics


def make_folds(subjects, seed=42):
    subjects = sorted(set(subjects))
    if len(subjects) != 10:
        raise ValueError('Expected the ten original CMU training subjects')
    groups = np.random.default_rng(seed).permutation(subjects).reshape(5, 2).tolist()
    return [
        dict(fold=i + 1, evaluate=group, calibrate=groups[(i + 1) % 5],
             train=sorted(set(subjects) - set(group) - set(groups[(i + 1) % 5])))
        for i, group in enumerate(groups)
    ]


def score_group(subjects, enrol, probes, values, method):
    references = np.stack([values[enrol[s]].mean(axis=0) for s in subjects])
    if method == 'encoder':
        norms = np.linalg.norm(references, axis=1, keepdims=True)
        if (norms < 1e-8).any():
            raise ValueError('Degenerate embedding reference')
        references /= norms
    rows = np.concatenate([probes[s] for s in subjects])
    owners = np.repeat(np.arange(len(subjects)), [len(probes[s]) for s in subjects])
    delta = values[rows, None] - references[None]
    if method == 'encoder':
        distance = np.linalg.norm(delta, axis=2)
    else:
        # Regularised per-reference mean absolute deviation from five attempts.
        scales = np.stack([np.abs(values[enrol[s]] - ref).mean(axis=0)
                           for s, ref in zip(subjects, references)])
        distance = (np.abs(delta) / np.maximum(scales, .01)).mean(axis=2)
    labels = owners[:, None] == np.arange(len(subjects))[None, :]
    return distance.ravel().astype(np.float64), labels.ravel()


def transfer_metrics(calibration, evaluation, target=.01):
    d, y = evaluation
    point = operating_points(*calibration, targets=[target])[0]
    accepted = d <= point['threshold']
    return dict(calibration=point, evaluation_far=float(accepted[~y].mean()),
                evaluation_frr=float((~accepted[y]).mean()),
                evaluation_eer=verification_metrics(d, y)['eer'],
                false_accepts=int(accepted[~y].sum()),
                false_rejects=int((~accepted[y]).sum()),
                genuine_attempts=int(y.sum()), impostor_attempts=int((~y).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cmu-dir', type=Path, required=True)
    parser.add_argument('--aalto-backup', type=Path, required=True,
                        help='Trusted local epoch-30 trainer backup ZIP')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    split_path = args.cmu_dir / 'cmu_subject_split_10_train_rest_test.json'
    split = json.loads(split_path.read_text())
    with np.load(args.cmu_dir / 'cmu.npz', allow_pickle=True) as data:
        subjects, ids = data['subject_id'].astype(str), data['sample_id'].astype(str)
        x, mask, lengths, sessions = (data[k] for k in ('features', 'mask', 'seq_len', 'session'))
    if set(subjects) != set(split['train']) or set(subjects) & set(split['test']):
        raise ValueError('Provide the training-only CMU export, not the full dataset')
    check_lengths(mask, lengths)
    if not valid_sequences(x, mask).all() or not (lengths == 11).all() or len(set(ids)) != len(ids):
        raise ValueError('Unexpected invalid CMU export')
    folds = make_folds(subjects)
    rng = np.random.default_rng(42)
    enrol, probes = {}, {}
    for subject in sorted(set(subjects)):
        ordered = np.flatnonzero(subjects == subject)
        ordered = ordered[np.argsort(ids[ordered])]
        pool = ordered[sessions[ordered] == 7]
        probes[subject] = ordered[sessions[ordered] == 8]
        if len(pool) != 50 or len(probes[subject]) != 50:
            raise ValueError('Expected 50 attempts per reserved session')
        enrol[subject] = rng.choice(pool, 5, replace=False)
    with zipfile.ZipFile(args.aalto_backup) as archive:
        raw = archive.read('best.pt')
        saved = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=False)
        norm = json.loads(archive.read('normalizer.json'))
    if (saved['epoch'] != 30 or saved['config']['protocol'] != 'aalto_only_pilot'
            or norm != saved['normalizer']
            or {p['dataset'] for p in norm['provenance']} != {'aalto'}):
        raise ValueError('Expected the Aalto-only epoch-30 checkpoint and matching normalizer')
    normalizer = TimingNormalizer(norm['mean'], norm['std'], norm['reference_seconds'])
    model = SiameseNetwork()
    model.load_state_dict(saved['model'])
    model.eval()
    with torch.inference_mode():
        vectors = model.encoder(torch.from_numpy(normalizer.transform(x, mask)),
                                torch.as_tensor(lengths, dtype=torch.long)).numpy()

    results = {}
    for method, values in [('encoder', vectors), ('scaled_manhattan', x[:, :11].reshape(len(x), -1))]:
        rows = []
        for fold in folds:
            cal, ev = [score_group(fold[role], enrol, probes, values, method)
                       for role in ('calibrate', 'evaluate')]
            rows.append(dict(fold=fold['fold'], **transfer_metrics(cal, ev)))
        results[method] = dict(folds=rows, means={
            k: float(np.mean([r[k] for r in rows]))
            for k in ('evaluation_far', 'evaluation_frr', 'evaluation_eer')
        })
        print(method, results[method]['means'])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in [('folds', dict(seed=42, folds=folds, enrolment_session=7,
                                        probe_session=8, training_sessions=list(range(1, 7)),
                                        enrolment_sample_ids={s: ids[r].tolist() for s, r in enrol.items()})),
                          ('baseline', dict(checkpoint_sha256=hashlib.sha256(raw).hexdigest(),
                                            cmu_sha256=hashlib.sha256((args.cmu_dir / 'cmu.npz').read_bytes()).hexdigest(),
                                            scope='Development only; no CMU model fitting', results=results))]:
        (args.output_dir / f'{name}.json').write_text(json.dumps(payload, indent=2) + '\n')


if __name__ == '__main__':
    main()
