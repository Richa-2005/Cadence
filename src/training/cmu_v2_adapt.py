"""Matched fold-aware Aalto-only and mixed CMU continuation, development only."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import torch
from torch.utils.data import default_collate

from src.data.normalization import TimingNormalizer
from src.data.pair_dataset import PairDataset
from src.data.pair_generation import load_pair_index
from src.data.validity import check_lengths, valid_sequences
from src.models.encoder import SiameseNetwork
from src.models.loss import ContrastiveLoss
from .cmu_v2_baseline import make_folds, score_group, transfer_metrics
from .train import run_epoch, sha256


def read_protocol(cmu_dir, path):
    split = json.loads((cmu_dir / 'cmu_subject_split_10_train_rest_test.json').read_text())
    with np.load(cmu_dir / 'cmu.npz', allow_pickle=True) as data:
        arrays = {key: data[key] for key in ('subject_id', 'sample_id', 'session', 'seq_len', 'features', 'mask')}
    subjects = arrays['subject_id'].astype(str)
    ids = arrays['sample_id'].astype(str)
    sessions = arrays['session']
    manifest = json.loads(path.read_text())
    if (set(subjects) != set(split['train']) or set(subjects) & set(split['test'])
            or len(set(ids)) != len(ids)):
        raise ValueError('Expected the original training-only CMU export with unique sample IDs')
    if (manifest['folds'] != make_folds(subjects, seed=42) or manifest['seed'] != 42
            or manifest['training_sessions'] != list(range(1, 7))
            or manifest['enrolment_session'] != 7 or manifest['probe_session'] != 8):
        raise ValueError('Fold roles or sessions do not match the frozen protocol')
    check_lengths(arrays['mask'], arrays['seq_len'])
    if not (arrays['seq_len'] == 11).all() or not valid_sequences(arrays['features'], arrays['mask']).all():
        raise ValueError('Invalid CMU timings or sequence lengths')
    lookup = dict(zip(ids, range(len(ids))))
    enrol, probes = {}, {}
    for subject in sorted(set(subjects)):
        rows = np.array([lookup[s] for s in manifest['enrolment_sample_ids'][subject]])
        if (len(rows) != 5 or len(set(rows)) != 5 or not (subjects[rows] == subject).all()
                or not (sessions[rows] == 7).all()):
            raise ValueError('Invalid enrolment rows')
        enrol[subject] = rows
        rows = np.flatnonzero((subjects == subject) & (sessions == 8))
        probes[subject] = rows[np.argsort(ids[rows])]
        if len(rows) != 50:
            raise ValueError('Expected 50 session-8 probes per subject')
    return arrays, manifest['folds'], enrol, probes


def fitting_data(arrays, fold, directory, normalizer, budget, seed):
    keep = np.isin(arrays['subject_id'].astype(str), fold['train']) & np.isin(arrays['session'], range(1, 7))
    np.savez(directory / 'cmu.npz', **{key: values[keep] for key, values in arrays.items()})
    split = directory / 'fit.json'
    split.write_text(json.dumps(dict(train=fold['train'], val=[], test=[])))
    index = load_pair_index('cmu', 'train', directory, split)
    if len(index.sample_ids) != 1800 or set(index.subjects) != set(fold['train']):
        raise ValueError('Expected 1,800 valid fitting attempts from six subjects')
    return PairDataset(index, pairs_per_epoch=budget, loading='memory', normalizer=normalizer, seed=seed)


def batches(aalto, cmu, updates, batch_size):
    # Identical Aalto pair indices at all unchanged slots in both arms.
    for step in range(updates):
        data = cmu if cmu is not None and (step + 1) % 10 == 0 else aalto
        yield default_collate([data[i] for i in range(step * batch_size, (step + 1) * batch_size)])


def evaluate(model, arrays, enrol, probes, fold, normalizer, device):
    # Score only the held-out roles; fitting samples are not used to calibrate.
    rows = np.concatenate([idx for role in ('calibrate', 'evaluate') for subject in fold[role]
                           for idx in (enrol[subject], probes[subject])])
    model.eval()
    x = normalizer.transform(arrays['features'][rows], arrays['mask'][rows])
    lengths = torch.as_tensor(arrays['seq_len'][rows], dtype=torch.long)
    with torch.inference_mode():
        encoded = model.encoder(torch.from_numpy(x).to(device), lengths).cpu().numpy()
    values = np.zeros((len(arrays['session']), encoded.shape[1]), dtype=encoded.dtype)
    values[rows] = encoded
    scores = [score_group(fold[role], enrol, probes, values, 'encoder') for role in ('calibrate', 'evaluate')]
    return transfer_metrics(*scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cmu-dir', 'folds', 'aalto-dir', 'aalto-split', 'aalto-backup', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--fold', type=int, choices=range(1, 6), help='Omit to run all five folds')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--updates', type=int, default=391, help='Updates per epoch')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    if args.epochs < 1 or args.updates < 10 or args.batch_size < 2 or args.seed < 0:
        parser.error('Require >=1 epoch, >=10 updates, batch size >=2 and nonnegative seed')
    arrays, folds, enrol, probes = read_protocol(args.cmu_dir, args.folds)
    with zipfile.ZipFile(args.aalto_backup) as archive:
        raw = archive.read('best.pt')
        saved = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=False)
        norm = json.loads(archive.read('normalizer.json'))
    if (saved['epoch'] != 30 or saved['config']['protocol'] != 'aalto_only_pilot'
            or norm != saved['normalizer']
            or {p['dataset'] for p in norm['provenance']} != {'aalto'}
            or sha256(args.aalto_split) != saved['config']['artifact_hashes']['split_path']):
        raise ValueError('Expected Aalto-only epoch-30 backup and its original Aalto split')
    normalizer = TimingNormalizer(norm['mean'], norm['std'], norm['reference_seconds'])
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    budget = args.updates * args.batch_size
    aalto_index = load_pair_index('aalto', 'train', args.aalto_dir, args.aalto_split)
    aalto = PairDataset(aalto_index, pairs_per_epoch=budget, loading='memory',
                        normalizer=normalizer, seed=args.seed)

    def start_model():
        torch.manual_seed(args.seed)
        model = SiameseNetwork().to(device)
        model.load_state_dict(saved['model'])
        return model

    def train(model, cmu):
        # Same fresh Adam in both branches; no optimizer history from CMU.
        optimizer = torch.optim.Adam(model.parameters(), lr=.0003)
        history = []
        for epoch in range(30, 30 + args.epochs):
            aalto.set_epoch(epoch)
            if cmu is not None:
                cmu.set_epoch(epoch)
            row = run_epoch(model, batches(aalto, cmu, args.updates, args.batch_size),
                            ContrastiveLoss(1.), device, optimizer)
            if row['pairs'] != budget:
                raise RuntimeError('Unexpected pair budget')
            cmu_updates = args.updates // 10 if cmu is not None else 0
            row.update(epoch=epoch + 1, updates=args.updates, cmu_updates=cmu_updates,
                       cmu_pairs=cmu_updates * args.batch_size, aalto_pairs=budget - cmu_updates * args.batch_size)
            history.append(row)
        return history

    args.output_dir.mkdir(parents=True, exist_ok=False)
    frozen = start_model()
    control = start_model()
    control_history = train(control, None)
    report = dict(scope='Development only; original 41 CMU test subjects excluded',
                  parent_sha256=hashlib.sha256(raw).hexdigest(), folds_sha256=sha256(args.folds),
                  cmu_sha256=sha256(args.cmu_dir / 'cmu.npz'), aalto_split_sha256=sha256(args.aalto_split),
                  config=dict(seed=args.seed, epochs=args.epochs, updates=args.updates,
                              batch_size=args.batch_size, lr=.0003, margin=1., sampling='ordinary dynamic pairs',
                              torch_version=str(torch.__version__), device=str(device)),
                  control_training=control_history, folds=[])
    torch.save(control.state_dict(), args.output_dir / 'aalto_only_last.pt')
    for fold in folds:
        if args.fold is not None and fold['fold'] != args.fold:
            continue
        with tempfile.TemporaryDirectory() as directory:
            cmu = fitting_data(arrays, fold, Path(directory), normalizer, budget, args.seed)
            mixed = start_model()
            history = train(mixed, cmu)
        row = dict(fold=fold['fold'], mixed_training=history, scores={
            name: evaluate(model, arrays, enrol, probes, fold, normalizer, device)
            for name, model in [('frozen', frozen), ('aalto_only', control), ('mixed', mixed)]})
        report['folds'].append(row)
        torch.save(mixed.state_dict(), args.output_dir / f"mixed_fold{fold['fold']}_last.pt")
        (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        for name, scores in row['scores'].items():
            print(f"Fold {fold['fold']} {name}: EER={scores['evaluation_eer']:.2%}, "
                  f"FAR={scores['evaluation_far']:.2%}, FRR={scores['evaluation_frr']:.2%}", flush=True)


if __name__ == '__main__':
    main()
