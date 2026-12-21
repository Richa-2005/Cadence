"""Verify aggregate README results with the private, frozen evaluation exports."""
import json
from pathlib import Path

import numpy as np

from src.inference.bundle import BUNDLE_PATH, load_bundle
from src.inference.service import InferenceService, fingerprint
from src.training.aalto_v2_evaluate import evaluate_v2_embeddings
from src.training.metrics import verification_metrics

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / 'artifacts/v1'
V2 = ROOT / 'artifacts/v2'
CMU = ROOT / 'data/processed/cmu_heldout_test_v1'
EVIDENCE = V2 / 'evidence'
PAIRED = EVIDENCE / 'aalto_v2_paired_confirmation'
DEV = EVIDENCE / 'aalto_v2_paired_probes'


def check(ok, label):
    if not ok:
        raise ValueError(f'Result verification failed: {label}')


def read(path):
    return json.loads(path.read_bytes())


def verify_files(root, digest):
    path = root / 'manifest.json'
    check(fingerprint(path) == digest, path)
    manifest = read(path)
    for name, expected in manifest['files'].items():
        check(fingerprint(root / name) == expected, name)
    return manifest


def cmu_scores(seed):
    service = InferenceService(V1 / f'encoder_seed{seed}.pt', V1 / 'normalizer.json')
    split = read(CMU / 'cmu_subject_split_10_train_rest_test.json')
    subjects = sorted(split['test'])
    check(len(split['train']) == 10 and len(subjects) == 41 and not set(subjects).intersection(split['train']), 'CMU split')
    rng = np.random.default_rng(42)
    # The original subject labels are object arrays. Only load after hash verification.
    with np.load(CMU / 'cmu_enrolment.npz', allow_pickle=True) as data:
        check(np.all(data['session'] == 7), 'CMU enrolment session')
        owners = data['subject_id']
        indices = []
        for subject in subjects:
            pool = np.flatnonzero(owners == subject)  # Preserve stored repetition order.
            check(len(pool) == 50, 'CMU enrolment pool')
            indices.append(rng.choice(pool, 5, replace=False))
        idx = np.concatenate(indices)
        refs = service.embed(data['features'][idx], data['mask'][idx]).reshape(41, 5, 64).mean(1)
        refs /= np.linalg.norm(refs, axis=1, keepdims=True)
    with np.load(CMU / 'cmu_probes.npz', allow_pickle=True) as data:
        check(np.all(data['session'] == 8), 'CMU probe session')
        probes = service.embed(data['features'], data['mask'])
        labels = data['subject_id'][:, None] == np.array(subjects)
    check(np.all(labels.sum(0) == 50) and labels.sum() == len(probes), 'CMU probe counts')
    distances = np.linalg.norm(probes[:, None] - refs, axis=-1)
    return distances.ravel(), labels.ravel()


def baseline_rows(manifest, domain):
    path = V1 / 'enrolment_calibration_v1.json'
    calibration = read(path)
    report = read(V1 / f'{domain}_final_test_v1.json')
    check(report['calibration_sha256'] == fingerprint(path), domain)
    check(report['enrolment_seed'] == calibration['enrolment_seed'] == 42
          and calibration['enrolment_samples'] == 5, 'baseline selection')
    counts = report['genuine_attempts'], report['impostor_attempts']
    if domain == 'aalto':
        check(counts == (162667, 162667) and report['eligible_subjects'] == 16279
              and report['excluded_subjects'] == 2, 'Aalto counts')
    else:
        check(counts == (2050, 82000) and report['subjects'] == 41, 'CMU counts')
    for seed in ('123', '124'):
        model = manifest['models'][seed]
        cal = calibration['models'][seed]
        check(model['epoch'] == 35 and model['source_checkpoint_sha256'] == cal['checkpoint_sha256'], seed)
        development = cal['domains'][domain]
        saved = report['models'][seed]
        eer = saved['descriptive_test_eer']
        np.testing.assert_allclose(eer['eer'], (eer['far'] + eer['frr']) / 2, atol=1e-12, rtol=0)
        if domain == 'cmu':
            distances, labels = cmu_scores(seed)
            replay = verification_metrics(distances, labels)
            np.testing.assert_allclose(replay['eer'], eer['eer'], rtol=0, atol=1e-12)
            frozen = saved['frozen_threshold_results']['development_eer']
            threshold = development['eer_point']['threshold']
            check(frozen['threshold'] == threshold, 'CMU development EER cutoff')
            np.testing.assert_allclose(
                [(distances[~labels] <= threshold).mean(), (distances[labels] > threshold).mean()],
                [frozen['test_far'], frozen['test_frr']], atol=1e-12, rtol=0)
        for point in development['far_targets']:
            target = point['target_far']
            result = saved['frozen_threshold_results'][f'development_far_{target}']
            cutoff = result['threshold']
            check(cutoff == point['threshold'] and point['far'] <= target, 'frozen cutoff')
            far, frr = result['test_far'], result['test_frr']
            for rate, total in zip((frr, far), counts):
                check(0 <= rate <= 1 and abs(rate * total - round(rate * total)) < 1e-8,
                      f'{domain} rate inconsistent with trial count')
            if domain == 'cmu':
                actual = [(distances[~labels] <= cutoff).mean(), (distances[labels] > cutoff).mean()]
                np.testing.assert_allclose(actual, [far, frr], atol=1e-12, rtol=0)
            yield f"| {seed} | {eer['eer']:.2%} | {target:.1%} | {cutoff:.6f} | {far:.4%} | {frr:.2%} |"


def paired_rows():
    trials = read(PAIRED / 'trials.json')
    parent = EVIDENCE / 'replay_inputs/aalto_v2_trials.json'
    split_path = EVIDENCE / 'replay_inputs/aalto_subject_split_80_10_10.json'
    check(trials['seed'] == 46 and trials['confirmation_parent_sha256'] == fingerprint(parent)
          and trials['cadence_split_sha256'] == fingerprint(split_path), 'paired trial provenance')
    split = read(split_path)
    check(trials['cohorts']['calibration'] == read(parent)['cohorts']['calibration'], 'calibration cohort')
    check([len(split[key]) for key in ('train', 'val', 'test')] == [130243, 16280, 16281],
          'Aalto split sizes')
    for role in ('calibration', 'test'):
        users = {row['subject_id'] for row in trials['cohorts'][role]}
        allowed = set(split['val' if role == 'calibration' else 'test'])
        check(len(users) == 1000 and users <= allowed and users.isdisjoint(split['train']), role)
    test_users = {row['subject_id'] for row in trials['cohorts']['test']}
    for earlier in [parent, EVIDENCE / 'aalto_v2_confirmation_trials.json',
                    EVIDENCE / 'aalto_v2_70_comparison/trials.json']:
        check(test_users.isdisjoint(row['subject_id'] for row in read(earlier)['cohorts']['test']), earlier)
    bundle = load_bundle(ROOT / BUNDLE_PATH)
    for model in ('v1_seed123', 'v1_seed124', 'v2_seed42', 'v2_seed43'):
        version, seed = model.split('_seed')
        if version == 'v1':
            calibration = DEV / f'{model}_development_calibration_embeddings.npz'
            test = PAIRED / f'{model}_test_only_embeddings.npz'
        else:
            calibration, = EVIDENCE.glob(f'aalto_v2_cadence_70_hard_seed{seed}_*/development_calibration_embeddings.npz')
            test = PAIRED / f'{model}_embeddings.npz'
        with np.load(test) as a, np.load(calibration) as b:
            ids = np.concatenate([a['sample_id'], b['sample_id']])
            vectors = np.concatenate([a['embeddings'], b['embeddings']])
        for n in (1, 2):
            name = f'{model}_{n}_attempts.json'
            saved, dev = read(PAIRED / name), read(DEV / name)
            check(saved.pop('manifest_sha256') == fingerprint(PAIRED / 'trials.json')
                  and dev['manifest_sha256'] == fingerprint(parent), name)
            check(dev['evaluation_role'] == 'development' and saved['calibration'] == dev['calibration']
                  and saved['calibration']['target_far'] == .01, name)
            replay = evaluate_v2_embeddings(trials, ids, vectors, 'test', 'normalized_centroid', n)
            check(replay == saved, name)
            cutoff = replay['calibration']['threshold']
            if model == 'v1_seed123':
                check(bundle.policies[n]['threshold'] == cutoff, 'serving policy')
            yield (f"| {version} | {seed} | {n} | {cutoff:.6f} | {replay['false_accepts']:,} | "
                   f"{replay['false_rejects']} | {replay['evaluation_far']:.4%} | {replay['evaluation_frr']:.2%} |")


def main():
    manifest = verify_files(V1, 'c41ba4b1e0309c202455c08cd9c3742a7813130ce5c99aa26ef6f75521eff253')
    verify_files(V2, '1cac28510e0082c2640485598fc7fbac70b400b756ff2f1e8547dff519d1032a')
    verify_files(CMU, 'af184b3e222125c8fabd98baf07c224d7404b27440f707b528efd7999c93297d')
    text = (ROOT / 'README.md').read_text()
    for heading, results in [
        ('1. Aalto single-session benchmark', baseline_rows(manifest, 'aalto')),
        ('2. CMU cross-session benchmark', baseline_rows(manifest, 'cmu')),
        ('3. Aalto paired-probe confirmation', paired_rows()),
    ]:
        section = text.split('### ' + heading + '\n', 1)[1].split('\n##', 1)[0]
        reported = [line for line in section.splitlines() if line.startswith('|')][2:]
        expected = list(results)
        check(reported == expected, heading)
        print(f'{heading}: {len(expected)} rows verified')


if __name__ == '__main__':
    main()
