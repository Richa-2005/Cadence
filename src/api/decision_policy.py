"""Build-time validation of the original research exports."""
import hashlib
import json
from pathlib import Path


def load_decision_policy(assets: Path, seed='123'):
    manifest = json.loads((assets / 'manifest.json').read_text())
    calibration = json.loads((assets / 'enrolment_calibration_v1.json').read_text())
    model = manifest['models'][seed]
    recorded = calibration['models'][seed]
    if model['source_checkpoint_sha256'] != recorded['checkpoint_sha256']:
        raise ValueError('Model does not match threshold calibration')
    for filename in (model['file'], 'normalizer.json', 'enrolment_calibration_v1.json'):
        digest = hashlib.sha256((assets / filename).read_bytes()).hexdigest()
        if digest != manifest['files'][filename]:
            raise ValueError(f'Inference asset changed: {filename}')
    if hashlib.sha256((assets / 'normalizer.json').read_bytes()).hexdigest() != calibration['normalizer_sha256']:
        raise ValueError('Normalizer does not match calibration')
    point = next(p for p in recorded['domains']['cmu']['far_targets'] if p['target_far'] == .01)
    threshold = float(point['threshold'])
    if not 0 <= threshold <= 2:
        raise ValueError('Invalid calibrated threshold')
    return dict(threshold=threshold, source='CMU development · five-sample enrolment',
                target_development_far=.01, live_browser_calibrated=False)


def load_aalto_decision_policy(assets: Path, research_assets: Path, seed='123', attempts=1):
    """Use matched Aalto calibration for one or two probes."""
    if attempts not in (1, 2):
        raise ValueError('Expected one or two attempts')
    policy = load_decision_policy(assets, seed)
    manifest = json.loads((research_assets / 'manifest.json').read_text())
    relative = f'evidence/aalto_v2_paired_probes/v1_seed{seed}_{attempts}_attempts.json'
    path = research_assets / relative
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['files'][relative]:
        raise ValueError('Paired calibration evidence changed')
    model_path = assets / json.loads((assets / 'manifest.json').read_text())['models'][seed]['file']
    expected_models = {
        '123': 'c7c17ab8984450c48673d43fd43e3efe7962fc142aa1934d988c89d0dfee49ed',
        '124': '5dd706c8ef8f811d8aa19b1a96385850a993a6b5231c8c02f7717a1661e99010',
    }
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != expected_models[seed]:
        raise ValueError('Paired calibration belongs to a different model')
    report = json.loads(path.read_text())
    if report['paired_probes'] != attempts or report['scoring'] != 'normalized_centroid':
        raise ValueError('Calibration scoring mismatch')
    point = report['calibration']
    if report['evaluation_role'] != 'development' or point['target_far'] != .01:
        raise ValueError('Expected development calibration at 1% target FAR')
    threshold = float(point['threshold'])
    if not 0 <= threshold <= 2:
        raise ValueError('Invalid paired threshold')
    return dict(**{**policy, 'threshold': threshold,
                   'source': f'Aalto development · five-sample enrolment · {attempts} attempt(s)',
                   'calibration_manifest_sha256': report['manifest_sha256'],
                   'attempts': attempts})
