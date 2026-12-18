"""Runtime contract for the frozen Cadence v1 demo."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from src.inference.service import InferenceService, fingerprint

VERSION = '1.0.0'
# Pin the complete release, including the model-to-threshold mapping.
MANIFEST_SHA256 = '7617d22745781a75d4e5b6ac867e3c71c343dec5ae8e4f2028d9bee2ca55c108'
BUNDLE_PATH = Path('artifacts/serving') / VERSION
CONFIG = {
    'encoder': 'KeystrokeEncoder', 'seed': 123, 'embedding_dim': 64,
    'features': ['H', 'UD', 'DD'], 'units': 'seconds', 'max_events': 70,
    'normalization': 'signed_log_standardize_v1', 'enrolment_samples': 5,
    'scoring': 'normalized_centroid', 'distance': 'euclidean',
    'probe_aggregation': 'mean_distance',
}


@dataclass(frozen=True)
class ServingBundle:
    version: str
    service: InferenceService
    policies: dict[int, dict]


def load_policies(path: Path) -> dict[int, dict]:
    thresholds = json.loads(path.read_text())
    if not isinstance(thresholds, dict) or set(thresholds) != {'1', '2'}:
        raise ValueError('Expected one- and two-probe policies in thresholds.json')
    policies = {}
    for count in (1, 2):
        policy = thresholds[str(count)]
        if not isinstance(policy, dict):
            raise ValueError(f'Invalid policy for {count} attempts')
        cutoff = policy.get('threshold')
        if (type(policy.get('attempts')) is not int or policy['attempts'] != count
                or type(cutoff) not in (int, float) or not 0 <= cutoff <= 2
                or policy.get('target_development_far') != .01
                or policy.get('live_browser_calibrated') is not False
                or not isinstance(policy.get('source'), str) or not policy['source'].strip()):
            raise ValueError(f'Invalid policy for {count} attempts')
        policies[count] = policy
    cohort = policies[1].get('calibration_manifest_sha256')
    if (not isinstance(cohort, str) or len(cohort) != 64
            or any(c not in '0123456789abcdef' for c in cohort)
            or policies[2].get('calibration_manifest_sha256') != cohort):
        raise ValueError('Incompatible calibration manifests')
    return policies


def load_bundle(directory: Path) -> ServingBundle:
    manifest_path = directory / 'manifest.json'
    if fingerprint(manifest_path) != MANIFEST_SHA256:
        raise ValueError(f'Unexpected manifest.json for serving bundle {VERSION}')
    manifest = json.loads(manifest_path.read_text())
    if (not isinstance(manifest, dict) or manifest.get('version') != VERSION
            or manifest.get('config') != CONFIG):
        raise ValueError('Unsupported serving bundle version or configuration')
    files = manifest.get('files')
    if not isinstance(files, dict) or set(files) != {'encoder.pt', 'normalizer.json', 'thresholds.json'}:
        raise ValueError('Invalid file list in manifest.json')
    for name, digest in files.items():
        if fingerprint(directory / name) != digest:
            raise ValueError(f'Serving asset changed: {name}')
    policies = load_policies(directory / 'thresholds.json')
    service = InferenceService(directory / 'encoder.pt', directory / 'normalizer.json')

    # Exercise the actual normalization and encoder path before accepting traffic.
    features = np.zeros((1, CONFIG['max_events'], len(CONFIG['features'])), dtype=np.float32)
    features[0, :2] = [[.07, 0, 0], [.08, .05, .12]]
    mask = np.arange(CONFIG['max_events'])[None, :] < 2
    if service.embed(features, mask).shape != (1, CONFIG['embedding_dim']):
        raise ValueError('Unexpected encoder output shape')
    return ServingBundle(manifest['version'], service, policies)
