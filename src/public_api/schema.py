"""Bounded, timing-only wire format. No text, profiles or client-supplied policies."""
import json
from math import isfinite

import numpy as np

from src.inference.bundle import CONFIG, VERSION

MAX_BYTES = 64 * 1024
MIN_EVENTS = 12
MAX_EVENTS = CONFIG['max_events']
ENROLLMENT_COUNT = CONFIG['enrolment_samples']
MICROSECONDS = 1_000_000
MAX_INTERVAL = 60 * MICROSECONDS
MAX_SPAN = 120 * MICROSECONDS


class VersionMismatch(ValueError):
    pass


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError('Duplicate field')
    return fields


def parse_body(body):
    """Decode before schema validation so malformed JSON never reaches FastAPI errors."""
    return json.loads(body.decode('utf-8'), object_pairs_hook=unique_fields)


def decode_samples(payload):
    if not isinstance(payload, dict) or set(payload) != {'version', 'enrollment', 'probes'}:
        raise ValueError('Invalid request')
    if payload['version'] != VERSION:
        raise VersionMismatch('Bundle mismatch')
    enrollment, probes = payload['enrollment'], payload['probes']
    if not isinstance(enrollment, list) or len(enrollment) != ENROLLMENT_COUNT:
        raise ValueError('Invalid enrollment count')
    if not isinstance(probes, list) or len(probes) not in (1, 2):
        raise ValueError('Invalid probe count')

    samples = enrollment + probes
    features = np.zeros((len(samples), MAX_EVENTS, len(CONFIG['features'])), dtype=np.float32)
    mask = np.zeros(features.shape[:2], dtype=bool)
    for i, sample in enumerate(samples):
        if not isinstance(sample, list) or not MIN_EVENTS <= len(sample) <= MAX_EVENTS:
            raise ValueError('Invalid sequence length')
        previous_hold = press = 0
        for j, row in enumerate(sample):
            if not isinstance(row, list) or len(row) != 3:
                raise ValueError('Invalid timing shape')
            if any(type(v) not in (int, float) or abs(v) > MAX_INTERVAL or not isfinite(v)
                   for v in row):
                raise ValueError('Invalid timing value')
            hold, ud, dd = row
            if hold < 0 or dd < 0 or (j == 0 and (ud != 0 or dd != 0)):
                raise ValueError('Invalid timing')
            # Negative UD is legitimate overlap. Allow sub-nanosecond rounding drift.
            if abs(ud - (dd - previous_hold)) > 0.001:
                raise ValueError('Inconsistent transition')
            press += dd
            if press + hold > MAX_SPAN:
                raise ValueError('Sample too long')
            previous_hold = hold
        features[i, :len(sample)] = np.asarray(sample, dtype=np.float64) / MICROSECONDS
        mask[i, :len(sample)] = True
    return features, mask
