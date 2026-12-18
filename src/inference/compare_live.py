"""Replay consented local recordings with both versions and one or two probes."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.inference.service import InferenceService
from src.training.diagnostics import operating_points


def compare_recordings(payload, assets):
    if (payload.get('version') != 1 or payload.get('units') != 'seconds'
            or payload.get('feature_names') != ['H', 'UD', 'DD']):
        raise ValueError('Expected a Cadence recording export')
    records = payload['recordings']
    enrolments = {}
    for row in records:
        if row['stage'] == 'enrolment':
            enrolments[(row['profile_id'], row['reference_key'])] = row
    results = []
    for version, seeds in (('v1', (123, 124)), ('v2', (42, 43))):
        for seed in seeds:
            service = InferenceService(
                assets / version / f'encoder_seed{seed}.pt', assets / version / 'normalizer.json'
            )
            references = {}
            for key, row in enrolments.items():
                sample = row['sample']
                x, mask = np.asarray(sample['features'], dtype=np.float32), np.asarray(sample['mask'], bool)
                references[key] = service.enrol(x, mask)
            for row in records:
                if row['stage'] != 'verification':
                    continue
                key = (row['profile_id'], row['reference_key'])
                if key not in references:
                    raise ValueError('Probe references missing recorded enrolment')
                enrolled = enrolments[key]
                # Later sessions from both genuine and impostor participants.
                if row['session'] == enrolled['session']:
                    continue
                sample = row['sample']
                x, mask = np.asarray(sample['features'], np.float32), np.asarray(sample['mask'], bool)
                if len(x) != 2:
                    continue
                result = service.verify(x, mask, references[key], attempts=2)
                for count, distance in ((1, result['distances'][0]), (2, result['distance'])):
                    results.append(dict(
                        recording_id=row['id'], participant=row['participant'],
                        claimed_participant=enrolled['participant'],
                        session=row['session'], enrolment_session=enrolled['session'],
                        model=f'{version}_seed{seed}', model_sha256=service.model_sha256,
                        normalizer_sha256=service.normalizer_sha256,
                        attempts=count, genuine=int(row['participant'] == enrolled['participant']),
                        distance=distance,
                    ))
    if not results:
        raise ValueError('Record two-attempt verification in a different session from enrolment')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recordings', required=True, type=Path)
    parser.add_argument('--assets', type=Path, default=Path(__file__).resolve().parents[2] / 'artifacts')
    parser.add_argument('--out-path', required=True, type=Path)
    parser.add_argument('--calibration-participants', nargs='+')
    parser.add_argument('--evaluation-participants', nargs='+')
    args = parser.parse_args()
    if bool(args.calibration_participants) != bool(args.evaluation_participants):
        parser.error('Supply both calibration and evaluation participant groups')
    if args.calibration_participants and set(args.calibration_participants) & set(args.evaluation_participants):
        parser.error('Calibration and evaluation participants must be disjoint')
    rows = compare_recordings(json.loads(args.recordings.read_text()), args.assets)
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    with args.out_path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved {len(rows)} scores to {args.out_path}')
    if args.calibration_participants:
        results = []
        for model in sorted({row['model'] for row in rows}):
            for count in (1, 2):
                groups = []
                for people in (set(args.calibration_participants), set(args.evaluation_participants)):
                    selected = [row for row in rows if row['model'] == model and row['attempts'] == count
                                and row['participant'] in people and row['claimed_participant'] in people]
                    if {row['genuine'] for row in selected} != {0, 1}:
                        raise ValueError('Each participant group needs genuine and impostor recordings')
                    groups.append(selected)
                calibration, evaluation = groups
                point = operating_points(
                    [row['distance'] for row in calibration],
                    [row['genuine'] for row in calibration], targets=(.01,)
                )[0]
                genuine = [row['distance'] for row in evaluation if row['genuine']]
                impostor = [row['distance'] for row in evaluation if not row['genuine']]
                rejected = sum(distance > point['threshold'] for distance in genuine)
                accepted = sum(distance <= point['threshold'] for distance in impostor)
                results.append(dict(model=model, attempts=count, calibration=point,
                                    genuine_attempts=len(genuine), impostor_attempts=len(impostor),
                                    false_rejects=rejected, false_accepts=accepted,
                                    frr=rejected/len(genuine), far=accepted/len(impostor)))
        report = args.out_path.with_suffix('.json')
        report.write_text(json.dumps(dict(
            calibration_participants=args.calibration_participants,
            evaluation_participants=args.evaluation_participants, results=results
        ), indent=2) + '\n')
        print(f'Saved calibrated comparison to {report}')


if __name__ == '__main__':
    main()
