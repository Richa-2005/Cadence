"""Isolate each pilot participant and check capture completeness without printing timings."""
import argparse
from contextlib import closing
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
import sqlite3

import numpy as np
from fastapi.staticfiles import StaticFiles
import uvicorn

import src.api.app as api
from src.data.validity import check_lengths, valid_sequences


def database(root: Path, alias: str):
    if not re.fullmatch(r'p[0-9]{2}', alias):
        raise ValueError('Use an assigned code such as p01')
    return root / 'artifacts' / 'pilot' / alias / 'pilot.sqlite3'


def configure(root, alias, dist):
    path = database(root, alias)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    api.app.state.database = path
    api.app.mount('/', StaticFiles(directory=dist, html=True))


def summarize(rows, alias):
    """One five-sample reference per participant, multiple paired probes allowed."""
    summary = dict(enrolments=0, single=0, same_visit=0, under_24h=0, eligible_pairs=0)
    reference = None
    for row in rows:
        if row['participant'] != alias or not row['session']:
            raise ValueError('Unexpected participant or missing visit code')
        stamp = datetime.fromisoformat(row['created_at'])
        key = (row['profile_id'], row['reference_key'])
        sample = row['sample']
        x = np.asarray(sample['features'], dtype=float)
        mask = np.asarray(sample['mask'])
        if (x.ndim != 3 or x.shape[1:] != (70, 3) or mask.shape != x.shape[:2]
                or mask.dtype != np.bool_ or not valid_sequences(x, mask).all()
                or (mask.sum(1) < 2).any() or np.any(x[:, 0, 1:] != 0)
                or np.any(x[~mask] != 0)):
            raise ValueError('Invalid timing features or mask')
        check_lengths(mask, mask.sum(1))
        if row['stage'] == 'enrolment':
            if reference is not None or len(x) != 5:
                raise ValueError('Expected one enrolment with five samples')
            reference = key, row['session'], stamp
            summary['enrolments'] += 1
            continue
        if (row['stage'] != 'verification' or not reference or reference[0] != key
                or stamp < reference[2] or len(x) not in (1, 2)):
            raise ValueError('Unmatched or invalid verification')
        if len(x) == 1:
            summary['single'] += 1
        elif row['session'] == reference[1]:
            summary['same_visit'] += 1
        elif stamp - reference[2] < timedelta(hours=24):
            summary['under_24h'] += 1
        else:
            summary['eligible_pairs'] += 1
    return summary


def inspect(path, alias):
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute('SELECT stage, participant, session, created_at, profile_id, '
                            'reference_key, payload FROM research_recordings ORDER BY rowid')
        return summarize((dict(row, sample=json.loads(row['payload'])) for row in rows), alias)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['serve', 'check'])
    parser.add_argument('alias', help='Assigned pilot code, e.g. p01')
    args = parser.parse_args()
    if args.action == 'check':
        print(json.dumps(inspect(database(api.ROOT, args.alias), args.alias), indent=2))
    else:
        configure(api.ROOT, args.alias, api.ROOT / 'frontend/dist')
        uvicorn.run(api.app, host='127.0.0.1', port=8010, access_log=False)


if __name__ == '__main__':
    main()
