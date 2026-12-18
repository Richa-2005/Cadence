"""Audit Aalto shard metadata and subject overlap for the v2 desktop benchmark."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def audit_v2_shards(shard_dir):
    shards = sorted(shard_dir.glob("aalto_shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"No Aalto shards found in {shard_dir}")

    subject_counts = Counter()
    sample_ids = set()
    sessions = set()
    duplicate_rows = short_rows = invalid_id_rows = total = 0

    for path in shards:
        # NPZ members are loaded lazily. This audit reads metadata only.
        with np.load(path, allow_pickle=False) as shard:
            subjects = shard["subject_id"].astype(str)
            samples = shard["sample_id"].astype(str)
            lengths = shard["seq_len"]
            session = shard["session"]
            if subjects.ndim != 1 or any(
                values.shape != subjects.shape for values in (samples, lengths, session)
            ):
                raise ValueError(f"Inconsistent metadata shapes in {path.name}")

        total += len(subjects)
        sessions.update(session.tolist())
        short_rows += int(np.count_nonzero(lengths < 50))
        subject_counts.update(subjects.tolist())
        for subject, sample in zip(subjects.tolist(), samples.tolist()):
            duplicate_rows += sample in sample_ids
            sample_ids.add(sample)
            prefix = subject + "_"
            if (not subject.startswith("aalto_") or len(subject) == len("aalto_")
                    or not sample.startswith(prefix) or len(sample) <= len(prefix)):
                invalid_id_rows += 1

    return set(subject_counts), {
        "shards": len(shards),
        "subjects": len(subject_counts),
        "rows": total,
        "rows_shorter_than_50": short_rows,
        "subjects_with_15_rows": sum(count == 15 for count in subject_counts.values()),
        "subjects_with_fewer_than_15_rows": sum(count < 15 for count in subject_counts.values()),
        "subjects_with_more_than_15_rows": sum(count > 15 for count in subject_counts.values()),
        "duplicate_sample_id_rows": duplicate_rows,
        "unexpected_id_format_rows": invalid_id_rows,
        "stored_session_values": sorted(sessions),
    }


def audit_v2_subject_overlap(shard_subjects, split_path, benchmark_path=None):
    raw_split = split_path.read_bytes()
    split = json.loads(raw_split)
    roles = {role: set(split[role]) for role in ("train", "val", "test")}
    if sum(map(len, roles.values())) != len(set.union(*roles.values())):
        raise ValueError("Cadence split roles overlap")

    report = {
        "cadence_split_sha256": hashlib.sha256(raw_split).hexdigest(),
        "cadence_subjects_per_role": {role: len(ids) for role, ids in roles.items()},
        "cadence_subjects_missing_from_shards": {
            role: len(ids - shard_subjects) for role, ids in roles.items()
        },
        "shard_subjects_outside_cadence_split": len(shard_subjects - set.union(*roles.values())),
        "benchmark_overlap": None,
    }
    if benchmark_path is not None:
        raw_benchmark = benchmark_path.read_bytes()
        ids = json.loads(raw_benchmark)
        if (not isinstance(ids, list) or not ids
                or any(not isinstance(s, str) or not s.startswith("aalto_")
                       or len(s) == len("aalto_") for s in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("Expected a JSON array of unique, mapped aalto_<participant_id> strings")
        benchmark = set(ids)
        report["benchmark_overlap"] = {
            "benchmark_subject_list_sha256": hashlib.sha256(raw_benchmark).hexdigest(),
            "benchmark_subjects": len(benchmark),
            "benchmark_subjects_missing_from_shards": len(benchmark - shard_subjects),
            "benchmark_subjects_in_cadence_roles": {
                role: len(benchmark & subjects) for role, subjects in roles.items()
            },
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", required=True, type=Path)
    parser.add_argument("--split-path", required=True, type=Path)
    parser.add_argument("--benchmark-subjects", type=Path,
                        help="Optional JSON array of benchmark participant IDs mapped to Cadence IDs")
    parser.add_argument("--out-path", required=True, type=Path)
    args = parser.parse_args()

    subjects, inventory = audit_v2_shards(args.processed_dir)
    report = {
        "scope": "Metadata inventory and subject overlap only. Trial mapping and checkpoint eligibility are unverified.",
        "inventory": inventory,
        **audit_v2_subject_overlap(subjects, args.split_path, args.benchmark_subjects),
    }
    payload = json.dumps(report, indent=2) + "\n"
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_text(payload)
    print(payload, end="")
    print(f"Saved: {args.out_path}")


if __name__ == "__main__":
    main()
