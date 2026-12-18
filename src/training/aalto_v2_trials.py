"""Build shared Aalto desktop trials for the timing-only v2 comparison."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.data.validity import POLICY, check_lengths, valid_sequences


MAX_EVENTS = 50
ENROLMENT_COUNT = 5
PROBE_COUNT = 5


def build_v2_trials(processed_dir, split_path, subjects_per_role, seed, excluded_test_subjects=()):
    if subjects_per_role < 2 or seed < 0:
        raise ValueError("Require at least two subjects per role and a nonnegative seed")

    raw_split = split_path.read_bytes()
    split = json.loads(raw_split)
    roles = {role: set(split[role]) for role in ("train", "val", "test")}
    if any(len(roles[role]) != len(split[role]) for role in roles):
        raise ValueError("Duplicate subject in the split")
    if len(set.union(*roles.values())) != sum(map(len, roles.values())):
        raise ValueError("Cadence split roles overlap")

    shards = sorted(processed_dir.glob("aalto_shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"No Aalto shards found in {processed_dir}")

    candidates = sorted(roles["val"] | roles["test"])
    valid_samples = defaultdict(list)
    seen_samples = set()
    for path in shards:
        with np.load(path, allow_pickle=False) as shard:
            subjects = shard["subject_id"].astype(str)
            selected = np.isin(subjects, candidates)
            if not selected.any():
                continue
            subjects = subjects[selected]
            samples = shard["sample_id"][selected].astype(str)
            lengths = shard["seq_len"][selected]
            mask = shard["mask"][selected]
            check_lengths(mask, lengths)
            keep = valid_sequences(shard["features"][selected], mask)

        for subject, sample, valid in zip(subjects, samples, keep):
            if sample in seen_samples:
                raise ValueError(f"Duplicate sample ID in {path.name}")
            seen_samples.add(sample)
            if valid:
                valid_samples[subject].append(sample)

    required_samples = ENROLMENT_COUNT + PROBE_COUNT
    eligible = {
        role: sorted(subject for subject in roles[role] - (set(excluded_test_subjects) if role == "test" else set())
                     if len(valid_samples.get(subject, ())) >= required_samples)
        for role in ("val", "test")
    }
    if (len(eligible["val"]) < 2 * subjects_per_role
            or len(eligible["test"]) < subjects_per_role):
        raise ValueError("Too few eligible subjects for the requested cohorts")

    rng = np.random.default_rng(seed)
    validation = rng.permutation(eligible["val"])[:2 * subjects_per_role]
    cohorts = {
        "development": validation[:subjects_per_role],
        "calibration": validation[subjects_per_role:],
        "test": rng.permutation(eligible["test"])[:subjects_per_role],
    }
    manifest = {
        "protocol": "cadence_aalto_v2_shared_trials_v1",
        "seed": seed,
        "cadence_split_sha256": hashlib.sha256(raw_split).hexdigest(),
        "max_events": MAX_EVENTS,
        "validity_policy": POLICY,
        "validity_scope": "full stored sequence before truncation",
        "trial_rule": (
            "For each claimant within a cohort, compare all five of their probe IDs "
            "as genuine and the impostor probe ID of every other subject as impostor."
        ),
        "cohorts": {},
    }
    for role, subjects in cohorts.items():
        entries = []
        for subject in sorted(subjects.tolist()):
            chosen = rng.permutation(sorted(valid_samples[subject]))[:required_samples].tolist()
            probes = chosen[ENROLMENT_COUNT:]
            entries.append({
                "subject_id": subject,
                "enrolment_sample_ids": chosen[:ENROLMENT_COUNT],
                "probe_sample_ids": probes,
                "impostor_probe_sample_id": probes[int(rng.integers(len(probes)))],
            })
        manifest["cohorts"][role] = entries
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", required=True, type=Path)
    parser.add_argument("--split-path", required=True, type=Path)
    parser.add_argument("--out-path", required=True, type=Path)
    parser.add_argument("--subjects-per-role", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confirmation-parent", type=Path)
    args = parser.parse_args()

    parent_bytes = args.confirmation_parent.read_bytes() if args.confirmation_parent else None
    parent = json.loads(parent_bytes) if parent_bytes is not None else None
    excluded = [row["subject_id"] for row in parent["cohorts"]["test"]] if parent else []
    manifest = build_v2_trials(
        args.processed_dir, args.split_path, args.subjects_per_role, args.seed, excluded
    )
    if parent is not None:
        for key in ("protocol", "cadence_split_sha256", "max_events", "validity_policy", "trial_rule"):
            if parent[key] != manifest[key]:
                raise ValueError(f"Confirmation protocol differs from parent: {key}")
        for role in ("development", "calibration"):
            manifest["cohorts"][role] = parent["cohorts"][role]
        manifest["confirmation_parent_sha256"] = hashlib.sha256(parent_bytes).hexdigest()
    payload = json.dumps(manifest, indent=2) + "\n"
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_text(payload)
    for role, entries in manifest["cohorts"].items():
        count = len(entries)
        print(f"{role}: {count} subjects, {count * PROBE_COUNT} genuine trials, "
              f"{count * (count - 1)} impostor trials")
    print(f"Manifest SHA-256: {hashlib.sha256(payload.encode()).hexdigest()}")
    print(f"Saved: {args.out_path}")


if __name__ == "__main__":
    main()
