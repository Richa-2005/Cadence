"""Export Aalto v2 embeddings for the requested cohorts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.data.normalization import TimingNormalizer
from src.data.validity import check_lengths
from src.models.encoder import SiameseNetwork


CHECKPOINT_SHA256 = "f4e305f0b4bd142476ee8ccaff706eca3e2cb6bb0c443b6664a4ac458d400d89"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "processed-dir", "split-path", "checkpoint", "normalizer", "out-path"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--test-only", action="store_true",
                        help="Export only held-out samples from a matched checkpoint")
    parser.add_argument("--confirmation-parent", type=Path)
    parser.add_argument("--v1", action="store_true",
                        help="Export embeddings with a verified v1 encoder")
    args = parser.parse_args()
    if args.v1 and args.test_only:
        parser.error("--v1 exports calibration plus development or confirmation")

    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    split_hash = sha256(args.split_path)
    if (manifest["protocol"] != "cadence_aalto_v2_shared_trials_v1"
            or manifest["max_events"] != 50
            or manifest["cadence_split_sha256"] != split_hash):
        raise ValueError("Expected the shared v2 manifest and its original split")
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    if args.confirmation_parent is not None:
        parent_bytes = args.confirmation_parent.read_bytes()
        parent = json.loads(parent_bytes)
        parent_hash = hashlib.sha256(parent_bytes).hexdigest()
        if (not (args.test_only or args.v1) or manifest.get("confirmation_parent_sha256") != parent_hash
                or any(manifest["cohorts"][role] != parent["cohorts"][role]
                       for role in ("development", "calibration"))
                or any(manifest[key] != parent[key] for key in (
                    "protocol", "cadence_split_sha256", "max_events", "validity_policy", "trial_rule"
                ))):
            raise ValueError("Invalid confirmation manifest provenance")
        old_test = {row["subject_id"] for row in parent["cohorts"]["test"]}
        if any(row["subject_id"] in old_test for row in manifest["cohorts"]["test"]):
            raise ValueError("Confirmation subjects overlap the original test cohort")
        manifest_hash = parent_hash

    checkpoint_hash = sha256(args.checkpoint)
    frozen = checkpoint_hash == CHECKPOINT_SHA256
    # The historical checkpoint contains RNG objects. Fresh controls store tensors
    # and primitive configuration only.
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=not frozen)
    config = None if args.v1 else saved["config"]
    normalizer_hash = sha256(args.normalizer)
    architecture = "cadence"
    if args.v1:
        if (checkpoint_hash not in {
                "c7c17ab8984450c48673d43fd43e3efe7962fc142aa1934d988c89d0dfee49ed",
                "5dd706c8ef8f811d8aa19b1a96385850a993a6b5231c8c02f7717a1661e99010",
        } or normalizer_hash != "591aa862433dd189068715945a3108551fd605a87999bb6c410309a478f4a13a"
                or split_hash != "09ce2ebe890297fb20786959ec3ad37b0da857397707a82ba9f4902309362a94"):
            raise ValueError("Expected a verified v1 encoder, normalizer, and split")
    elif frozen:
        if args.test_only:
            raise ValueError("The historical checkpoint is for development only")
        hashes = config["artifact_hashes"]
        if hashes["split_path"] != split_hash or hashes["normalizer_path"] != normalizer_hash:
            raise ValueError("Split or normalizer differs from the frozen checkpoint provenance")
    else:
        architecture = config["architecture"]
        if (architecture not in ("cadence", "typenet")
                or config["manifest_sha256"] != manifest_hash
                or config["split_sha256"] != split_hash
                or config["normalizer_sha256"] != normalizer_hash
                or config["max_events"] not in (50, 70)):
            raise ValueError("Shared v2 manifest, split, or normalizer differs from checkpoint provenance")

    split = json.loads(args.split_path.read_bytes())
    train, validation, test = (set(split[role]) for role in ("train", "val", "test"))
    expected = {}
    subjects = set()
    roles = ("test",) if args.test_only else ("development", "calibration")
    if args.v1 and args.confirmation_parent is not None:
        roles = ("calibration", "test")
    for role in roles:
        allowed = test - validation if role == "test" else validation - test
        for row in manifest["cohorts"][role]:
            subject = row["subject_id"]
            if subject in subjects or subject not in allowed or subject in train:
                raise ValueError("Expected distinct subjects from the designated split role")
            subjects.add(subject)
            for sample in row["enrolment_sample_ids"] + row["probe_sample_ids"]:
                if sample in expected:
                    raise ValueError("Duplicate sample ID in the selected cohorts")
                expected[sample] = subject

    normalizer = TimingNormalizer.load(args.normalizer)
    encoder = None
    if architecture == "typenet":
        from src.models.typenet_v2 import TypeNetV2Encoder

        encoder = TypeNetV2Encoder()
    model = SiameseNetwork(encoder).to(args.device)
    if args.v1:
        model.encoder.load_state_dict(saved)
    else:
        model.load_state_dict(saved["model"])
    model.eval()
    encoded = {}
    target_ids = sorted(expected)
    limit = 70 if args.v1 else (manifest["max_events"] if frozen else config["max_events"])
    with torch.inference_mode():
        for path in sorted(args.processed_dir.glob("aalto_shard_*.npz")):
            with np.load(path, allow_pickle=False) as shard:
                ids = shard["sample_id"].astype(str)
                rows = np.flatnonzero(np.isin(ids, target_ids))
                if not len(rows):
                    continue
                if any(expected[ids[i]] != subject for i, subject in
                       zip(rows, shard["subject_id"][rows].astype(str))):
                    raise ValueError(f"Sample ownership mismatch in {path.name}")
                features = shard["features"][rows, :limit]
                mask = shard["mask"][rows, :limit]
                lengths = np.minimum(shard["seq_len"][rows], limit)
                check_lengths(mask, lengths)
            x = normalizer.transform(features, mask)
            for start in range(0, len(rows), 256):
                batch = slice(start, start + 256)
                values = model.encoder(
                    torch.from_numpy(x[batch]).to(args.device),
                    torch.as_tensor(lengths[batch], dtype=torch.long),
                ).cpu().numpy()
                for sample, value in zip(ids[rows[batch]], values):
                    if sample in encoded:
                        raise ValueError(f"Duplicate sample ID in {path.name}")
                    encoded[sample] = value

    missing = expected.keys() - encoded.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} selected samples")
    ids = sorted(encoded)
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_path, sample_id=ids, embeddings=np.stack([encoded[s] for s in ids]))
    cohort_names = ", ".join(roles)
    print(f"Exported {len(ids)} {architecture} embeddings for {cohort_names}: {args.out_path}")


if __name__ == "__main__":
    main()
