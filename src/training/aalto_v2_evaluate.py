"""Score shared Aalto v2 trials from sample-ID keyed embeddings."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.training.diagnostics import operating_points
from src.training.metrics import verification_metrics


def score_v2_cohort(entries, lookup, scoring="mean_distance", paired_probes=None):
    enrolment = np.stack([[lookup[s] for s in row["enrolment_sample_ids"]] for row in entries])
    if scoring == "normalized_centroid":
        centroids = enrolment.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(centroids, axis=-1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Cannot normalize a zero enrolment centroid")
        enrolment = centroids / norms
    elif scoring != "mean_distance":
        raise ValueError(f"Unknown scoring method: {scoring}")
    probes = np.stack([[lookup[s] for s in row["probe_sample_ids"]] for row in entries])
    impostor_probes = np.stack([lookup[row["impostor_probe_sample_id"]] for row in entries])
    genuine = np.linalg.norm(
        enrolment[:, :, None, :] - probes[:, None, :, :], axis=-1
    ).mean(axis=1)
    if paired_probes is not None:
        first = [row["probe_sample_ids"].index(row["impostor_probe_sample_id"])
                 for row in entries]
        second = (np.asarray(first) + 1) % probes.shape[1]
        rows = np.arange(len(entries))
        genuine = genuine[rows, first][:, None] if paired_probes == 1 else (
            (genuine[rows, first] + genuine[rows, second]) / 2
        )[:, None]
        if paired_probes == 2:
            second_probes = probes[rows, second]
    # Average the five distances. Each other identity supplies one fixed probe.
    impostor = []
    for index, gallery in enumerate(enrolment):
        distances = np.linalg.norm(gallery[:, None, :] - impostor_probes, axis=-1).mean(axis=0)
        if paired_probes == 2:
            second_distances = np.linalg.norm(
                gallery[:, None, :] - second_probes, axis=-1
            ).mean(axis=0)
            distances = (distances + second_distances) / 2
        impostor.append(distances[np.arange(len(entries)) != index])
    impostor = np.stack(impostor)
    return genuine, impostor


def v2_distances_and_labels(genuine, impostor):
    distances = np.concatenate([genuine.ravel(), impostor.ravel()])
    labels = np.arange(len(distances)) < genuine.size
    return distances, labels


def evaluate_v2_embeddings(manifest, sample_ids, embeddings, evaluation_role, scoring="mean_distance", paired_probes=None):
    if paired_probes is not None and paired_probes not in (1, 2):
        raise ValueError("Expected one or two paired probes")
    if evaluation_role not in ("development", "test"):
        raise ValueError("Expected development or test evaluation")
    if manifest["protocol"] != "cadence_aalto_v2_shared_trials_v1":
        raise ValueError("Unexpected trial manifest protocol")
    if (sample_ids.ndim != 1 or embeddings.ndim != 2
            or len(sample_ids) != len(embeddings) or embeddings.shape[1] == 0
            or not np.isfinite(embeddings).all()):
        raise ValueError("Expected sample IDs and a matching finite embedding matrix")
    lookup = dict(zip(sample_ids.astype(str), embeddings.astype(np.float64)))
    if len(lookup) != len(sample_ids):
        raise ValueError("Embedding sample IDs must be unique")

    cohorts = manifest["cohorts"]
    seen_subjects, seen_samples = set(), set()
    for role in ("development", "calibration", "test"):
        entries = cohorts[role]
        if len(entries) < 2:
            raise ValueError(f"Expected at least two subjects in {role}")
        for row in entries:
            subject = row["subject_id"]
            enrol, probes = row["enrolment_sample_ids"], row["probe_sample_ids"]
            ids = set(enrol + probes)
            if (subject in seen_subjects or ids & seen_samples or len(enrol) != 5
                    or len(probes) != 5 or len(ids) != 10
                    or row["impostor_probe_sample_id"] not in probes):
                raise ValueError(f"Invalid or overlapping trial entries in {role}")
            seen_subjects.add(subject)
            seen_samples.update(ids)

    try:
        calibration = score_v2_cohort(cohorts["calibration"], lookup, scoring, paired_probes)
        genuine, impostor = score_v2_cohort(cohorts[evaluation_role], lookup, scoring, paired_probes)
    except KeyError as exc:
        raise ValueError(f"Missing embedding for required sample {exc.args[0]}") from exc

    point = operating_points(*v2_distances_and_labels(*calibration), targets=(.01,))[0]
    threshold = point["threshold"]
    labels = np.r_[np.ones(genuine.shape[1], dtype=bool), np.zeros(impostor.shape[1], dtype=bool)]
    mean_eer = np.mean([
        verification_metrics(np.r_[pos, neg], labels)["eer"]
        for pos, neg in zip(genuine, impostor)
    ])
    false_accepts = int((impostor <= threshold).sum())
    false_rejects = int((genuine > threshold).sum())
    return {
        "evaluation_role": evaluation_role,
        "scoring": scoring,
        "paired_probes": paired_probes,
        "calibration": point,
        "mean_subject_eer": float(mean_eer),
        "eer_method": "mean_subject_nearest_empirical_far_frr",
        "evaluation_far": false_accepts / impostor.size,
        "evaluation_frr": false_rejects / genuine.size,
        "false_accepts": false_accepts,
        "false_rejects": false_rejects,
        "genuine_trials": genuine.size,
        "impostor_trials": impostor.size,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True,
                        help="NPZ containing sample_id and embeddings")
    parser.add_argument("--calibration-embeddings", type=Path,
                        help="Existing embedding NPZ containing the calibration cohort")
    parser.add_argument("--out-path", type=Path, required=True)
    parser.add_argument("--evaluation-role", choices=("development", "test"), default="development")
    parser.add_argument("--scoring", choices=("mean_distance", "normalized_centroid"),
                        default="mean_distance")
    parser.add_argument("--paired-probes", type=int, choices=(1, 2))
    args = parser.parse_args()

    manifest = args.manifest.read_bytes()
    with np.load(args.embeddings, allow_pickle=False) as data:
        ids, vectors = data["sample_id"], data["embeddings"]
    if args.calibration_embeddings is not None:
        with np.load(args.calibration_embeddings, allow_pickle=False) as data:
            ids = np.concatenate([ids, data["sample_id"]])
            vectors = np.concatenate([vectors, data["embeddings"]])
    report = evaluate_v2_embeddings(
        json.loads(manifest), ids, vectors, args.evaluation_role, args.scoring, args.paired_probes
    )
    report["manifest_sha256"] = hashlib.sha256(manifest).hexdigest()
    payload = json.dumps(report, indent=2) + "\n"
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
