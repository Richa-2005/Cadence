"""Train a fresh Cadence or timing-only TypeNet control on Aalto v2."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader, default_collate

from src.data.normalization import TimingNormalizer
from src.data.pair_dataset import PairDataset
from src.data.pair_generation import load_pair_index
from src.models.encoder import SiameseNetwork
from src.models.loss import ContrastiveLoss
from src.models.typenet_v2 import TypeNetV2Encoder
from src.training.train import run_epoch, sha256


NORMALIZER_SHA256 = "591aa862433dd189068715945a3108551fd605a87999bb6c410309a478f4a13a"


class EnrolmentPairDataset(PairDataset):
    def __init__(self, index, **kwargs):
        self.galleries = tuple(rows for rows in index.subject_to_indices.values() if len(rows) >= 6)
        if len(self.galleries) < 2:
            raise ValueError("Need two subjects with at least six valid samples")
        super().__init__(index, **kwargs)

    def __getitem__(self, item):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, item]))
        label = int(rng.integers(2))
        owner = int(rng.integers(len(self.galleries)))
        rows = rng.choice(self.galleries[owner], 6, replace=False)
        probe = rows[-1]
        if not label:
            other = int(rng.integers(len(self.galleries) - 1))
            other += other >= owner
            probe = rng.choice(self.galleries[other])

        def load(row):
            sample = self.store.get(row)
            sample["features"] = torch.from_numpy(self.normalizer.transform(
                sample["features"].numpy(), sample["mask"].numpy()
            ))
            return sample

        return {
            "a": default_collate([load(row) for row in rows[:5]]),
            "b": load(probe),
            "label": torch.tensor(label, dtype=torch.float32),
        }


class EnrolmentSiamese(SiameseNetwork):
    def forward(self, features_a, lengths_a, features_b, lengths_b):
        batch, count, time, channels = features_a.shape
        vectors = self.encoder(features_a.reshape(-1, time, channels), lengths_a.flatten())
        reference = normalize(vectors.reshape(batch, count, -1).mean(dim=1), dim=1)
        return reference, self.encoder(features_b, lengths_b)


def collate_v2_pairs(samples, max_events=50, prefix_rng=None):
    batch = default_collate(samples)
    for side in ("a", "b"):
        batch[side]["features"] = batch[side]["features"][..., :max_events, :]
        batch[side]["length"] = batch[side]["length"].clamp(max=max_events)
    if prefix_rng is not None:
        probe = batch["b"]
        lengths = probe["length"]
        caps = torch.from_numpy(prefix_rng.integers(15, 41, size=len(lengths)))
        shorten = torch.from_numpy(prefix_rng.random(len(lengths)) < 0.5)
        lengths = torch.where(shorten, torch.minimum(lengths, caps), lengths)
        probe["length"] = lengths
        probe["mask"] = torch.arange(probe["features"].shape[1]) < lengths[:, None]
        probe["features"] = probe["features"].masked_fill(~probe["mask"][..., None], 0)
    return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("processed-dir", "split-path", "manifest", "normalizer", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--architecture", choices=("cadence", "typenet"), required=True)
    parser.add_argument("--max-events", type=int, choices=(50, 70), default=50)
    parser.add_argument("--five-sample-enrolment", action="store_true")
    parser.add_argument("--prefix-truncation", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--pairs-per-epoch", type=int, default=50048)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--negative-sampling", choices=("all", "random", "hard"), default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if min(args.epochs, args.pairs_per_epoch, args.batch_size) < 1 or args.seed < 0:
        parser.error("Expected positive training sizes and a nonnegative seed")

    mining = args.negative_sampling != "all"
    if mining and (args.batch_size % 2 or args.pairs_per_epoch % 2):
        parser.error("Balanced sampling requires an even batch size and pair budget")

    if args.five_sample_enrolment and (
        args.architecture != "cadence" or args.max_events != 70 or not mining
    ):
        parser.error("Five-sample training requires Cadence, 70 events and balanced sampling")

    if args.prefix_truncation and args.five_sample_enrolment:
        parser.error("Run prefix truncation and five-sample training as separate experiments")

    manifest = json.loads(args.manifest.read_bytes())
    split_hash = sha256(args.split_path)
    if (manifest["protocol"] != "cadence_aalto_v2_shared_trials_v1"
            or manifest["max_events"] != 50
            or manifest["cadence_split_sha256"] != split_hash):
        raise ValueError("Expected the shared v2 manifest and matching Aalto split")
    if (split_hash != "09ce2ebe890297fb20786959ec3ad37b0da857397707a82ba9f4902309362a94"
            or sha256(args.normalizer) != NORMALIZER_SHA256):
        raise ValueError("Expected the verified Aalto split and its train-only normalizer")
    split = json.loads(args.split_path.read_bytes())
    expected_train = set(split["train"])
    cohort_subjects = {row["subject_id"] for entries in manifest["cohorts"].values() for row in entries}
    if expected_train & cohort_subjects:
        raise ValueError("Training subjects overlap with benchmark subjects")

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    normalizer = TimingNormalizer.load(args.normalizer)
    index = load_pair_index("aalto", "train", args.processed_dir, args.split_path)
    if not set(index.subjects) <= expected_train:
        raise ValueError("Unexpected subjects in the training index")
    candidate_batch_size = args.batch_size * (2 if mining else 1)
    candidate_count = args.pairs_per_epoch
    if mining:
        updates = (args.pairs_per_epoch + args.batch_size - 1) // args.batch_size
        candidate_count = (updates + 8) * candidate_batch_size
    dataset_class = EnrolmentPairDataset if args.five_sample_enrolment else PairDataset
    dataset = dataset_class(index, pairs_per_epoch=candidate_count, seed=args.seed,
                          loading="memory", normalizer=normalizer)
    prefix_rng = np.random.default_rng(args.seed) if args.prefix_truncation else None
    loader = DataLoader(dataset, batch_size=candidate_batch_size, collate_fn=partial(
        collate_v2_pairs, max_events=args.max_events, prefix_rng=prefix_rng
    ))
    encoder = TypeNetV2Encoder() if args.architecture == "typenet" else None
    model_class = EnrolmentSiamese if args.five_sample_enrolment else SiameseNetwork
    model = model_class(encoder).to(device)
    criterion = ContrastiveLoss(1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "architecture": args.architecture,
        "prefix_truncation": args.prefix_truncation,
        "enrolment_samples": 5 if args.five_sample_enrolment else 1,
        "manifest_sha256": sha256(args.manifest),
        "split_sha256": split_hash,
        "normalizer_sha256": NORMALIZER_SHA256,
        "seed": args.seed,
        "epochs": args.epochs,
        "pairs_per_epoch": args.pairs_per_epoch,
        "batch_size": args.batch_size,
        "negative_sampling": args.negative_sampling,
        "candidate_batch_size": candidate_batch_size,
        "lr": 0.001,
        "margin": 1.0,
        "max_events": args.max_events,
        "torch_version": str(torch.__version__),
    }
    history = []
    for epoch in range(args.epochs):
        dataset.set_epoch(epoch)
        metrics = run_epoch(
            model, loader, criterion, device, optimizer,
            negative_sampling=args.negative_sampling, selected_batch_size=args.batch_size,
            pair_budget=args.pairs_per_epoch, seed=args.seed, epoch=epoch,
        )
        if metrics["pairs"] != args.pairs_per_epoch:
            raise RuntimeError("Candidate pool exhausted before reaching the training pair budget")
        history.append({"epoch": epoch + 1, **metrics})
        print(f"Epoch {epoch + 1}/{args.epochs}: pairs={metrics['pairs']} "
              f"loss={metrics['loss']:.4f}", flush=True)
    torch.save({"model": model.state_dict(), "config": config}, args.output_dir / "last.pt")
    (args.output_dir / "report.json").write_text(
        json.dumps({"config": config, "training": history}, indent=2) + "\n"
    )
    print(f"Saved: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
