"""Scores saved models on the test split, with results per attack type.

Also reports the test set without images that could leak identity: images with
no subject ID and, if you name them, databases that may share people.
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from irispad.circle_detector import IrisCropper
from irispad.dataset import read_gray, to_input
from irispad.metadata import load_metadata
from irispad.metrics import pad_metrics
from irispad.model import load_checkpoint
from irispad.splits import split_by_subject


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--circle-weights", required=True)
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--exclude-databases", nargs="*", default=[],
                   help="also report results without databases whose name contains any of these")
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--output", default="test_predictions.csv")
    return p.parse_args()


def print_report(name, records, preds, excluded):
    rows = list(zip(records, preds))
    with_id = [(r, p) for r, p in rows if r.subject_id is not None]
    subsets = [("Full test set", rows), ("Without images that have no subject ID", with_id)]
    if excluded:
        subsets.append((f"  and without: {', '.join(excluded)}",
                        [(r, p) for r, p in with_id
                         if not any(e.lower() in r.database.lower() for e in excluded)]))
    print(f"\n===== {name} =====")
    print(f"{'subset':42s}{'live':>8s}{'attack':>8s}{'live rec':>10s}{'att rec':>9s}{'bal acc':>9s}")
    for title, sub in subsets:
        m = pad_metrics([r.label for r, _ in sub], [p for _, p in sub])
        print(f"{title:42s}{m['n_live']:8d}{m['n_attack']:8d}{m['live_recall']:10.4f}"
              f"{m['attack_recall']:9.4f}{m['balanced_accuracy']:9.4f}")
    print(f"\n{'type (full test set)':42s}{'images':>8s}{'missed':>9s}")
    for t in sorted({r.type for r in records if r.label}):
        p = [pred for r, pred in rows if r.type == t]
        print(f"{t:42s}{len(p):8d}{p.count(0) / len(p):9.2%}")


def main():
    a = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets = {Path(c).stem: load_checkpoint(c, device) for c in a.checkpoints}
    if len(nets) < len(a.checkpoints):
        raise SystemExit("Checkpoint files must have different names.")
    test = split_by_subject(load_metadata(a.metadata), seed=a.split_seed)["test"]
    cropper = IrisCropper(a.circle_weights)

    probs = {name: [] for name in nets}
    with ThreadPoolExecutor(8) as pool:
        for s in range(0, len(test), a.batch_size):
            images = list(pool.map(read_gray, [r.resolve(a.data_root) for r in test[s:s + a.batch_size]]))
            x = torch.stack([to_input(c) for c in cropper.crop_batch(images)]).to(device)
            with torch.inference_mode():
                for name, net in nets.items():
                    probs[name] += net(x).softmax(1)[:, 1].tolist()
            if (s // a.batch_size) % 50 == 0:
                print(f"[evaluate] {min(s + a.batch_size, len(test))}/{len(test)}", flush=True)

    for name in nets:
        print_report(name, test, [int(q > 0.5) for q in probs[name]], a.exclude_databases)
    with open(a.output, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "database", "type", "label"] + [f"{n}_prob_attack" for n in nets])
        w.writerows([r.image_path, r.database, r.type, r.label] + [f"{probs[n][i]:.5f}" for n in nets]
                    for i, r in enumerate(test))
    print(f"\nSaved predictions to {a.output}")


if __name__ == "__main__":
    main()
