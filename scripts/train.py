"""Trains the iris PAD classifier and tests the best model once at the end."""
import argparse
import json
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from irispad.circle_detector import IrisCropper
from irispad.dataset import CropCache, IrisPADDataset
from irispad.metadata import drop_missing_files, load_metadata
from irispad.metrics import format_metrics, pad_metrics
from irispad.model import FocalLoss, build_classifier, load_checkpoint, save_checkpoint
from irispad.splits import print_split_summary, split_by_subject


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--metadata", required=True, help="metadata CSV, see docs/metadata.md")
    p.add_argument("--data-root", required=True, help="folder that the image paths are relative to")
    p.add_argument("--circle-weights", required=True, help="circle detector weights")
    p.add_argument("--output", default="checkpoints/best.pt")
    p.add_argument("--cache-dir", default="crop_cache")
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--loss", choices=["ce", "focal"], default="ce")
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=12, help="epochs without improvement before stopping")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-patience", type=int, default=3, help="epochs without improvement before halving the LR")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--max-grad-norm", type=float, default=1.0, help="0 turns clipping off")
    p.add_argument("--batch-size", type=int, default=32, help="per GPU")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--amp", action="store_true", help="automatic mixed precision")
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=0, help="seed for weights and shuffling")
    return p.parse_args()


def run_epoch(model, loader, criterion, device, amp, optimizer=None, scaler=None, max_grad_norm=0.0):
    training = optimizer is not None
    model.train(training)
    total_loss, labels_all, preds_all = 0.0, [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with torch.autocast(device.type, enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                if max_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * len(labels)
            labels_all += labels.tolist()
            preds_all += logits.argmax(1).tolist()
    return total_loss / len(labels_all), pad_metrics(labels_all, preds_all)


def main():
    a = parse_args()
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpus = max(torch.cuda.device_count(), 1)
    amp = a.amp and device.type == "cuda"

    records = drop_missing_files(load_metadata(a.metadata), a.data_root)
    splits = split_by_subject(records, seed=a.split_seed)
    print_split_summary(splits)

    cache = CropCache(a.cache_dir)
    if a.rebuild_cache or not cache.exists():
        cache.build(records, a.data_root, IrisCropper(a.circle_weights))
    loaders = {
        name: DataLoader(IrisPADDataset(recs, a.data_root, cache), batch_size=a.batch_size * n_gpus,
                         shuffle=name == "train", num_workers=a.num_workers,
                         pin_memory=device.type == "cuda")
        for name, recs in splits.items()
    }

    counts = Counter(r.label for r in loaders["train"].dataset.records)
    weights = torch.tensor([sum(counts.values()) / (2 * counts[c]) for c in (0, 1)], device=device)
    print(f"[train] {a.loss} loss, class weights {[round(w, 3) for w in weights.tolist()]}, "
          f"{n_gpus} device(s), amp={amp}", flush=True)
    criterion = nn.CrossEntropyLoss(weight=weights) if a.loss == "ce" else FocalLoss(weights, a.focal_gamma)

    model = build_classifier().to(device)
    if n_gpus > 1:
        model = nn.DataParallel(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=a.lr_patience)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    best, best_epoch = -1.0, 0
    for epoch in range(1, a.epochs + 1):
        train_loss, train_m = run_epoch(model, loaders["train"], criterion, device, amp,
                                        optimizer, scaler, a.max_grad_norm)
        val_loss, val_m = run_epoch(model, loaders["val"], criterion, device, amp)
        scheduler.step(val_loss)
        print(f"epoch {epoch:3d} | train loss {train_loss:.4f} balanced acc {train_m['balanced_accuracy']:.4f}"
              f" | val loss {val_loss:.4f} {format_metrics(val_m)}", flush=True)
        if val_m["balanced_accuracy"] > best:
            best, best_epoch = val_m["balanced_accuracy"], epoch
            save_checkpoint(model, output)
        elif epoch - best_epoch >= a.patience:
            print(f"[train] no improvement for {a.patience} epochs, stopping", flush=True)
            break
    if best_epoch == 0:
        raise RuntimeError("No model was saved: check that validation has both live and non-live images.")

    # The test set is used once, with the model chosen on validation
    _, test_m = run_epoch(load_checkpoint(output, device), loaders["test"], criterion, device, amp)
    print(f"\n[test] best epoch {best_epoch}: {format_metrics(test_m)}", flush=True)
    output.with_suffix(".json").write_text(json.dumps(
        {"args": vars(a), "best_epoch": best_epoch, "val_balanced_accuracy": best, "test": test_m}, indent=2))


if __name__ == "__main__":
    main()
