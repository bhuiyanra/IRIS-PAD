"""Runs the whole pipeline on made-up images. Needs no data, weights, or GPU."""
import csv
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from irispad.circle_detector import PAD_VALUE, build_circle_model, crop_around
from irispad.metadata import NON_LIVE_TYPES, load_metadata
from irispad.metrics import pad_metrics
from irispad.splits import split_by_subject

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    folder, rng = tmp_path_factory.mktemp("pad"), random.Random(0)
    (folder / "images").mkdir()
    rows = []
    for i in range(160):
        kind = rng.choice(NON_LIVE_TYPES) if i % 3 == 0 else "live"
        level = 60 if kind == "live" else 180
        pixels = np.random.default_rng(i).integers(level - 40, level + 40, (240, 320), dtype=np.uint8)
        Image.fromarray(pixels).save(folder / "images" / f"{i}.png")
        db = rng.choice(["A", "B", "NoID"])
        rows.append([db, f"../images/{i}.png", kind, "" if db == "NoID" else str(rng.randrange(40))])
    with open(folder / "meta.csv", "w", newline="") as f:
        csv.writer(f).writerows([["database", "image_path", "type", "subject_id"]] + rows)

    circle = build_circle_model()  # always answers "center of the image"
    torch.nn.init.zeros_(circle.fc.fc2.weight)
    circle.fc.fc2.bias.data = torch.full((6,), 0.5)
    torch.save(circle.state_dict(), folder / "circle.pth")
    return folder


def run(script, *args):
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                            capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_no_subject_crosses_splits(project):
    splits = split_by_subject(load_metadata(project / "meta.csv"))
    subjects = {k: {(r.database, r.subject_id) for r in v if r.subject_id} for k, v in splits.items()}
    assert not subjects["train"] & subjects["test"]
    assert not subjects["train"] & subjects["val"]
    assert not subjects["val"] & subjects["test"]
    assert sum(map(len, splits.values())) == 160


def test_merged_format_without_header(tmp_path):
    row = [""] * 94
    row[4], row[19], row[30], row[31] = "DB", "../x/1.bmp", "print", "-1"
    with open(tmp_path / "m.csv", "w", newline="") as f:
        csv.writer(f).writerow(row)
    (record,) = load_metadata(tmp_path / "m.csv")
    assert (record.database, record.label, record.subject_id) == ("DB", 1, None)


@pytest.mark.parametrize("cx, cy", [(50, 40), (0, 0), (99, 79), (-500, 900)])
def test_crop_near_and_outside_the_border(cx, cy):
    crop = crop_around(np.zeros((80, 100), np.uint8), cx, cy, 32)
    assert crop.shape == (32, 32)
    assert set(np.unique(crop)) <= {0, PAD_VALUE}


def test_metrics():
    m = pad_metrics([0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 1, 0])
    assert m["live_recall"] == 0.75 and m["attack_recall"] == 0.5
    assert m["balanced_accuracy"] == 0.625


@pytest.mark.parametrize("loss", ["ce", "focal"])
def test_train_evaluate_predict(project, loss):
    common = ["--metadata", project / "meta.csv", "--data-root", project, "--circle-weights", project / "circle.pth"]
    model = project / f"{loss}.pt"
    out = run("train.py", *common, "--output", model, "--cache-dir", project / "cache", "--loss", loss,
              "--epochs", 1, "--num-workers", 0)
    assert "[test] best epoch 1" in out and model.with_suffix(".json").is_file()
    out = run("evaluate.py", *common, "--checkpoints", model, "--exclude-databases", "B",
              "--output", project / "pred.csv")
    assert "Full test set" in out and "and without: B" in out
    out = run("predict.py", project / "images/0.png", "--checkpoint", model, "--circle-weights", project / "circle.pth")
    assert "attack probability" in out


def test_check_split(project):
    assert "Images without a subject ID" in run("check_split.py", "--metadata", project / "meta.csv")
