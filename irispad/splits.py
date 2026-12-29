"""Splits the data so that a subject never appears in more than one split."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List

from sklearn.model_selection import train_test_split

from .metadata import Record

SPLITS = ("train", "val", "test")


def split_by_subject(records: List[Record], train: float = 0.70, val: float = 0.15,
                     test: float = 0.15, seed: int = 42) -> Dict[str, List[Record]]:
    """Subjects are identified by database and subject ID together.

    Two limits to know about:
    - an image without a subject ID is treated as its own subject;
    - a person who appears in two databases is treated as two subjects.
    Run scripts/check_split.py to see how many images this affects.
    """
    if abs(train + val + test - 1.0) > 1e-6:
        raise ValueError("train, val and test must sum to 1")

    groups = defaultdict(list)
    for i, r in enumerate(records):
        groups[f"__single__{i}" if r.subject_id is None else f"{r.database}:{r.subject_id}"].append(r)
    keys = list(groups)
    labels = [Counter(r.label for r in groups[k]).most_common(1)[0][0] for k in keys]

    train_keys, rest, _, rest_labels = train_test_split(
        keys, labels, train_size=train, random_state=seed, stratify=labels)
    val_keys, test_keys = train_test_split(
        rest, train_size=val / (val + test), random_state=seed, stratify=rest_labels)
    return {name: [r for k in part for r in groups[k]]
            for name, part in zip(SPLITS, (train_keys, val_keys, test_keys))}


def print_split_summary(splits: Dict[str, List[Record]]) -> None:
    for name, recs in splits.items():
        fake = sum(r.label for r in recs)
        print(f"[split] {name:5s}: {len(recs):7d} images | live {len(recs) - fake:7d} | "
              f"non-live {fake:6d} ({fake / max(len(recs), 1):.1%})", flush=True)
