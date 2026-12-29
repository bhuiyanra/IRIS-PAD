"""Metrics reported in this project."""
from __future__ import annotations

from typing import Dict, Sequence


def pad_metrics(labels: Sequence[int], predictions: Sequence[int]) -> Dict[str, float]:
    """Live recall, attack (non-live) recall, accuracy, and balanced accuracy."""
    pairs = list(zip(labels, predictions))

    def recall(c):
        hits = [p == c for y, p in pairs if y == c]
        return sum(hits) / len(hits) if hits else float("nan")

    live, attack = recall(0), recall(1)
    return {
        "n_live": sum(y == 0 for y, _ in pairs),
        "n_attack": sum(y == 1 for y, _ in pairs),
        "accuracy": sum(y == p for y, p in pairs) / len(pairs) if pairs else float("nan"),
        "live_recall": live,
        "attack_recall": attack,
        "balanced_accuracy": (live + attack) / 2,
    }


def format_metrics(m: Dict[str, float]) -> str:
    return (f"acc {m['accuracy']:.4f} | balanced acc {m['balanced_accuracy']:.4f} | "
            f"live recall {m['live_recall']:.4f} | attack recall {m['attack_recall']:.4f}")
