"""Looks for ways a person could appear in both train and test. Opens no images."""
import argparse
from collections import Counter, defaultdict

from irispad.metadata import load_metadata
from irispad.splits import SPLITS, print_split_summary, split_by_subject


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata", required=True)
    p.add_argument("--split-seed", type=int, default=42)
    a = p.parse_args()
    splits = split_by_subject(load_metadata(a.metadata), seed=a.split_seed)
    print_split_summary(splits)

    print("\nImages without a subject ID (each one is split as if it were a different person)")
    for s in SPLITS:
        n = sum(r.subject_id is None for r in splits[s])
        print(f"  {s:5s}: {n} ({n / max(len(splits[s]), 1):.1%})")

    print("\nSubject IDs in train that also appear in test under another database")
    print("(may be the same person, or only the same number: check by hand)")
    train_dbs, pairs = defaultdict(set), Counter()
    for r in splits["train"]:
        train_dbs[r.subject_id].add(r.database)
    for sid, db in {(r.subject_id, r.database) for r in splits["test"] if r.subject_id is not None}:
        pairs.update((other, db) for other in train_dbs[sid] if other != db)
    for (tr, te), n in pairs.most_common(20):
        print(f"  train {tr} / test {te}: {n}")
    if not pairs:
        print("  none")

    print("\nImages per type")
    counts = Counter((r.type, s) for s in SPLITS for r in splits[s])
    dbs = defaultdict(set)
    for s in SPLITS:
        for r in splits[s]:
            dbs[r.type].add(r.database)
    print(f"  {'type':16s}" + "".join(f"{s:>9s}" for s in SPLITS) + f"{'databases':>11s}")
    for t in sorted(dbs):
        print(f"  {t:16s}" + "".join(f"{counts[t, s]:9d}" for s in SPLITS) + f"{len(dbs[t]):11d}")


if __name__ == "__main__":
    main()
