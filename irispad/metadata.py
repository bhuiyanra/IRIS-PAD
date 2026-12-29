"""Reads the metadata CSV. See docs/metadata.md for the two supported formats."""
from __future__ import annotations

import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

LIVE = "live"
NON_LIVE_TYPES = (
    "contacts", "print", "synthetic", "postmortem",
    "contacts+print", "disease", "artificial", "replay",
)
NO_SUBJECT = {"", "-1", "-1.0"}
IMAGE_EXTENSIONS = (".bmp", ".tif", ".tiff", ".png", ".jpg", ".jpeg")

SIMPLE_COLUMNS = ("database", "image_path", "type", "subject_id")
# Column positions in the merged metadata file, which has no header
MERGED_COLUMNS = {"database": 4, "image_path": 19, "type": 30, "subject_id": 31}


@dataclass
class Record:
    database: str
    image_path: str
    type: str
    subject_id: Optional[str]  # None when the database gives no subject ID

    @property
    def label(self) -> int:
        """0 = live, 1 = non-live."""
        return 0 if self.type == LIVE else 1

    def resolve(self, base_dir) -> Path:
        """Joins the path to base_dir, ignoring any leading '..' or '.'."""
        parts = list(Path(self.image_path).parts)
        while parts and parts[0] in ("..", "."):
            parts.pop(0)
        return Path(base_dir).joinpath(*parts).resolve()


def load_metadata(csv_path) -> List[Record]:
    records, problems = [], Counter()
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        first = next(reader, None)
        if first is None:
            raise ValueError(f"{csv_path} is empty")
        names = [c.strip().lower() for c in first]
        if set(SIMPLE_COLUMNS) <= set(names):
            columns, rows = {c: names.index(c) for c in SIMPLE_COLUMNS}, reader
        else:
            columns = MERGED_COLUMNS
            path_col = columns["image_path"]
            is_header = len(first) <= path_col or not first[path_col].strip().lower().endswith(IMAGE_EXTENSIONS)
            rows = reader if is_header else _chain(first, reader)

        for row in rows:
            if len(row) <= max(columns.values()):
                problems["row too short"] += 1
                continue
            database, path, kind, subject = (row[columns[c]].strip() for c in SIMPLE_COLUMNS)
            kind = kind.lower()
            if not path:
                problems["missing image path"] += 1
            elif kind != LIVE and kind not in NON_LIVE_TYPES:
                problems[f"unknown type '{kind}'"] += 1
            else:
                records.append(Record(database, path, kind, None if subject in NO_SUBJECT else subject))

    for reason, n in problems.items():
        print(f"[metadata] skipped {n} rows: {reason}", flush=True)
    if not records:
        raise ValueError(f"No usable rows in {csv_path}. See docs/metadata.md.")
    print(f"[metadata] {len(records)} images", flush=True)
    return records


def drop_missing_files(records: List[Record], base_dir, workers: int = 8) -> List[Record]:
    with ThreadPoolExecutor(workers) as pool:
        exists = list(pool.map(lambda r: r.resolve(base_dir).is_file(), records))
    kept = [r for r, ok in zip(records, exists) if ok]
    if len(kept) < len(records):
        print(f"[metadata] WARNING: {len(records) - len(kept)} image files not found. "
              "The split will differ from one made with all files.", flush=True)
    if not kept:
        raise FileNotFoundError(f"None of the images were found under {base_dir}")
    return kept


def _chain(first, rest):
    yield first
    yield from rest
