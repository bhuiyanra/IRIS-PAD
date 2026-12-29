"""PyTorch dataset and the crop cache that keeps training from re-cropping images."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .circle_detector import IrisCropper
from .metadata import Record

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def to_input(crop: np.ndarray) -> torch.Tensor:
    """Turns a grayscale uint8 crop into a normalized 3-channel tensor."""
    x = torch.from_numpy(np.array(crop)).float().div(255)
    return (x.expand(3, -1, -1) - _MEAN) / _STD


def read_gray(path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("L").copy()


class CropCache:
    """All crops in one memory-mapped array, plus an index from image path to row."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.array_path = self.folder / "crops.npy"
        self.index_path = self.folder / "crops_index.json"

    def exists(self) -> bool:
        return self.array_path.is_file() and self.index_path.is_file()

    def build(self, records: List[Record], base_dir, cropper: IrisCropper, batch_size: int = 128) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        size = cropper.crop_size
        array = np.lib.format.open_memmap(self.array_path, mode="w+", dtype=np.uint8,
                                          shape=(len(records), size, size))
        index = {}
        for start in range(0, len(records), batch_size):
            images, paths = [], []
            for r in records[start:start + batch_size]:
                path = r.resolve(base_dir)
                try:
                    images.append(read_gray(path))
                    paths.append(str(path))
                except OSError as err:
                    print(f"[cache] skipped {path}: {err}", flush=True)
            if images:
                for path, crop in zip(paths, cropper.crop_batch(images)):
                    array[len(index)] = crop
                    index[path] = len(index)
            if (start // batch_size) % 100 == 0:
                print(f"[cache] {len(index)}/{len(records)}", flush=True)
        array.flush()
        self.index_path.write_text(json.dumps(index))
        print(f"[cache] saved {len(index)} crops to {self.array_path}", flush=True)


class IrisPADDataset(Dataset):
    """Reads crops from the cache. Images missing from the cache are dropped."""

    def __init__(self, records: List[Record], base_dir, cache: CropCache):
        index = json.loads(cache.index_path.read_text())
        found = [(r, index.get(str(r.resolve(base_dir)))) for r in records]
        self.records = [r for r, row in found if row is not None]
        self.rows = [row for _, row in found if row is not None]
        self.array_path = cache.array_path
        self._array = None
        if len(self.records) < len(records):
            print(f"[dataset] WARNING: {len(records) - len(self.records)} images are not in the crop "
                  "cache. Use --rebuild-cache if your data or paths changed.", flush=True)
        if not self.records:
            raise ValueError("No images from this split are in the crop cache. Use --rebuild-cache.")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int):
        if self._array is None:  # opened here so that each worker has its own handle
            self._array = np.load(self.array_path, mmap_mode="r")
        return to_input(self._array[self.rows[i]]), self.records[i].label
