"""Finds the iris and crops a fixed-size patch around its center.

The circle regressor architecture (a ResNet-18 with a small convolutional and
fully connected head) comes from CVRL's OpenSourceIrisRecognition:
https://github.com/CVRL/OpenSourceIrisRecognition
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

PAD_VALUE = 192  # gray level used where the crop window leaves the image

_TO_INPUT = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize(mean=[0.5], std=[0.5])]
)


class _ConvHead(nn.Module):
    def __init__(self, in_channels: int = 512, out_n: int = 6):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_n, kernel_size=1, stride=1, padding="same")

    def forward(self, x):
        return self.conv(x)


class _FCHead(nn.Module):
    def __init__(self, in_h: int = 8, in_w: int = 10, out_n: int = 6):
        super().__init__()
        self.in_h, self.in_w, self.out_n = in_h, in_w, out_n
        self.fc_list = nn.ModuleList([nn.Linear(in_h * in_w, 6) for _ in range(out_n)])
        self.act = nn.GELU()
        self.fc2 = nn.Linear(36, 6)

    def forward(self, x):
        x = x.reshape(-1, self.out_n, self.in_h, self.in_w)
        outs = [fc(x[:, i].reshape(-1, self.in_h * self.in_w)) for i, fc in enumerate(self.fc_list)]
        return self.fc2(self.act(torch.cat(outs, dim=1)))


def build_circle_model() -> nn.Module:
    model = models.resnet18(weights=None)
    model.avgpool = _ConvHead()
    model.fc = _FCHead()
    return model


def crop_around(image: np.ndarray, cx: int, cy: int, size: int) -> np.ndarray:
    """Crops a size x size patch centered on (cx, cy), padding outside the image."""
    h, w = image.shape[:2]
    half = size // 2
    out = np.full((size, size), PAD_VALUE, dtype=image.dtype)
    x1, y1 = cx - half, cy - half
    x2, y2 = cx + half, cy + half
    sx1, sy1, sx2, sy2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if sx1 < sx2 and sy1 < sy2:
        out[sy1 - y1 : sy2 - y1, sx1 - x1 : sx2 - x1] = image[sy1:sy2, sx1:sx2]
    return out


class IrisCropper:
    """Detects the iris on a 320x240 copy, then crops from the original image."""

    def __init__(self, weights: str, crop_size: int = 224, device: str = "auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.crop_size = crop_size
        state = torch.load(weights, map_location=self.device)
        self.model = build_circle_model()
        self.model.load_state_dict(state.get("model_state_dict", state))
        self.model.to(self.device).eval()

    def find_centers(self, images: Sequence[Image.Image]) -> List[Tuple[int, int]]:
        small = [im.resize((320, 240), Image.Resampling.BILINEAR) for im in images]
        batch = torch.stack([_TO_INPUT(im) for im in small]).repeat(1, 3, 1, 1).to(self.device)
        use_amp = self.device.type == "cuda"
        with torch.inference_mode(), torch.autocast(self.device.type, torch.float16, enabled=use_amp):
            out = self.model(batch).tolist()
        # outputs 0-2: pupil x, y, radius; outputs 3-5: iris x, y, radius (all relative)
        return [(int(o[3] * im.width), int(o[4] * im.height)) for im, o in zip(images, out)]

    def crop_batch(self, images: Sequence[Image.Image]) -> List[np.ndarray]:
        gray = [im.convert("L") for im in images]
        return [
            crop_around(np.array(im), cx, cy, self.crop_size)
            for im, (cx, cy) in zip(gray, self.find_centers(gray))
        ]
