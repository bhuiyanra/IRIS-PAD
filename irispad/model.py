"""The PAD classifier, its losses, and checkpoint helpers."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def build_classifier() -> nn.Module:
    """ResNet-18 trained from scratch. Output 0 = live, output 1 = non-live."""
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


class FocalLoss(nn.Module):
    def __init__(self, class_weights: torch.Tensor, gamma: float = 2.0):
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.gamma = gamma

    def forward(self, logits, targets):
        log_pt = F.log_softmax(logits, dim=1).gather(1, targets.unsqueeze(1)).squeeze(1)
        weight = (1 - log_pt.exp()) ** self.gamma * self.class_weights[targets]
        return (-weight * log_pt).mean()


def save_checkpoint(model: nn.Module, path) -> None:
    torch.save(getattr(model, "module", model).state_dict(), path)


def load_checkpoint(path, device) -> nn.Module:
    model = build_classifier()
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()
