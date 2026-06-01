"""Segmentation loss functions."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_coefficient(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-class dice; pred/target shape NxCxHxW."""
    pred = F.softmax(pred, dim=1)
    num_classes = pred.shape[1]
    dice = 0.0
    for c in range(1, num_classes):  # skip background
        p = pred[:, c]
        t = (target == c).float()
        inter = (p * t).sum()
        dice += (2 * inter + eps) / (p.sum() + t.sum() + eps)
    return dice / max(1, num_classes - 1)


class DiceBCELoss(nn.Module):
    def __init__(self, dice_weight: float = 0.5, bce_weight: float = 0.5) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, target.long())
        dice_loss = 1.0 - dice_coefficient(logits, target)
        return self.bce_weight * ce_loss + self.dice_weight * dice_loss
