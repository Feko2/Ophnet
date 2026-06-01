"""Learning rate schedulers."""

from __future__ import annotations

import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR


def build_scheduler(optimizer: optim.Optimizer, epochs: int) -> CosineAnnealingLR:
    return CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
