# src/utils/common.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def to_device(batch, device: torch.device):
    """Chuyển tuple (x, y) hoặc dict sang device."""
    if isinstance(batch, (list, tuple)):
        return tuple(to_device(b, device) for b in batch)
    if isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    return batch


def seed_worker(worker_id: int):
    """Cho DataLoader worker – giữ reproducibility."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
