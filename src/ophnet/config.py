"""Configuration loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"


def load_config(config_path: str | Path | None = None) -> DictConfig:
    """Load YAML config and resolve paths relative to project root."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    cfg = OmegaConf.load(path)
    OmegaConf.set_struct(cfg, False)
    return cfg


def resolve_path(cfg: DictConfig, key: str) -> Path:
    """Resolve a path key from config against project root."""
    value = OmegaConf.select(cfg, key)
    if value is None:
        raise KeyError(f"Missing config key: {key}")
    p = Path(str(value))
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p


def get_device(cfg: DictConfig) -> str:
    """Resolve inference device from config."""
    import torch

    device_cfg = OmegaConf.select(cfg, "inference.device", default="auto")
    if device_cfg == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return str(device_cfg)
