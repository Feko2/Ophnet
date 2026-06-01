"""Dataset factory for unified loading."""

from __future__ import annotations

from pathlib import Path

from ophnet.datasets.base import BaseFundusDataset
from ophnet.datasets.drishti import DrishtiGSDataset
from ophnet.datasets.g1020 import G1020Dataset
from ophnet.datasets.refuge import RefugeDataset

DATASET_REGISTRY: dict[str, type[BaseFundusDataset]] = {
    "refuge": RefugeDataset,
    "drishti_gs": DrishtiGSDataset,
    "drishti": DrishtiGSDataset,
    "g1020": G1020Dataset,
}


def build_dataset(
    name: str,
    root: str | Path,
    split: str = "train",
    transform=None,
) -> BaseFundusDataset:
    key = name.lower().replace("-", "_")
    if key not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(DATASET_REGISTRY)}")
    cls = DATASET_REGISTRY[key]
    return cls(root=root, split=split, transform=transform)
