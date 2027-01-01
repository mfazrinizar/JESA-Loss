# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Extraction and storage of frozen features."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .backbones import BACKBONES, create_backbone, prepare
from .pools import DATASETS, ImagePool
from .splits import Task, long_tailed_split


def feature_path(root: str | Path, dataset: str, backbone: str) -> Path:
    return Path(root) / f"{dataset}_{backbone}.npz"


@torch.no_grad()
def extract_features(pool: ImagePool, backbone: str, device: torch.device | str, batch_size: int = 256) -> np.ndarray:
    """The features ``[N, d]`` of every image of a pool, computed in half precision on a GPU."""
    device = torch.device(device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = create_backbone(backbone).eval().to(device, dtype)
    features = []
    for batch in pool.batches(batch_size):
        images = torch.from_numpy(batch).to(device).permute(0, 3, 1, 2)
        size = BACKBONES[backbone].input_size(images.shape[-1])
        features.append(model(prepare(images, size).to(dtype)).float().cpu().numpy())
    return np.concatenate(features)


def save_features(root: str | Path, dataset: str, backbone: str, features: np.ndarray, labels: np.ndarray) -> Path:
    path = feature_path(root, dataset, backbone)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, features=features, labels=labels)
    return path


class FeatureStore:
    """Reads feature files and builds tasks. The last file stays in memory, because runs often share it."""

    def __init__(self, root: str | Path, device: torch.device | str = "cpu") -> None:
        self.root = Path(root)
        self.device = torch.device(device)
        self._key: tuple[str, str] | None = None
        self._data: tuple[torch.Tensor, np.ndarray] | None = None

    def load(self, dataset: str, backbone: str) -> tuple[torch.Tensor, np.ndarray]:
        if self._key != (dataset, backbone):
            path = feature_path(self.root, dataset, backbone)
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing: run jesa-features {dataset} --backbones {backbone}")
            with np.load(path) as file:
                self._data = torch.from_numpy(file["features"]).float().to(self.device), file["labels"].astype(int)
            self._key = (dataset, backbone)
        return self._data

    def long_tailed(self, dataset: str, backbone: str, seed: int, ratio: float) -> Task:
        features, labels = self.load(dataset, backbone)
        split = long_tailed_split(labels, seed, ratio, DATASETS[dataset].held_out)
        return Task.from_split(features, torch.from_numpy(labels).to(self.device), split, seed)
