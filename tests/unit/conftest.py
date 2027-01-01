# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Small synthetic tasks, so that the unit tests need no data and no GPU."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from jesa.data.splits import Task, long_tailed_split


def make_task(num_classes: int = 5, dimension: int = 12, pool: int = 90, seed: int = 0, ratio: float = 10.0) -> Task:
    generator = torch.Generator().manual_seed(seed)
    labels = torch.arange(num_classes).repeat_interleave(pool)
    means = torch.randn(num_classes, dimension, generator=generator)
    scales = 0.5 + torch.rand(num_classes, dimension, generator=generator)
    features = 3 + means[labels] + scales[labels] * torch.randn(len(labels), dimension, generator=generator)
    split = long_tailed_split(labels.numpy(), seed, ratio, held_out=60, max_images=40)
    return Task.from_split(features, labels, split, seed)


@pytest.fixture
def task() -> Task:
    return make_task()


@pytest.fixture
def weight(task: Task) -> torch.Tensor:
    return torch.randn(task.num_classes, task.features.shape[1], generator=torch.Generator().manual_seed(1))


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)
