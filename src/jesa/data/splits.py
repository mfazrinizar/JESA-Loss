# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Training sets with a chosen class profile, and two disjoint balanced held-out halves.

Every split starts from the pool of a dataset (:mod:`jesa.data.pools`), which contains no official test image. For
each class, ``held_out`` images are set aside and divided into a *tuning* half and a *reporting* half. The training
images come from the rest.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

MAX_IMAGES = 400
"""Training images of the largest class of a long-tailed set."""


@dataclass(frozen=True)
class Split:
    """Positions in the pool of the training images, the tuning half and the reporting half."""

    train: np.ndarray
    tune: np.ndarray
    report: np.ndarray


def _split(labels: np.ndarray, rng: np.random.RandomState, classes: np.ndarray, held_out: int,
           size: Callable[[int], int]) -> Split:
    train, tune, report = [], [], []
    for rank, label in enumerate(classes):
        images = rng.permutation(np.flatnonzero(labels == label))
        held = min(held_out, len(images) // 3)
        tune.append(images[: held // 2])
        report.append(images[held // 2 : held])
        train.append(images[held:][: size(rank)])
    return Split(np.concatenate(train), np.concatenate(tune), np.concatenate(report))


def long_tailed_split(labels: np.ndarray, seed: int, ratio: float, held_out: int,
                      max_images: int = MAX_IMAGES) -> Split:
    """Exponential profile from ``max_images`` down to ``max_images / ratio``. The class order is random per seed."""
    num_classes = int(labels.max()) + 1
    rng = np.random.RandomState(1000 + seed)
    order = rng.permutation(num_classes)
    return _split(labels, rng, order, held_out,
                  lambda rank: max(2, int(round(max_images * ratio ** (-rank / (num_classes - 1))))))


@dataclass(frozen=True, eq=False)
class Task:
    """Normalised features of one split. The training images are sorted by class."""

    features: Tensor
    labels: Tensor
    tune_features: Tensor
    tune_labels: Tensor
    report_features: Tensor
    report_labels: Tensor
    num_classes: int
    seed: int

    @classmethod
    def from_split(cls, features: Tensor, labels: Tensor, split: Split, seed: int) -> Task:
        """Scale every feature to unit length, then centre and rescale with the training images."""
        train = torch.from_numpy(split.train).to(labels.device)
        train = train[torch.argsort(labels[train], stable=True)]
        tune, report = (torch.from_numpy(index).to(labels.device) for index in (split.tune, split.report))
        features = F.normalize(features.float(), dim=1)
        features = features - features[train].mean(0)
        features = features / features[train].pow(2).sum(1).mean().sqrt()
        return cls(features[train], labels[train], features[tune], labels[tune], features[report], labels[report],
                   int(labels.max()) + 1, seed)

    @property
    def num_images(self) -> int:
        return len(self.labels)

    @property
    def many_classes(self) -> bool:
        """Whether the grids of the costlier methods use fewer settings."""
        return self.num_classes > 20

    @cached_property
    def counts(self) -> Tensor:
        return torch.bincount(self.labels, minlength=self.num_classes).to(self.features.dtype)

    @cached_property
    def sizes(self) -> list[int]:
        return self.counts.long().tolist()

    @cached_property
    def slots(self) -> Tensor:
        """The position of every training image within its class."""
        first = torch.searchsorted(self.labels, torch.arange(self.num_classes, device=self.labels.device))
        return torch.arange(self.num_images, device=self.labels.device) - first[self.labels]

    def by_class(self, values: Tensor) -> Tensor:
        """``[N, C]`` values as ``[K, n, C]``, with zeros where a class has less than ``n`` images."""
        blocks = values.new_zeros(self.num_classes, max(self.sizes), values.shape[1])
        return blocks.index_put((self.labels, self.slots), values)

    @cached_property
    def prior(self) -> Tensor:
        return self.counts / self.num_images

    @cached_property
    def log_prior(self) -> Tensor:
        return self.prior.log()

    @cached_property
    def means(self) -> Tensor:
        total = self.features.new_zeros(self.num_classes, self.features.shape[1])
        return total.index_add(0, self.labels, self.features) / self.counts[:, None]

    @cached_property
    def residuals(self) -> Tensor:
        return self.features - self.means[self.labels]

    @cached_property
    def covariance(self) -> Tensor:
        """The pooled within-class covariance."""
        return self.residuals.T @ self.residuals / (self.num_images - self.num_classes)

    @cached_property
    def mean_variance(self) -> Tensor:
        return self.covariance.trace() / len(self.covariance)

    @cached_property
    def rarest_third(self) -> Tensor:
        """The labels of the third of the classes with the fewest training images."""
        return torch.argsort(-self.counts)[-(self.num_classes // 3) :]
