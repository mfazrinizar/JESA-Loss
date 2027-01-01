# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Mean correction for all classes together.

The mean of a class with ``n`` training images carries noise with the covariance ``S / n``. With few images and many
features this noise is larger than the differences between the classes, and it makes a tail class look farther from all
other classes than it is. One class alone does not show which part of its mean is noise. All classes together do:
directions in which several classes differ stand out from the noise, whose size is known from the class sizes.

:func:`corrected_means` applies the matrix version of James-Stein shrinkage (Efron and Morris, 1972) to the contrasts
between the class means, in the whitened space of the within-class covariance and separately for bands of its
eigenvectors. Together with the noise, the full correction removes real differences between the classes. Half of it is
used, which keeps at least half of every difference.
"""
from __future__ import annotations

from collections.abc import Iterator
from itertools import pairwise

import torch
from torch import Tensor

STRENGTH = 0.5
"""The part of the correction that is applied."""

BANDS = (24, 6, 2, 1)
"""The bands of eigenvectors end at ``d / 24``, ``d / 6``, ``d / 2`` and ``d`` for ``d`` features."""

RIDGE = 0.1
"""Added to the covariance before whitening, in units of its mean variance."""

SPLITS = 8
"""The correction is averaged over this number of random splits, so it depends little on a single one."""


def contrast_basis(counts: Tensor) -> Tensor:
    """Orthonormal ``[K, K - 1]`` basis of the contrasts between classes, orthogonal to ``sqrt(n)``."""
    root = counts.sqrt()
    root = root / root.norm()
    return torch.linalg.svd(torch.eye(len(root), dtype=root.dtype) - root[:, None] * root)[0][:, :-1]


def shrink(contrasts: Tensor, noise: Tensor | float) -> Tensor:
    """``[I - noise * (Z Z^T)^-1]_+ Z``: removes directions in class space whose energy does not exceed the noise."""
    energy, directions = torch.linalg.eigh(contrasts @ contrasts.T)
    kept = (energy - noise).clamp_min(0) / energy.clamp_min(1e-12)
    return directions * kept @ directions.T @ contrasts


def shrink_each(rows: Tensor, noise: Tensor) -> Tensor:
    """``(1 - noise_k / |x_k|^2)_+ x_k`` for every row: James-Stein shrinkage of each class by itself."""
    energy = rows.pow(2).sum(1)
    return rows * ((energy - noise).clamp_min(0) / energy.clamp_min(1e-12))[:, None]


def random_halves(labels: Tensor, num_classes: int, seed: int) -> Tensor:
    """Split every class at random into two halves, marked 0 and 1. The larger half of an odd class is random."""
    generator = torch.Generator().manual_seed(seed)
    halves = torch.zeros(len(labels), dtype=torch.long)
    for label in range(num_classes):
        images = torch.where(labels == label)[0]
        size = (len(images) + int(torch.randint(2, (), generator=generator))) // 2
        halves[images[torch.randperm(len(images), generator=generator)[:size]]] = 1
    return halves


def within_class_covariance(features: Tensor, labels: Tensor, num_classes: int) -> Tensor:
    """The unbiased pooled covariance. Classes without images are skipped."""
    counts = torch.bincount(labels, minlength=num_classes).to(features.dtype)
    means = features.new_zeros(num_classes, features.shape[1]).index_add(0, labels, features)
    residuals = features - (means / counts.clamp_min(1)[:, None])[labels]
    return residuals.T @ residuals / (len(labels) - (counts > 0).sum())


def whitened_coordinates(
    features: Tensor, labels: Tensor, num_classes: int, seed: int = 0, splits: int = SPLITS,
) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
    """Axes ``[d, d]``, their variances ``[d]`` and the noise in units of these variances, for both roles of the halves
    of every random split. One half defines the coordinates and the other half the noise."""
    size = features.shape[1]
    ridge = RIDGE * within_class_covariance(features, labels, num_classes).diagonal().mean()
    for split in range(splits):
        halves = random_halves(labels, num_classes, 1000 * seed + split)
        covariances = [within_class_covariance(features[halves == half], labels[halves == half], num_classes)
                       for half in (0, 1)]
        for whitening, other in (covariances, covariances[::-1]):
            scale, axes = torch.linalg.eigh(whitening + ridge * torch.eye(size, dtype=features.dtype))
            scale, axes = scale.flip(0), axes.flip(1)
            yield axes, scale, (axes * (other @ axes)).sum(0) / scale


def band_edges(size: int) -> list[tuple[int, int]]:
    """First and last coordinate of every band."""
    return list(pairwise(sorted({0, *(size // part for part in BANDS)})))


def corrected_means(
    features: Tensor, labels: Tensor, num_classes: int, seed: int = 0, strength: float = STRENGTH,
    splits: int = SPLITS, joint: bool = True,
) -> Tensor:
    """The class means ``[K, d]`` after the mean correction, computed from the training images only.

    One half of the images defines the whitened coordinates and the other half the noise variance in them, so the noise
    is not underestimated. The result is the average over both roles and over several random splits. The mean of all
    images does not change.

    Args:
        features: training features ``[N, d]``.
        labels: their classes; every class needs at least one image.
        seed: seed of the random splits into halves.
        strength: 0 returns the plain means, 1 the full shrinkage.
        splits: number of random splits.
        joint: False shrinks the mean of every class by itself with one factor per band, for comparison.
    """
    device = features.device
    features, labels = features.detach().cpu(), labels.cpu()        # small eigenvalue problems are faster there
    counts = torch.bincount(labels, minlength=num_classes).to(features.dtype)
    means = features.new_zeros(num_classes, features.shape[1]).index_add(0, labels, features) / counts[:, None]
    centre = (counts[:, None] * means).sum(0) / counts.sum()
    root = counts.sqrt()[:, None]
    if joint:       # contrasts between the classes; every row has the within-class covariance as noise
        basis, share = contrast_basis(counts), None
        rows = basis.T @ (root * means)
    else:           # deviations of the classes from the centre
        basis, share = torch.eye(num_classes, dtype=features.dtype), 1 - counts / counts.sum()
        rows = root * (means - centre)

    clean = torch.zeros_like(rows)
    for axes, scale, noise in whitened_coordinates(features, labels, num_classes, seed, splits):
        coordinates = rows @ axes / scale.sqrt()
        bands = [shrink(coordinates[:, a:b], noise[a:b].sum()) if joint
                 else shrink_each(coordinates[:, a:b], noise[a:b].sum() * share)
                 for a, b in band_edges(features.shape[1])]
        clean += (torch.cat(bands, 1) * scale.sqrt()) @ axes.T / (2 * splits)
    full = centre + basis @ clean / root
    return (means + strength * (full - means)).to(device)
