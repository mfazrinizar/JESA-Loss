# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Semantic-augmentation penalties of a linear classifier, computed from residual scores.

A penalty is a ``K x K`` matrix ``q``. Its entry ``q[y, k]`` is the variance of the score difference between classes
``k`` and ``y`` under a covariance ``S_y``:

    q[y, k] = (w_k - w_y)^T S_y (w_k - w_y).

The losses differ only in ``S_y``. No covariance matrix is formed here: every penalty follows from the residual scores
``s_i = W r_i``, with ``r_i`` the feature of training image ``i`` minus its class mean. The cost is ``O(N K^2)`` time
and ``O(K^2)`` memory on top of the scores.

================  ============================================================================================
class-wise        ``S_y`` is the covariance of class ``y`` (ISDA)
pooled            one within-class covariance for every class (the proposed loss)
================  ============================================================================================
"""
from __future__ import annotations

import torch
from torch import Tensor


def spread(matrix: Tensor) -> Tensor:
    """``m[k, k] + m[y, y] - 2 m[y, k]`` for every pair ``(y, k)`` of a symmetric ``K x K`` matrix."""
    diagonal = matrix.diagonal()
    return diagonal[None, :] + diagonal[:, None] - 2 * matrix


def own_sums(scores: Tensor, labels: Tensor, num_classes: int) -> Tensor:
    """``D[y, k]``: the sum of ``(s_ik - s_iy)^2`` over the images ``i`` of class ``y``."""
    difference = scores - scores.gather(1, labels[:, None])
    return scores.new_zeros(num_classes, num_classes).index_add(0, labels, difference**2)


def class_wise(scores: Tensor, labels: Tensor, counts: Tensor) -> Tensor:
    """Penalty of ISDA. Each class covariance is the maximum-likelihood estimate (divisor ``n_y``)."""
    return own_sums(scores, labels, len(counts)) / counts[:, None]


def pooled(scores: Tensor, counts: Tensor) -> Tensor:
    """Penalty with one pooled within-class covariance (divisor ``N - K``)."""
    return spread(scores.T @ scores) / (counts.sum() - len(counts))


def with_covariance(weight: Tensor, covariance: Tensor) -> Tensor:
    """Penalty with one given ``d x d`` covariance for every class."""
    return spread(weight @ covariance @ weight.T)


def residuals(features: Tensor, labels: Tensor, num_classes: int) -> tuple[Tensor, Tensor]:
    """The class-centred features and the number of images per class."""
    counts = torch.bincount(labels, minlength=num_classes).to(features.dtype)
    if counts.min() < 1:
        raise ValueError("every class needs at least one training image")
    means = features.new_zeros(num_classes, features.shape[1]).index_add(0, labels, features) / counts[:, None]
    return features - means[labels], counts
