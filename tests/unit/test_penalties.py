# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The fast penalties equal their definition ``(w_k - w_y)^T S_y (w_k - w_y)``."""
from __future__ import annotations

import pytest
import torch

from jesa import penalties
from jesa.methods.base import SOURCES, class_moments, own_penalty


def by_definition(weight, covariances):
    difference = weight[None] - weight[:, None]
    return torch.einsum("ykd,yde,yke->yk", difference, covariances, difference)


def covariances(task):
    out = []
    for label in range(task.num_classes):
        own = task.labels == label
        out.append(task.residuals[own].T @ task.residuals[own] / own.sum())
    return torch.stack(out)


def close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)


def test_class_wise(task, weight):
    fast = penalties.class_wise(task.residuals @ weight.T, task.labels, task.counts)
    close(fast, by_definition(weight, covariances(task)))


def test_pooled(task, weight):
    expected = by_definition(weight, task.covariance.expand(task.num_classes, -1, -1))
    close(penalties.pooled(task.residuals @ weight.T, task.counts), expected)
    close(penalties.with_covariance(weight, task.covariance), expected)


@pytest.mark.parametrize("source", SOURCES)
def test_penalties_from_moments(task, weight, source):
    scores = task.residuals @ weight.T
    expected = {
        "class_wise": lambda: penalties.class_wise(scores, task.labels, task.counts),
        "pooled": lambda: penalties.pooled(scores, task.counts),
    }[source]()
    close(own_penalty(class_moments(task, weight), task.counts, source), expected)


def test_unknown_source(task, weight):
    with pytest.raises(ValueError, match="unknown source"):
        own_penalty(class_moments(task, weight), task.counts, "all")


def test_empty_class_is_rejected():
    with pytest.raises(ValueError):
        penalties.residuals(torch.randn(3, 2), torch.tensor([0, 0, 2]), 3)
