# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Logit adjustment (Menon et al., ICLR 2021), with a tuned weight of the prior, and on whitened features."""
from __future__ import annotations

import torch
from torch import Tensor

from ..heads import LinearHead, fit_head
from .base import L2_VALUES, CorrectedMeans, Method


class LogitAdjustment(Method):
    """Cross-entropy with the log prior added to the logits."""

    def grid(self) -> list[dict]:
        return [{"l2": l2} for l2 in (0.01, 0.03, 0.1, 0.3, 1, 3, 10)]

    def fit(self, l2: float) -> LinearHead:
        return self._fit(l2)


class CrossEntropy(LogitAdjustment):
    """Plain cross-entropy, which ignores the imbalance."""

    @property
    def log_prior(self) -> Tensor:
        return torch.zeros_like(self.task.log_prior)


class LogitAdjustmentMeans(CorrectedMeans, LogitAdjustment):
    """Logit adjustment with corrected class means."""


class ClassBalancedSoftmax(Method):
    """Class-Balanced Softmax (Zhu et al., Pattern Recognition 2027): ``beta`` times the log prior is added.

    The biases have no L2 penalty, so at convergence ``beta`` changes only the biases and not the weights.
    """

    def grid(self) -> list[dict]:
        return [{"beta": beta, "l2": l2} for beta in (0.5, 0.75, 1.0, 1.1, 1.2, 1.3, 1.5, 2.0) for l2 in L2_VALUES]

    def fit(self, beta: float, l2: float) -> LinearHead:
        return self._fit(l2, log_prior=beta * self.task.log_prior)


class WhitenedLogitAdjustment(Method):
    """Logit adjustment on features whitened with the pooled within-class covariance plus a ridge."""

    def grid(self) -> list[dict]:
        core = [(ridge, l2) for ridge in (0.03, 0.1, 0.3, 1.0) for l2 in (0.1, 1, 10)]
        extended = [(ridge, l2) for ridge in (3.0, 10.0) for l2 in (0.01, 0.03, 0.1, 1)]
        extended += [(ridge, l2) for ridge in (0.3, 1.0) for l2 in (0.01, 0.03)]
        return [{"ridge": ridge, "l2": l2} for ridge, l2 in core + extended]

    def fit(self, ridge: float, l2: float) -> LinearHead:
        task = self.task
        identity = torch.eye(len(task.covariance), device=task.features.device)
        values, vectors = torch.linalg.eigh(task.covariance + ridge * task.mean_variance * identity)
        whitening = vectors @ torch.diag(values**-0.5) @ vectors.T
        whitening = whitening / (task.features @ whitening).pow(2).sum(1).mean().sqrt()
        head = fit_head(task.features @ whitening, task.labels, task.num_classes, l2 / task.num_images,
                        log_prior=task.log_prior)
        return LinearHead(head.weight @ whitening.T, head.bias)
