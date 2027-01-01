# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""ICDA (Zhou et al., Pattern Recognition 2026), the variant with direct quantification, for a linear classifier.

Every image borrows the covariances and means of the classes that it resembles. The weights depend on the cosine
between the image and the classifier, so fitting alternates between the two.
"""
from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor

from ..heads import LinearHead
from .base import DEFAULT_L2, L2_VALUES, Method, class_moments, own_penalty

ROUNDS = 3


class ICDA(Method):
    own_covariance = "class_wise"
    """The covariance in the own-class term, one of :data:`jesa.methods.base.SOURCES`."""

    def grid(self) -> list[dict]:
        return [{"strength": c, "l2": DEFAULT_L2} for c in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)]

    def refine(self, settings: list[dict], tune_accuracy: list[float]) -> list[dict]:
        """Try the other L2 weights at the two best strengths."""
        order = sorted(range(len(settings)), key=lambda i: -tune_accuracy[i])[:2]
        return [{**settings[i], "l2": l2} for i in order for l2 in L2_VALUES if l2 != DEFAULT_L2]

    def fit(self, strength: float, l2: float) -> LinearHead:
        task, head = self.task, self.start
        labels, num_classes = task.labels, task.num_classes
        is_label = F.one_hot(labels, num_classes).bool()
        for _ in range(ROUNDS):
            cosine = F.normalize(task.features, dim=1) @ F.normalize(head.weight, dim=1).T
            share = (cosine.clamp_min(0) / (num_classes - 1)).masked_fill(is_label, 0)
            hardness = (1 - cosine.gather(1, labels[:, None])) / 2

            def margin(weight: Tensor, share: Tensor = share, hardness: Tensor = hardness) -> Tensor:
                moments = class_moments(task, weight)
                diagonal = moments.diagonal(dim1=1, dim2=2)
                own = own_penalty(moments, task.counts, self.own_covariance)[labels]
                cross = (task.by_class(share) @ moments.permute(2, 0, 1))[labels, task.slots]
                borrowed = share @ diagonal + (share * diagonal.T[labels]).sum(1, keepdim=True) - 2 * cross
                class_scores = weight @ task.means.T
                shift = share * (class_scores.diagonal()[None] - class_scores[labels])
                return strength / 2 * (own + borrowed) + strength * shift + 0.1 * hardness * ~is_label

            head = self._fit(l2, margin=margin, init=head)
        return head


class PooledICDA(ICDA):
    """ICDA with the pooled covariance in the own-class term."""

    own_covariance = "pooled"
