# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The implicit feature augmentation of EIFA-KD (Deng et al., Pattern Recognition 2026) for a linear classifier.

EIFA-KD trains a network with three branches. This is its loss for the classifier, Equations 12 and 13, without the
synthesised features and the distillation, which need the network. The classes that are most often predicted by mistake
are the *support classes*. An image of a support class is augmented with the feature variances of its own class. Any
other image takes the mean variances of the support classes whose classifier weights are most similar to its feature.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import cached_property

import torch
import torch.nn.functional as F
from torch import Tensor

from ..heads import LinearHead, fit_head
from .base import DEFAULT_L2, L2_VALUES, Method

ROUNDS = 3
"""Alternations between the choice of support classes for every image and the classifier."""

WRONG_CLASSES = 3
"""The number of wrong classes that a misclassified image adds to the count of mistakes."""

PUBLISHED_STRENGTH = 0.7
"""The strength in Table 2 of the paper, which is used with the class strengths as published."""


class ImplicitFeatureAugmentation(Method):
    def grid(self) -> list[dict]:
        strengths = [(PUBLISHED_STRENGTH, False)] + [(value, True) for value in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)]
        return [
            {"alpha": alpha, "support": support, "borrowed": borrowed, "strength": strength, "scaled": scaled,
             "l2": DEFAULT_L2}
            for alpha in (0.5, 0.9999)    # the values in Table 2 and in Equation 12 of the paper
            for support in (0.25, 0.5)
            for borrowed in (1, 3)
            for strength, scaled in strengths
        ]

    def refine(self, settings: list[dict], tune_accuracy: list[float]) -> list[dict]:
        """Try the other L2 weights at the best setting."""
        best = settings[max(range(len(settings)), key=lambda i: tune_accuracy[i])]
        return [{**best, "l2": l2} for l2 in L2_VALUES if l2 != DEFAULT_L2]

    @cached_property
    def variances(self) -> Tensor:
        """The variance of every feature dimension in every class ``[K, d]``."""
        task = self.task
        total = torch.zeros_like(task.means).index_add(0, task.labels, task.residuals**2)
        return total / task.counts[:, None]

    @cached_property
    def mistakes(self) -> Tensor:
        """How often every class is among the first wrong classes of a misclassified image, in five-fold predictions."""
        task = self.task
        generator = torch.Generator("cpu").manual_seed(task.seed)
        order = torch.randperm(task.num_images, generator=generator).to(task.labels.device)
        order = order[torch.argsort(task.labels[order], stable=True)]
        fold = torch.empty_like(order)
        fold[order] = task.slots % 5
        scores = torch.zeros_like(task.features[:, :1]).repeat(1, task.num_classes)
        for k in range(5):
            rest, part = fold != k, fold == k
            head = fit_head(task.features[rest], task.labels[rest], task.num_classes, DEFAULT_L2 / task.num_images,
                            log_prior=task.log_prior)
            scores[part] = head.scores(task.features[part])
        wrong = scores.argmax(1) != task.labels
        others = scores[wrong].scatter(1, task.labels[wrong][:, None], -torch.inf)
        first = others.topk(min(WRONG_CLASSES, task.num_classes - 1), dim=1).indices
        return torch.bincount(first.flatten(), minlength=task.num_classes)

    def support_classes(self, share: float) -> Tensor:
        """The given share of the classes, those with the most mistakes. Ties are broken at random."""
        order = torch.randperm(self.task.num_classes, generator=torch.Generator("cpu").manual_seed(self.task.seed))
        order = order.to(self.mistakes.device)
        order = order[torch.argsort(self.mistakes[order], descending=True, stable=True)]
        return order[:max(1, round(share * self.task.num_classes))]

    def class_strength(self, alpha: float, scaled: bool = True) -> Tensor:
        """``(1 - alpha^n) / (1 - alpha)`` for every class, divided by its mean if ``scaled``."""
        strength = (1 - alpha ** self.task.counts.double()) / (1 - alpha)
        return (strength / strength.mean() if scaled else strength).to(self.task.features.dtype)

    def choose(self, head: LinearHead, support: Tensor, borrowed: int) -> Tensor:
        """The positions in ``support`` of the classes whose variances every image uses ``[N, borrowed]``."""
        task = self.task
        similarity = F.normalize(task.features, dim=1) @ F.normalize(head.weight[support], dim=1).T
        chosen = similarity.topk(min(borrowed, len(support)), dim=1).indices
        own = task.labels[:, None] == support
        return torch.where(own.any(1, keepdim=True), own.to(torch.uint8).argmax(1, keepdim=True), chosen)

    def margin(self, support: Tensor, chosen: Tensor, strength: Tensor) -> Callable[[Tensor], Tensor]:
        labels, variances = self.task.labels, self.variances[support]
        scale = 0.5 * strength[labels][:, None]

        def margin(weight: Tensor) -> Tensor:
            product = (weight * variances[:, None]) @ weight.T
            diagonal = product.diagonal(dim1=1, dim2=2)
            penalty = diagonal[:, None, :] + diagonal[:, :, None] - 2 * product
            return scale * penalty[chosen, labels[:, None]].mean(1)

        return margin

    def fit(self, alpha: float, support: float, borrowed: int, strength: float, scaled: bool, l2: float) -> LinearHead:
        classes, strengths = self.support_classes(support), strength * self.class_strength(alpha, scaled)
        head = self.start
        for _ in range(ROUNDS):
            chosen = self.choose(head, classes, borrowed)
            head = self._fit(l2, margin=self.margin(classes, chosen, strengths), init=head)
        return head
