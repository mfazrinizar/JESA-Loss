# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""MetaSAug (Li et al., CVPR 2021) for a linear classifier on fixed features.

The class covariances start from the training images. They move along the gradient of the cross-entropy on extra
labelled images, taken through one gradient step of the classifier. After every step the classifier is fitted again.
The extra images (ten per class) come from the tuning half. The other methods receive them only in the
equal-data comparison.
"""
from __future__ import annotations

from functools import cached_property

import torch
import torch.nn.functional as F
from torch import Tensor

from ..heads import LinearHead
from .base import DEFAULT_L2, L2_VALUES, Method, extra_images


def positive_part(matrices: Tensor) -> Tensor:
    """The symmetric ``[B, d, d]`` matrices with their negative eigenvalues set to zero."""
    if not matrices.is_cuda:
        values, vectors = torch.linalg.eigh(matrices)
        return vectors * values.clamp_min(0)[:, None] @ vectors.transpose(1, 2)
    # Eigenvalues are slow on a GPU. The Newton-Schulz iteration for the matrix sign needs only matrix products.
    sign = matrices / torch.linalg.matrix_norm(matrices)[:, None, None].clamp_min(1e-30)
    for _ in range(30):
        sign = 1.5 * sign - 0.5 * (sign @ sign @ sign)
    part = (matrices + sign @ matrices) / 2
    return (part + part.transpose(1, 2)) / 2


class MetaSAug(Method):
    receives_extra_images = True
    own_covariance = "class_wise"
    """The covariance from which every class starts, one of :data:`jesa.methods.base.SOURCES`."""

    def grid(self) -> list[dict]:
        if self.task.many_classes:
            core, extended, last = (0.1, 0.3), (0.03, 1.0), []
        else:
            core, extended, last = (0.03, 0.1, 0.3), (0.01, 1.0), [(4.0, 0.03)]
        pairs = [(c, step) for steps in (core, extended) for c in (1.0, 2.0) for step in steps] + last
        pairs += [(c, step) for c in (0.25, 0.5) for step in (0.03, 0.3)]
        return [{"strength": c, "step": step, "l2": DEFAULT_L2} for c, step in pairs]

    @property
    def outer_steps(self) -> int:
        return 3 if self.task.many_classes else 8

    @cached_property
    def _covariances(self) -> Tensor:
        """The starting covariances ``[K, d, d]``."""
        task = self.task
        if self.own_covariance == "pooled":
            return task.covariance.repeat(task.num_classes, 1, 1)
        return torch.stack([part.T @ part / len(part) for part in task.residuals.split(task.sizes)])

    def _penalty(self, weight: Tensor, covariances: Tensor) -> Tensor:
        index = torch.arange(self.task.num_classes, device=weight.device)
        product = weight @ covariances
        diagonal = (product * weight[None]).sum(2)
        cross = (product * weight[:, None]).sum(2)
        return diagonal + diagonal[index, index][:, None] - 2 * cross

    def refine(self, settings: list[dict], tune_accuracy: list[float]) -> list[dict]:
        """Try the other L2 weights at the best setting."""
        best = settings[max(range(len(settings)), key=lambda i: tune_accuracy[i])]
        return [{**best, "l2": l2} for l2 in L2_VALUES if l2 != DEFAULT_L2]

    def _fit_with(self, covariances: Tensor, strength: float, l2: float, init: LinearHead) -> LinearHead:
        margin = self._per_image(lambda weight: self._penalty(weight, covariances), strength)
        return self._fit(l2, margin=margin, init=init)

    def _meta_gradient(self, head: LinearHead, covariances: Tensor, strength: float, l2: float,
                       images: Tensor) -> Tensor:
        """Gradient of the cross-entropy on the extra images with respect to the covariances."""
        task = self.task
        covariances = covariances.clone().requires_grad_()
        weight, bias = head.weight.clone().requires_grad_(), head.bias.clone().requires_grad_()
        logits = task.features @ weight.T + bias + task.log_prior
        logits = logits + 0.5 * strength * self._penalty(weight, covariances)[task.labels]
        loss = F.cross_entropy(logits, task.labels) + l2 / task.num_images / 2 * weight.pow(2).sum()
        inner = torch.autograd.grad(loss, (weight, bias), create_graph=True)
        # the classifier has converged, so its gradient step is almost zero and the outer loss is evaluated in place
        outer_logits = task.tune_features[images] @ weight.T + bias
        outer = torch.autograd.grad(F.cross_entropy(outer_logits, task.tune_labels[images]), (weight, bias))
        product = sum((a * b).sum() for a, b in zip(inner, outer, strict=True))
        gradient = -torch.autograd.grad(product, covariances)[0]
        return (gradient + gradient.transpose(1, 2)) / 2

    def fit(self, strength: float, step: float, l2: float) -> LinearHead:
        images = extra_images(self.task)
        covariances = self._covariances
        head = self._fit_with(covariances, strength, l2, self.start)
        scale = None
        for _ in range(self.outer_steps):
            gradient = self._meta_gradient(head, covariances, strength, l2, images)
            if scale is None:
                scale = step * covariances.norm() / gradient.norm()
            covariances = positive_part(covariances - scale * gradient)
            head = self._fit_with(covariances, strength, l2, head)
        return head


class PooledMetaSAug(MetaSAug):
    """MetaSAug that starts every class from the pooled covariance."""

    own_covariance = "pooled"
