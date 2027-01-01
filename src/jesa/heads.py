# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Linear classifiers on fixed features, fitted to convergence with L-BFGS."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class LinearHead:
    """A linear classifier with weights ``[K, d]`` and biases ``[K]``."""

    weight: Tensor
    bias: Tensor

    def scores(self, features: Tensor) -> Tensor:
        return features @ self.weight.T + self.bias


def fit_head(
    features: Tensor,
    labels: Tensor,
    num_classes: int,
    l2: float,
    *,
    log_prior: Tensor | None = None,
    margin: Callable[[Tensor], Tensor] | None = None,
    class_weights: Tensor | None = None,
    init: LinearHead | None = None,
    max_iter: int = 120,
) -> LinearHead:
    """Minimise the mean cross-entropy plus ``l2 / 2 * ||W||^2``.

    Args:
        log_prior: added to the logits during training (logit adjustment).
        margin: maps the weights to an ``[N, K]`` matrix that is added to the logits during training. The
            semantic-augmentation losses are defined by this term.
        class_weights: weights of the classes in the cross-entropy.
        init: starting point; zeros by default.
    """
    if init is None:
        init = LinearHead(features.new_zeros(num_classes, features.shape[1]), features.new_zeros(num_classes))
    # L-BFGS reads single numbers all the time. That is slow on a GPU, so only the loss is evaluated there.
    weight, bias = (part.detach().cpu().clone().requires_grad_() for part in (init.weight, init.bias))
    optimizer = torch.optim.LBFGS(
        [weight, bias],
        lr=1,
        max_iter=max_iter,
        history_size=10,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-6,
        tolerance_change=1e-9,
    )

    def closure() -> Tensor:
        w, b = (part.detach().to(features.device).requires_grad_() for part in (weight, bias))
        logits = features @ w.T + b
        if log_prior is not None:
            logits = logits + log_prior
        if margin is not None:
            logits = logits + margin(w)
        loss = F.cross_entropy(logits, labels, weight=class_weights) + l2 / 2 * w.pow(2).sum()
        weight.grad, bias.grad = (gradient.cpu() for gradient in torch.autograd.grad(loss, (w, b)))
        return loss.detach()

    optimizer.step(closure)
    return LinearHead(weight.detach().to(features.device), bias.detach().to(features.device))


def refit_biases(
    head: LinearHead,
    features: Tensor,
    labels: Tensor,
    *,
    log_prior: Tensor | None = None,
    margin: Callable[[Tensor], Tensor] | None = None,
    class_weights: Tensor | None = None,
    max_iter: int = 100,
) -> LinearHead:
    """Minimise the same loss on ``features`` over the biases only. The weights stay fixed.

    At the minimum, the mean predicted share of every class equals its share of the labels. The problem is convex and
    has one unknown per class, so it takes a few milliseconds.
    """
    logits = head.scores(features) - head.bias
    if log_prior is not None:
        logits = logits + log_prior
    if margin is not None:
        logits = logits + margin(head.weight)
    logits, labels = logits.cpu(), labels.cpu()
    class_weights = None if class_weights is None else class_weights.cpu()
    bias = head.bias.detach().cpu().clone().requires_grad_()
    optimizer = torch.optim.LBFGS([bias], max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> Tensor:
        optimizer.zero_grad()
        loss = F.cross_entropy(logits + bias, labels, weight=class_weights)
        loss.backward()
        return loss.detach()

    optimizer.step(closure)
    return LinearHead(head.weight, bias.detach().to(head.bias.device))
