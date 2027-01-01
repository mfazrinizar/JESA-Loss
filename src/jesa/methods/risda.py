# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""RISDA (Chen et al., AAAI 2022) for a linear classifier on fixed features.

Tail classes borrow means and covariances from the classes that they are confused with. The confusion comes from a
first cross-entropy classifier, evaluated on its training images as in the original or by five-fold cross-validation,
which is more informative when the training images are fitted almost perfectly. The paper and the released code borrow
in different ways, so the grid contains three versions:

================  ============================================================================================
``single``        one step of the released code: a tail class takes the weighted mean of all class covariances
``repeated``      the released code writes this mean back after every batch; this is the limit of many batches with a
                  constant update fraction
``paper``         Equations 2 to 7 of the paper: the own covariance plus the borrowed ones, for tail classes only
================  ============================================================================================

All versions use logit adjustment, except the original class-balanced weights, which are also in the grid.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import cached_property

import torch
from torch import Tensor

from ..heads import LinearHead, fit_head
from .base import DEFAULT_L2, Method, score_penalty


def repeated_mixing(share: Tensor, tail: Tensor, new: float = 1e-3) -> Tensor:
    """The weights after many rounds of mixing, when every round starts from the result of the last one.

    In a round, a tail class first moves by the fraction ``new`` towards its own covariance, and then takes the mean of
    all classes with the weights ``share``. Head classes keep their own covariance.
    """
    share, tail_index, head_index = share.double(), torch.where(tail)[0], torch.where(~tail)[0]
    among = share[tail_index][:, tail_index]
    system = torch.eye(len(tail_index), dtype=share.dtype, device=share.device) - (1 - new) * among
    weights = torch.eye(len(share), dtype=share.dtype, device=share.device)
    weights[tail_index] = 0
    weights[tail_index[:, None], tail_index] = torch.linalg.solve(system, new * among)
    weights[tail_index[:, None], head_index] = torch.linalg.solve(system, share[tail_index][:, head_index])
    return weights.float()


class RISDA(Method):
    own_covariance = "class_wise"
    """The covariance in the own-class term, one of :data:`jesa.methods.base.SOURCES`."""

    def grid(self) -> list[dict]:
        def settings(version: str, graph: str, alphas: tuple[float, ...], betas: tuple[float, ...],
                     weights: str = "prior") -> list[dict]:
            return [
                {"version": version, "graph": graph, "alpha": alpha, "beta": beta, "weights": weights, "l2": DEFAULT_L2}
                for alpha in alphas
                for beta in betas
            ]

        grid = []
        for version in ("single", "repeated", "paper"):
            for graph in ("cross_validation", "training"):
                grid += settings(version, graph, (0.0, 0.1, 0.25, 1.0), (0.25, 0.5, 1.0, 2.0, 4.0))
        for version in ("single", "repeated"):
            grid += settings(version, "training", (0.25, 1.0), (0.75, 2.0), "class_balanced")
        return grid

    def refine(self, settings: list[dict], tune_accuracy: list[float]) -> list[dict]:
        """Try more L2 weights at the best setting."""
        allowed = [i for i, setting in enumerate(settings) if setting["weights"] == "prior"]
        best = settings[max(allowed, key=lambda i: tune_accuracy[i])]
        return [{**best, "l2": l2} for l2 in (0.01, 0.03, 0.3)]

    @cached_property
    def _first_stage(self) -> LinearHead:
        return self._fit(DEFAULT_L2, log_prior=None)

    @cached_property
    def _graphs(self) -> dict[str, Tensor]:
        """Row-normalised confusion matrices of the first-stage classifier."""
        task, first = self.task, self._first_stage
        generator = torch.Generator("cpu").manual_seed(task.seed)
        fold = torch.zeros_like(task.labels)
        for label in range(task.num_classes):
            images = torch.where(task.labels == label)[0]
            order = torch.randperm(len(images), generator=generator).to(images.device)
            fold[images[order]] = torch.arange(len(images), device=images.device) % 5
        crossed = torch.zeros_like(task.labels)
        for k in range(5):
            rest, part = fold != k, fold == k
            head = fit_head(task.features[rest], task.labels[rest], task.num_classes, DEFAULT_L2 / task.num_images)
            crossed[part] = head.scores(task.features[part]).argmax(1)

        def graph(predictions: Tensor) -> Tensor:
            counts = task.features.new_zeros(task.num_classes, task.num_classes)
            ones = task.features.new_ones(task.num_images)
            counts = counts.index_put((task.labels, predictions), ones, accumulate=True)
            return counts / counts.sum(1, keepdim=True)

        return {"training": graph(first.scores(task.features).argmax(1)), "cross_validation": graph(crossed)}

    def _class_balanced_weights(self) -> Tensor:
        weights = (1 - 0.9999) / (1 - 0.9999**self.task.counts)
        return weights / weights.sum() * self.task.num_classes

    def _borrowing(self, version: str, graph: str) -> tuple[Tensor, Tensor]:
        """The weight of every class covariance in every penalty ``[K, K]``, and the shifts of the means ``[K, d]``."""
        task, share = self.task, self._graphs[graph]
        rank = torch.argsort(torch.argsort(-task.counts))
        tail = rank >= max(1, task.num_classes // 5)
        eye = torch.eye(task.num_classes, device=share.device)
        if version == "paper":
            others = tail[:, None] * share * (1 - eye)
            unbiased = task.counts / (task.counts - 1)
            return (others + torch.diag(tail.float())) * unbiased, others @ task.means
        if version == "repeated":
            share = repeated_mixing(share, tail)
        weights = torch.where(tail[:, None], share, eye)
        return weights, self._graphs[graph] @ task.means - task.means

    def _margin(self, version: str, graph: str, alpha: float, beta: float) -> Callable[[Tensor], Tensor]:
        task = self.task
        index = torch.arange(task.num_classes, device=task.labels.device)
        weights, shift = self._borrowing(version, graph)
        own_weight = weights.diagonal()
        # the other covariances are unbiased, so they take the weight without the factor n / (n - 1)
        other_weight = own_weight * (task.counts - 1) / task.counts if version == "paper" else own_weight

        # the weight of every image in every penalty: q[y, k] = sum_i per_image[i, y] (s_ik - s_iy)^2
        per_image = (weights / task.counts)[:, task.labels].T

        def margin(weight: Tensor) -> Tensor:
            scores = task.residuals @ weight.T
            mixed = per_image.T @ scores**2
            cross = (per_image * scores).T @ scores
            penalty = mixed + mixed[index, index][:, None] - 2 * cross
            if self.own_covariance != "class_wise":
                other = score_penalty(scores, task, self.own_covariance)
                own = score_penalty(scores, task, "class_wise")
                penalty = penalty + other_weight[:, None] * other - own_weight[:, None] * own
            moved = shift @ weight.T
            return (0.5 * beta * penalty + alpha * (moved - moved[index, index][:, None]))[task.labels]

        return margin

    def fit(self, version: str, graph: str, alpha: float, beta: float, weights: str, l2: float) -> LinearHead:
        options = {"margin": self._margin(version, graph, alpha, beta), "init": self._first_stage}
        if weights == "class_balanced":
            options |= {"log_prior": None, "class_weights": self._class_balanced_weights()}
        return self._fit(l2, **options)


class PooledRISDA(RISDA):
    """RISDA with the pooled covariance in the own-class term."""

    own_covariance = "pooled"
