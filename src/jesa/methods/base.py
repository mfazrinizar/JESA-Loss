# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The interface of the compared losses, and the moments that several of them share."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cached_property

import torch
from torch import Tensor

from .. import penalties
from ..data.splits import Task
from ..heads import LinearHead, fit_head, refit_biases
from ..means import STRENGTH, corrected_means

DEFAULT_L2 = 0.1
"""L2 weight in units of ``1 / N``."""

L2_VALUES = (0.01, 0.03, 0.1, 0.3)
"""The range of L2 weights for every loss with a semantic penalty."""

EXTRA_IMAGES = 10
"""Extra labelled images per class that MetaSAug receives for its meta step."""


class Method:
    """One loss for a linear classifier on fixed features.

    A method lists its settings with :meth:`grid`. After all of them are scored, :meth:`refine` may add settings around
    the best one. :meth:`fit` returns the classifier for one setting. Every loss except plain
    cross-entropy uses logit adjustment.
    """

    receives_extra_images = False
    """Whether the method uses the extra labelled images of :func:`extra_images` by itself."""

    def __init__(self, task: Task) -> None:
        self.task = task

    def grid(self) -> list[dict]:
        return [{}]

    def refine(self, settings: list[dict], tune_accuracy: list[float]) -> list[dict]:
        return []

    def fit(self, **setting) -> LinearHead:
        raise NotImplementedError

    def class_penalty(self, weight: Tensor) -> Tensor | None:
        """The ``K x K`` penalty used in training, for losses that have one per class."""
        return None

    @property
    def shifts(self) -> Tensor | None:
        """The shift ``[K, d]`` of the training features of every class, for losses that correct the class means."""
        return None

    @property
    def log_prior(self) -> Tensor:
        """What is added to the logits during training (logit adjustment)."""
        return self.task.log_prior

    @cached_property
    def train_features(self) -> Tensor:
        """The features on which the classifier is trained."""
        return self.task.features if self.shifts is None else self.task.features + self.shifts[self.task.labels]

    def _fit(self, l2: float, **options) -> LinearHead:
        """Fit on the training images with logit adjustment. ``l2`` is in units of ``1 / N``."""
        task = self.task
        options.setdefault("log_prior", self.log_prior)
        features = options.pop("features", self.train_features)
        return fit_head(features, task.labels, task.num_classes, l2 / task.num_images, **options)

    @cached_property
    def start(self) -> LinearHead:
        """The logit-adjusted classifier, from which the semantic-augmentation losses start."""
        return self._fit(DEFAULT_L2, features=self.task.features)

    def _per_image(self, penalty: Callable[[Tensor], Tensor], strength: float) -> Callable[[Tensor], Tensor]:
        """The training margin ``strength / 2 * q[y_i]`` of a class penalty."""
        return lambda weight: 0.5 * strength * penalty(weight)[self.task.labels]


class CorrectedMeans(Method):
    """Mixin: every training feature moves by the joint correction of its class mean (:mod:`jesa.means`).

    The weights are trained on the moved features. The biases are then refitted on the real ones, so that the prior
    condition of logit adjustment holds for the images themselves.
    """

    correction = STRENGTH
    """The part of the correction that is applied."""

    joint = True
    """Whether the classes are corrected together or each one by itself."""

    biases_on_real_features = True
    """Whether the biases are refitted on the features before the correction."""

    @cached_property
    def shifts(self) -> Tensor:
        task = self.task
        means = corrected_means(task.features, task.labels, task.num_classes, seed=task.seed,
                                strength=self.correction, joint=self.joint)
        return means - task.means

    def _fit(self, l2: float, **options) -> LinearHead:
        head = super()._fit(l2, **options)
        if "features" in options or not self.biases_on_real_features:
            return head
        used = {key: options[key] for key in ("margin", "class_weights") if key in options}
        log_prior = options.get("log_prior", self.task.log_prior)
        return refit_biases(head, self.task.features, self.task.labels, log_prior=log_prior, **used)


def class_moments(task: Task, weight: Tensor) -> Tensor:
    """``W S_j W^T`` for the covariance ``S_j`` of every class: ``[K, K, K]``, first index ``j``."""
    scores = task.by_class(task.residuals @ weight.T)
    return scores.transpose(1, 2) @ scores / task.counts[:, None, None]


SOURCES = ("class_wise", "pooled")
"""Which images define the covariance of a class in its own penalty."""


def score_penalty(scores: Tensor, task: Task, source: str) -> Tensor:
    """The ``K x K`` penalty with one of the ``SOURCES``, from residual scores."""
    if source == "pooled":
        return penalties.pooled(scores, task.counts)
    return penalties.class_wise(scores, task.labels, task.counts)


def own_penalty(moments: Tensor, counts: Tensor, source: str) -> Tensor:
    """The ``K x K`` penalty with one of the ``SOURCES``, from :func:`class_moments`."""
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}, choose from {', '.join(SOURCES)}")
    if source == "pooled":
        return penalties.spread((counts[:, None, None] * moments).sum(0)) / (counts.sum() - len(counts))
    index = torch.arange(len(counts), device=counts.device)
    diagonal = moments.diagonal(dim1=1, dim2=2)
    return diagonal + diagonal[index, index][:, None] - 2 * moments[index, index]


def add_extra_images(task: Task) -> Task:
    """The task with the extra images in the training set, which also defines the centre and scale of the features."""
    chosen = extra_images(task)
    labels = torch.cat([task.labels, task.tune_labels[chosen]])
    order = torch.argsort(labels, stable=True)
    features = torch.cat([task.features, task.tune_features[chosen]])[order]
    centre = features.mean(0)
    scale = (features - centre).pow(2).sum(1).mean().sqrt()
    train, tune, report = ((part - centre) / scale for part in (features, task.tune_features, task.report_features))
    return replace(task, features=train, labels=labels[order], tune_features=tune, report_features=report)


def without_extra_images(task: Task) -> Task:
    """The task with a tuning half that no longer contains the extra images."""
    rest = torch.ones(len(task.tune_labels), dtype=torch.bool, device=task.labels.device)
    rest[extra_images(task)] = False
    return replace(task, tune_features=task.tune_features[rest], tune_labels=task.tune_labels[rest])


def extra_images(task: Task, per_class: int = EXTRA_IMAGES) -> Tensor:
    """Positions in the tuning half of the extra labelled images."""
    generator = torch.Generator("cpu").manual_seed(task.seed)
    chosen = []
    for label in range(task.num_classes):
        images = torch.where(task.tune_labels == label)[0]
        chosen.append(images[torch.randperm(len(images), generator=generator)[:per_class].to(images.device)])
    return torch.cat(chosen)
