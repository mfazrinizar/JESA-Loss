# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The jointly estimated means and covariance inside published losses.

The loss receives the training features after the joint correction of the class means, so every class mean that it uses
is a corrected one, and its own-class term uses the pooled covariance. All other parts and settings stay the same. The
biases are refitted on the real features, as in the proposed loss.
"""
from __future__ import annotations

from dataclasses import replace

from ..data.splits import Task
from ..heads import LinearHead, refit_biases
from ..means import corrected_means
from .icda import PooledICDA
from .metasaug import PooledMetaSAug
from .risda import PooledRISDA


class CorrectedTask:
    """Mixin: the loss is trained on the features with corrected class means."""

    def __init__(self, task: Task) -> None:
        means = corrected_means(task.features, task.labels, task.num_classes, seed=task.seed)
        self.real_features = task.features
        super().__init__(replace(task, features=task.features + (means - task.means)[task.labels]))

    def _fit(self, l2: float, **options) -> LinearHead:
        head = super()._fit(l2, **options)
        used = {key: options[key] for key in ("margin", "class_weights") if key in options}
        log_prior = options.get("log_prior", self.task.log_prior)
        return refit_biases(head, self.real_features, self.task.labels, log_prior=log_prior, **used)


class JointMetaSAug(CorrectedTask, PooledMetaSAug):
    """MetaSAug with corrected means that starts every class from the pooled covariance."""


class JointICDA(CorrectedTask, PooledICDA):
    """ICDA with corrected means and the pooled covariance in the own-class term."""


class JointRISDA(CorrectedTask, PooledRISDA):
    """RISDA with corrected means and the pooled covariance in the own-class term."""
