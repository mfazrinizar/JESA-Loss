# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The proposed loss, class-wise ISDA (Wang et al., NeurIPS 2019) and the ablations.

All of them add ``strength / 2 * q[y, k]`` to the logit of class ``k``. They differ in the covariance behind the
penalty ``q`` (:mod:`jesa.penalties`) and in the class means (:mod:`jesa.means`).
"""
from __future__ import annotations

import torch
from torch import Tensor

from .. import penalties
from ..heads import LinearHead
from .base import DEFAULT_L2, L2_VALUES, CorrectedMeans, Method


class SemanticAugmentation(Method):
    """Base class: one penalty per class, tuned strength and L2 weight."""

    def grid(self) -> list[dict]:
        return [{"strength": c, "l2": l2} for c in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0) for l2 in L2_VALUES]

    def fit(self, strength: float = 1.0, l2: float = DEFAULT_L2) -> LinearHead:
        return self._fit(l2, margin=self._per_image(self.class_penalty, strength), init=self.start)

    def _scores(self, weight: Tensor) -> Tensor:
        return self.task.residuals @ weight.T


class ClassWise(SemanticAugmentation):
    """ISDA: the penalty of a class uses the covariance of the same class."""

    def class_penalty(self, weight: Tensor) -> Tensor:
        return penalties.class_wise(self._scores(weight), self.task.labels, self.task.counts)


class Pooled(SemanticAugmentation):
    """One pooled within-class covariance for every class."""

    def class_penalty(self, weight: Tensor) -> Tensor:
        return penalties.with_covariance(weight, self.task.covariance)


class Identity(Pooled):
    """The identity matrix, scaled to the mean variance of the pooled covariance."""

    def class_penalty(self, weight: Tensor) -> Tensor:
        return self.task.mean_variance * penalties.spread(weight @ weight.T)


class Diagonal(Pooled):
    """The diagonal of the pooled covariance."""

    def class_penalty(self, weight: Tensor) -> Tensor:
        return penalties.with_covariance(weight, torch.diag(self.task.covariance.diagonal()))


class _Fixed:
    """Nothing is tuned: strength 1 and the default L2 weight."""

    def grid(self) -> list[dict]:
        return [{"strength": 1.0, "l2": DEFAULT_L2}]


class ClassWiseFixed(_Fixed, ClassWise):
    """ISDA with strength 1."""


class PooledFixed(_Fixed, Pooled):
    """The pooled covariance with strength 1."""


class Joint(CorrectedMeans, Pooled):
    """The proposed loss: the class means and one shared covariance are estimated jointly from all classes."""


class JointFixed(_Fixed, Joint):
    """The proposed loss with strength 1."""


class JointFull(Joint):
    """The proposed loss with the full correction of the means."""

    correction = 1.0


class JointShiftedBiases(Joint):
    """The proposed loss with biases from the corrected features."""

    biases_on_real_features = False


class SeparateMeans(Joint):
    """The mean of every class is shrunk by itself (James-Stein) in place of the joint correction."""

    joint = False


class ClassWiseMeans(CorrectedMeans, ClassWise):
    """ISDA with corrected class means."""
