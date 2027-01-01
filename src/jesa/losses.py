# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The loss as a module, for training with mini-batches."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .heads import LinearHead, refit_biases
from .means import STRENGTH, corrected_means
from .penalties import residuals, with_covariance


class JESALoss(nn.Module):
    """The JESA loss: logit-adjusted cross-entropy with a jointly estimated semantic augmentation.

    For a feature ``h`` with label ``y`` and a linear classifier ``(W, b)``, the logit of class ``k`` is

        w_k^T (h + m_y) + b_k + log(n_k / N) + strength / 2 * (w_k - w_y)^T S (w_k - w_y).

    ``S`` is the pooled within-class covariance, and ``m_y`` moves the mean of class ``y`` to its jointly corrected
    value (:mod:`jesa.means`). All of these terms belong to the training loss only: predict with
    ``argmax_k w_k^T h + b_k``.

    The estimates come from :meth:`update`. Call it with the features of the whole training set, without random
    augmentation, before training and again whenever the backbone has changed. After training, :meth:`biases` fits the
    biases again on the features themselves::

        criterion = JESALoss(num_classes=10)
        criterion.update(features, labels)
        for h, y in loader:
            loss = criterion(h, classifier.weight, classifier.bias, y)
        classifier.bias.data = criterion.biases(features, classifier.weight, classifier.bias, labels)

    The features given to :meth:`update` and to the loss must have the same normalisation.

    Args:
        num_classes: number of classes ``K``.
        strength: strength ``c`` of the augmentation. The experiments use 1 unless it is tuned.
        correction: part of the correction of the means that is applied; 0 keeps the training means.
        logit_adjustment: add the log prior to the logits. Switch it off for balanced data or another prior.
        seed: seed of the random splits behind the correction.
    """

    def __init__(self, num_classes: int, strength: float = 1.0, correction: float = STRENGTH,
                 logit_adjustment: bool = True, seed: int = 0) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.strength = strength
        self.correction = correction
        self.logit_adjustment = logit_adjustment
        self.seed = seed
        for name in ("covariance", "shifts", "log_prior"):
            self.register_buffer(name, None, persistent=False)

    @torch.no_grad()
    def update(self, features: Tensor, labels: Tensor) -> None:
        """Estimate the covariance ``[d, d]`` and the shifts ``[K, d]`` from the training features ``[N, d]``."""
        features = features.detach()
        centred, counts = residuals(features, labels, self.num_classes)
        self.covariance = centred.T @ centred / (len(labels) - self.num_classes)
        means = features.new_zeros(self.num_classes, features.shape[1]).index_add(0, labels, features)
        corrected = corrected_means(features, labels, self.num_classes, seed=self.seed, strength=self.correction)
        self.shifts = corrected - means / counts[:, None]
        self.log_prior = (counts / counts.sum()).log()

    def penalty(self, weight: Tensor) -> Tensor:
        """The ``K x K`` penalties of the classifier ``weight`` ``[K, d]``."""
        if self.covariance is None:
            raise RuntimeError("call update(features, labels) before the first use of the loss")
        return with_covariance(weight, self.covariance)

    def forward(self, features: Tensor, weight: Tensor, bias: Tensor | None, labels: Tensor) -> Tensor:
        margin = self.strength / 2 * self.penalty(weight)[labels]
        logits = F.linear(features + self.shifts[labels], weight, bias) + margin
        if self.logit_adjustment:
            logits = logits + self.log_prior
        return F.cross_entropy(logits, labels)

    @torch.no_grad()
    def biases(self, features: Tensor, weight: Tensor, bias: Tensor, labels: Tensor) -> Tensor:
        """The biases ``[K]`` that minimise the loss on the features before the shift, for fixed weights.

        Use it if the classifier does not fit the training images perfectly. Otherwise these images carry no
        information about the biases.
        """
        margin = self.strength / 2 * self.penalty(weight)[labels]
        with torch.enable_grad():
            head = refit_biases(LinearHead(weight.detach(), bias.detach()), features.detach(), labels,
                                log_prior=self.log_prior if self.logit_adjustment else None, margin=lambda _: margin)
        return head.bias

    def extra_repr(self) -> str:
        return (f"num_classes={self.num_classes}, strength={self.strength}, correction={self.correction}, "
                f"logit_adjustment={self.logit_adjustment}")
