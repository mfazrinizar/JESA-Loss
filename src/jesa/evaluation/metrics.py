# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Balanced accuracy, and macro-F1 at the class frequencies of the training set."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ..data.splits import Task
from ..heads import LinearHead

OFFSETS = tuple(i / 10 for i in range(-20, 21))
"""Values of ``delta`` in the offset ``delta * log(prior)`` that is tuned for macro-F1."""


def confusion(predictions: Tensor, labels: Tensor, num_classes: int) -> Tensor:
    """Row-normalised confusion matrices ``[..., K, K]`` for predictions ``[..., N]``."""
    flat = predictions.reshape(-1, len(labels))
    index = labels * num_classes + flat + torch.arange(len(flat), device=labels.device)[:, None] * num_classes**2
    counts = torch.bincount(index.ravel(), minlength=len(flat) * num_classes**2).float()
    counts = counts.view(*predictions.shape[:-1], num_classes, num_classes)
    return counts / torch.bincount(labels, minlength=num_classes).clamp_min(1)[:, None]


def macro_f1(matrix: Tensor, prior: Tensor) -> Tensor:
    """Macro-F1 (in percent) when the classes occur with the probabilities ``prior``.

    The held-out halves are balanced. The confusion matrix is reweighted to the class frequencies of training.
    """
    joint = matrix * prior[:, None]
    f1 = 2 * joint.diagonal(dim1=-2, dim2=-1) / (joint.sum(-2) + prior).clamp_min(1e-12)
    return 100 * f1.mean(-1)


@dataclass(frozen=True)
class HalfScores:
    """Scores of one classifier on one held-out half, in percent."""

    balanced_accuracy: float
    rarest_third: float
    macro_f1: tuple[float, ...]
    """One value per entry of ``OFFSETS``."""


@dataclass(frozen=True)
class HeadScores:
    tune: HalfScores
    report: HalfScores


def _half(head: LinearHead, features: Tensor, labels: Tensor, task: Task) -> HalfScores:
    scores = head.scores(features)
    recall = confusion(scores.argmax(1), labels, task.num_classes).diagonal()
    shifted = torch.stack([(scores + offset * task.log_prior).argmax(1) for offset in OFFSETS])
    f1 = macro_f1(confusion(shifted, labels, task.num_classes), task.prior)
    return HalfScores(100 * recall.mean().item(), 100 * recall[task.rarest_third].mean().item(), tuple(f1.tolist()))


def score_head(head: LinearHead, task: Task) -> HeadScores:
    """Score a classifier on both held-out halves."""
    return HeadScores(
        _half(head, task.tune_features, task.tune_labels, task),
        _half(head, task.report_features, task.report_labels, task),
    )


def select(settings: list[dict], scores: list[HeadScores]) -> dict:
    """Choose settings on the tuning half and return the scores on the reporting half.

    Balanced accuracy and macro-F1 are tuned separately. For macro-F1, the offset is chosen with the setting.
    """
    best = max(range(len(scores)), key=lambda i: scores[i].tune.balanced_accuracy)
    pairs = [(i, j) for i in range(len(scores)) for j in range(len(OFFSETS))]
    best_f1, offset = max(pairs, key=lambda pair: scores[pair[0]].tune.macro_f1[pair[1]])
    return {
        "balanced_accuracy": scores[best].report.balanced_accuracy,
        "rarest_third": scores[best].report.rarest_third,
        "macro_f1": scores[best_f1].report.macro_f1[offset],
        "setting": settings[best],
        "setting_f1": {**settings[best_f1], "offset": OFFSETS[offset]},
        "settings_tried": len(settings),
    }
