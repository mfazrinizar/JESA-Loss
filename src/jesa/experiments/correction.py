# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""What the correction of the class means does to rare classes: distances, errors and accuracy at several strengths."""
from __future__ import annotations

from functools import cached_property

import torch
from torch import Tensor

from .. import penalties
from ..data.splits import Task
from ..evaluation import score_head
from ..means import RIDGE, SPLITS, band_edges, contrast_basis, corrected_means, whitened_coordinates
from ..methods.semantic import JointFixed

STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)


class RareClassDistances:
    """Squared whitened distances of the rarest third of the classes from their nearest rivals.

    The means of all held-out images are the reference, and they also define the nearest rival. Their own noise is
    subtracted. The whitening uses the pooled covariance of the training images with a ridge.
    """

    def __init__(self, task: Task) -> None:
        self.task = task
        features = torch.cat([task.tune_features, task.report_features]).cpu()
        labels = torch.cat([task.tune_labels, task.report_labels]).cpu()
        centred, held_out = penalties.residuals(features, labels, task.num_classes)
        self.reference = features.new_zeros(task.num_classes, features.shape[1])
        self.reference[labels] = features - centred
        covariance, size = task.covariance.cpu(), features.shape[1]
        inverse = torch.linalg.inv(covariance + RIDGE * covariance.diagonal().mean() * torch.eye(size))
        self.root = torch.linalg.cholesky(inverse)
        # variance of one image, measured on held-out images: the training covariance would understate it
        self.noise = (inverse * (centred.T @ centred)).sum() / (len(labels) - task.num_classes)
        distances = self._squared(self.reference) - self.noise * (1 / held_out[:, None] + 1 / held_out)
        self.rare = task.rarest_third.cpu()
        others = distances + torch.diag(torch.full((task.num_classes,), torch.inf))
        self.rival = others[self.rare].argmin(1)
        self.true = distances[self.rare, self.rival].clamp_min(0)

    def _squared(self, means: Tensor) -> Tensor:
        whitened = means @ self.root
        return torch.cdist(whitened, whitened) ** 2

    @cached_property
    def expected(self) -> Tensor:
        """The expected distance between uncorrected means: the true one plus the noise of both means."""
        counts = self.task.counts.cpu()
        return self.true + self.noise * (1 / counts[self.rare] + 1 / counts[self.rival])

    def measure(self, means: Tensor) -> dict[str, float]:
        """Distance and error of the rare classes, both as means over these classes."""
        means = means.cpu()
        error = ((means - self.reference)[self.rare] @ self.root).pow(2).sum(1)
        return {"distance": self._squared(means)[self.rare, self.rival].mean().item(), "error": error.mean().item()}


def run_correction(task: Task) -> dict:
    """Fit the loss with fixed settings and corrected means of several strengths."""
    distances = RareClassDistances(task)
    known = {"true_distance": distances.true.mean().item(), "expected_distance": distances.expected.mean().item()}
    record = {}
    for strength in STRENGTHS:
        method = type("JointAtStrength", (JointFixed,), {"correction": strength})(task)
        means = corrected_means(task.features, task.labels, task.num_classes, seed=task.seed, strength=strength)
        score = score_head(method.fit(**method.grid()[0]), task).report
        record[f"strength_{strength:g}"] = {
            **known, **distances.measure(means), "balanced_accuracy": score.balanced_accuracy,
            "rarest_third": score.rarest_third,
        }
    return record


def removed_parts(task: Task, true_means: Tensor) -> tuple[Tensor, Tensor]:
    """The full shift of the class means ``[K, d]``, split into removed noise and lost class differences.

    The training means are the true means plus noise. For given training means, the correction is a linear map, so the
    shift is the sum of what the map removes from the noise and what it removes from the true means.
    """
    features, labels, counts = task.features.cpu(), task.labels.cpu(), task.counts.cpu()
    basis, root = contrast_basis(counts), counts.sqrt()[:, None]
    observed, true = (basis.T @ (root * means.cpu()) for means in (task.means, true_means))
    removed, lost = torch.zeros_like(observed), torch.zeros_like(true)
    for axes, scale, noise in whitened_coordinates(features, labels, task.num_classes, task.seed):
        for first, last in band_edges(features.shape[1]):
            part, size = axes[:, first:last], scale[first:last].sqrt()
            contrasts = observed @ part / size
            energy, directions = torch.linalg.eigh(contrasts @ contrasts.T)
            share = (noise[first:last].sum() / energy.clamp_min(1e-12)).clamp_max(1)      # removed share of a direction
            for total, rows in ((removed, contrasts), (lost, true @ part / size)):
                total -= directions * share @ directions.T @ rows * size @ part.T
    count = 2 * SPLITS
    removed, lost = (basis @ total / root / count for total in (removed, lost))
    return (removed - lost).to(task.features.device), lost.to(task.features.device)


def run_shift_parts(task: Task) -> dict:
    """Accuracy with each part of the shift alone. The means of the tuning half stand for the true means."""
    counts = torch.bincount(task.tune_labels, minlength=task.num_classes)[:, None]
    true_means = torch.zeros_like(task.means).index_add(0, task.tune_labels, task.tune_features) / counts
    noise, lost = removed_parts(task, true_means)
    record = {}
    for strength in (0.0, 0.5, 1.0):
        parts = {"both": noise + lost, "noise": noise, "lost": lost} if strength else {"none": torch.zeros_like(noise)}
        for name, shift in parts.items():
            method = type("WithShift", (JointFixed,), {"shifts": strength * shift})(task)
            score = score_head(method.fit(**method.grid()[0]), task).report
            record[f"{name}_{strength:g}"] = {"balanced_accuracy": score.balanced_accuracy,
                                              "rarest_third": score.rarest_third}
    return record
