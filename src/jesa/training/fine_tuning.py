# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Long-tailed training of every layer of a pretrained backbone.

The moments of the loss are recomputed after every epoch from the training images without random augmentation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..data.backbones import create_backbone, prepare, standardise
from ..data.pools import ImagePool
from ..data.splits import Task, long_tailed_split
from ..evaluation import score_head
from ..evaluation.metrics import confusion
from ..heads import LinearHead, refit_biases
from ..means import within_class_covariance
from ..methods import METHODS
from ..methods.base import DEFAULT_L2

BACKBONE_RATES = {"dinov2_s": 1e-5, "resnet18": 3e-4}
"""Learning rate of each backbone, chosen with logit adjustment only."""


@dataclass(frozen=True)
class FineTuningConfig:
    epochs: int = 20
    batch_size: int = 64
    head_lr: float = 0.02
    weight_decay: float = 0.05
    clip_norm: float = 1.0
    input_size: int = 112       # pixels


def augment(images: Tensor, size: int, mirror: bool = True) -> Tensor:
    """Random crop of 50% to 100% of the area and, with ``mirror``, horizontal flip of half the images in ``[0, 1]``."""
    batch, device = len(images), images.device
    side = torch.empty(batch, device=device).uniform_(0.5, 1).sqrt()
    flip = (torch.rand(batch, device=device) < 0.5).float() * 2 - 1 if mirror else 1.0
    shift = (1 - side)[:, None] * (torch.rand(batch, 2, device=device) * 2 - 1)
    theta = images.new_zeros(batch, 2, 3)
    theta[:, 0, 0], theta[:, 1, 1], theta[:, :, 2] = side * flip, side, shift
    grid = F.affine_grid(theta, (batch, 3, size, size), align_corners=False)
    return F.grid_sample(images, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


class FineTuningRun:
    """Trains one loss on one long-tailed split. ``method`` is the name of a loss without tuned settings, or ``la``."""

    def __init__(self, pool: ImagePool, backbone: str, method: str, seed: int, ratio: float,
                 config: FineTuningConfig = FineTuningConfig(), device: torch.device | str = "cuda") -> None:
        self.config, self.method, self.seed, self.device = config, method, seed, torch.device(device)
        torch.manual_seed(seed)
        self.size, self.rate = config.input_size, BACKBONE_RATES[backbone]
        self.model = create_backbone(backbone).requires_grad_(True).to(self.device)
        self.mirror = pool.spec.mirror
        split = long_tailed_split(pool.labels, seed, ratio, pool.spec.held_out)
        train = split.train[np.argsort(pool.labels[split.train], kind="stable")]
        self.images, self.labels = [], []
        for positions in (train, split.tune, split.report):
            self.images.append(torch.from_numpy(pool.take(positions)).permute(0, 3, 1, 2))
            self.labels.append(torch.from_numpy(pool.labels[positions]).to(self.device))
        self.num_classes = int(pool.labels.max()) + 1
        self._centre = self._scale = self._held_out = None

    def _autocast(self) -> torch.autocast:
        return torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda")

    @torch.no_grad()
    def _features(self, images: Tensor) -> Tensor:
        self.model.eval()
        with self._autocast():
            parts = [self.model(prepare(part.to(self.device), self.size)).float() for part in images.split(256)]
        return torch.cat([F.normalize(part, dim=1) for part in parts])

    def _normalise(self, features: Tensor) -> Tensor:
        return (features - self._centre) / self._scale

    def _task(self, held_out: bool = True) -> Task:
        """The features of the current backbone, in the scale of the frozen training features.

        ``held_out=False`` keeps the last features of the held-out images, which the training does not use.
        """
        train = self._features(self.images[0])
        if self._centre is None:
            self._centre = train.mean(0)
            self._scale = (train - self._centre).pow(2).sum(1).mean().sqrt()
        if held_out:
            self._held_out = [self._normalise(self._features(images)) for images in self.images[1:]]
        train, (tune, report) = self._normalise(train), self._held_out
        return Task(train, self.labels[0], tune, self.labels[1], report, self.labels[2], self.num_classes, self.seed)

    def _fit_head(self, task: Task) -> LinearHead:
        method = METHODS[self.method](task)
        return method.fit(l2=DEFAULT_L2)

    def run(self) -> dict:
        config, task = self.config, self._task()
        head = self._fit_head(task)
        weight, bias = head.weight.clone().requires_grad_(), head.bias.clone().requires_grad_()
        parameters = list(self.model.parameters())
        optimizer = torch.optim.AdamW([
            {"params": parameters, "lr": self.rate, "weight_decay": config.weight_decay},
            {"params": [weight, bias], "lr": config.head_lr, "weight_decay": 0},
        ])
        steps = max(1, task.num_images // config.batch_size)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, [self.rate, config.head_lr], total_steps=config.epochs * steps + 1, pct_start=0.1)
        scaler = torch.amp.GradScaler(self.device.type, enabled=self.device.type == "cuda")
        images, labels = self.images[0], self.labels[0]
        for epoch in range(config.epochs):
            if epoch > 0:
                task = self._task(held_out=False)
            method = METHODS[self.method](task)
            penalty, shifts = method.class_penalty, method.shifts
            self.model.train()
            order = torch.randperm(len(images))
            for step in range(steps):
                chosen = order[step * config.batch_size : (step + 1) * config.batch_size]
                y = labels[chosen.to(self.device)]
                with self._autocast():
                    batch = augment(images[chosen].to(self.device).float() / 255, self.size, self.mirror)
                    features = self.model(standardise(batch))
                features = self._normalise(F.normalize(features.float(), dim=1))
                if shifts is not None:
                    features = features + shifts[y]
                logits = features @ weight.T + bias + method.log_prior
                margin = penalty(weight)
                if margin is not None:
                    logits = logits + 0.5 * margin[y]
                loss = F.cross_entropy(logits, y) + DEFAULT_L2 / task.num_images / 2 * weight.pow(2).sum()
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(parameters, config.clip_norm)
                scaler.step(optimizer)
                scaler.update()
                schedule.step()
        if not torch.isfinite(loss):
            raise FloatingPointError("the training loss is not finite")
        task = self._task()
        head, method = LinearHead(weight.detach(), bias.detach()), METHODS[self.method](task)
        margin = None if method.class_penalty(head.weight) is None else (
            lambda w: 0.5 * method.class_penalty(w)[task.labels])
        fitted = refit_biases(head, task.features, task.labels, log_prior=method.log_prior, margin=margin)
        # with shifts, the biases belong to the features before the shift, so that their new fit is a part of the loss
        record = {"trained": self._scores(head if method.shifts is None else fitted, task)}
        # the same fit for every loss, to measure what it contributes
        record["fitted_biases"] = self._scores(fitted, task)
        record["variance_ratio"] = self._variance_ratio(task)
        # the whole classifier fitted once more, until convergence, on the final features
        record["refitted"] = self._scores(self._fit_head(task), task)
        return record

    @staticmethod
    def _variance_ratio(task: Task) -> float:
        """Within-class variance of the held-out images relative to the training images."""
        held_out = (torch.cat([task.tune_features, task.report_features]),
                    torch.cat([task.tune_labels, task.report_labels]))
        new, old = (within_class_covariance(features, labels, task.num_classes).diagonal().sum()
                    for features, labels in (held_out, (task.features, task.labels)))
        return round((new / old).item(), 4)

    @staticmethod
    def _scores(head: LinearHead, task: Task) -> dict[str, float]:
        report = score_head(head, task).report
        predictions = head.scores(task.report_features).argmax(1)
        recall = 100 * confusion(predictions, task.report_labels, task.num_classes).diagonal()
        return {"balanced_accuracy": report.balanced_accuracy, "rarest_third": report.rarest_third,
                "recall": [round(value, 2) for value in recall.tolist()]}
