# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""A ResNet-32 trained from scratch on a long-tailed set, with one semantic-augmentation loss.

The recipe follows ISDA (Wang et al., NeurIPS 2019): the class covariances are running estimates from the features of
the mini-batches, and the strength grows linearly from zero to its final value. All losses use logit adjustment.
The class means are corrected once per epoch from the latest feature of every training image, and their shifts grow like
the strength. The network fits its training images almost perfectly, so these images carry no information about the
biases, and the biases of the training are kept.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..data.pools import ImagePool
from ..data.splits import Task, long_tailed_split
from ..evaluation import score_head
from ..heads import LinearHead
from ..means import corrected_means
from ..methods.base import own_penalty

SOURCE = {"la": None, "isda_fixed": "class_wise", "pooled_fixed": "pooled", "joint_fixed": "pooled"}
"""The covariance behind the penalty of each loss."""

SHIFTED = ("joint_fixed",)
"""The losses that also correct the class means."""


@dataclass(frozen=True)
class ScratchConfig:
    size: int = 32
    steps: int = 2500
    batch_size: int = 64
    many_class_steps: int = 6800
    many_class_batch_size: int = 128
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    warmup: float = 0.05
    strength: float = 0.5
    """The published strength of ISDA for CIFAR."""
    max_grad_norm: float = 5.0
    """The penalty is quadratic in the weights, so a rare large step can make the training diverge. Gradients exceed
    this norm on less than 1% of the steps."""


class Block(nn.Module):
    def __init__(self, width_in: int, width: int, stride: int) -> None:
        super().__init__()
        self.first = nn.Conv2d(width_in, width, 3, stride, 1, bias=False)
        self.first_norm = nn.BatchNorm2d(width)
        self.second = nn.Conv2d(width, width, 3, 1, 1, bias=False)
        self.second_norm = nn.BatchNorm2d(width)
        self.stride, self.extra = stride, width - width_in

    def forward(self, x: Tensor) -> Tensor:
        out = self.second_norm(self.second(F.relu(self.first_norm(self.first(x)))))
        shortcut = F.pad(x[:, :, :: self.stride, :: self.stride], (0, 0, 0, 0, 0, self.extra))
        return F.relu(out + shortcut)


class ResNet32(nn.Module):
    """The CIFAR network of He et al. (CVPR 2016), up to the 64 pooled features."""

    num_features = 64

    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU()]
        width_in = 16
        for width in (16, 32, 64):
            for index in range(5):
                layers.append(Block(width_in, width, 2 if index == 0 and width > 16 else 1))
                width_in = width
        self.layers = nn.Sequential(*layers)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight)

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x).mean((2, 3))


class RunningCovariances:
    """The estimator of ISDA: means and covariances of all features seen so far, one of each per class."""

    def __init__(self, num_classes: int, dimension: int, device: torch.device) -> None:
        self.counts = torch.zeros(num_classes, device=device)
        self.means = torch.zeros(num_classes, dimension, device=device)
        self.covariances = torch.zeros(num_classes, dimension, dimension, device=device)

    @torch.no_grad()
    def update(self, features: Tensor, labels: Tensor) -> None:
        new = torch.bincount(labels, minlength=len(self.counts)).to(features.dtype)
        means = torch.zeros_like(self.means).index_add_(0, labels, features) / new.clamp_min(1)[:, None]
        centred = features - means[labels]
        scatter = torch.zeros_like(self.covariances).index_add_(0, labels, centred[:, :, None] * centred[:, None])
        covariances = scatter / new.clamp_min(1)[:, None, None]
        share = new / (self.counts + new).clamp_min(1)
        gap = self.means - means
        between = (share * (1 - share))[:, None, None] * gap[:, :, None] * gap[:, None]
        self.covariances = torch.lerp(self.covariances, covariances, share[:, None, None]) + between
        self.means = torch.lerp(self.means, means, share[:, None])
        self.counts = self.counts + new

    def penalty(self, weight: Tensor, source: str) -> Tensor:
        """The ``K x K`` penalty of a classifier, see :data:`jesa.methods.base.SOURCES`."""
        return own_penalty(weight @ self.covariances @ weight.T, self.counts, source)


def crop_and_flip(images: Tensor, margin: int = 4, mirror: bool = True) -> Tensor:
    """Random shift by up to ``margin`` pixels and, with ``mirror``, horizontal flip of half the images."""
    batch, _, height, width = images.shape
    device = images.device
    padded = F.pad(images, (margin,) * 4, mode="reflect")
    top, left = torch.randint(0, 2 * margin + 1, (2, batch), device=device)
    columns = torch.arange(width, device=device).expand(batch, -1)
    flip = torch.rand(batch, device=device) < (0.5 if mirror else 0.0)
    columns = torch.where(flip[:, None], width - 1 - columns, columns) + left[:, None]
    rows = torch.arange(height, device=device) + top[:, None]
    index = torch.arange(batch, device=device)[:, None, None]
    return padded.permute(0, 2, 3, 1)[index, rows[:, :, None], columns[:, None]].permute(0, 3, 1, 2)


class ScratchRun:
    """Trains one loss on one long-tailed split. ``method`` is one of :data:`SOURCE`. Nothing is tuned."""

    def __init__(self, pool: ImagePool, method: str, seed: int, ratio: float,
                 config: ScratchConfig = ScratchConfig(), device: torch.device | str = "cuda") -> None:
        self.config, self.source, self.seed, self.device = config, SOURCE[method], seed, torch.device(device)
        self.shifted, self.mirror = method in SHIFTED, pool.spec.mirror
        self.num_classes = int(pool.labels.max()) + 1
        split = long_tailed_split(pool.labels, seed, ratio, pool.spec.held_out)
        self.images, self.labels = [], []
        for positions in (split.train, split.tune, split.report):
            images = torch.from_numpy(pool.take(positions)).permute(0, 3, 1, 2).float() / 255
            if images.shape[-1] != config.size:
                images = F.interpolate(images, (config.size, config.size), mode="bilinear", antialias=True)
            self.images.append(images.to(self.device))
            self.labels.append(torch.from_numpy(pool.labels[positions]).to(self.device))
        centre, scale = (f((0, 2, 3), keepdim=True) for f in (self.images[0].mean, self.images[0].std))
        self.images = [(images - centre) / scale for images in self.images]
        torch.manual_seed(seed)
        self.model = ResNet32().to(self.device, memory_format=torch.channels_last)
        self.head = nn.Linear(self.model.num_features, self.num_classes).to(self.device)

    def _autocast(self) -> torch.autocast:
        return torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda")

    def _features(self, images: Tensor) -> Tensor:
        with self._autocast():
            return self.model(images.contiguous(memory_format=torch.channels_last)).float()

    def _train(self) -> None:
        config, images, labels = self.config, self.images[0], self.labels[0]
        many = self.num_classes > 20
        steps = config.many_class_steps if many else config.steps
        batch_size = min(config.many_class_batch_size if many else config.batch_size, len(images))
        log_prior = (torch.bincount(labels, minlength=self.num_classes) / len(labels)).log()
        moments = RunningCovariances(self.num_classes, self.model.num_features, self.device)
        parameters = [*self.model.parameters(), *self.head.parameters()]
        optimizer = torch.optim.SGD(parameters, config.lr, config.momentum, weight_decay=config.weight_decay,
                                    nesterov=True)
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(
            1.0, (step + 1) / (config.warmup * steps)) * 0.5 * (1 + math.cos(math.pi * step / steps)))
        scaler = torch.amp.GradScaler(self.device.type, enabled=self.device.type == "cuda")
        self.model.train()
        order = torch.empty(0, dtype=torch.long, device=self.device)
        latest, seen = torch.zeros(len(images), self.model.num_features, device=self.device), 0
        shifts = torch.zeros(self.num_classes, self.model.num_features, device=self.device)
        for step in range(steps):
            if len(order) < batch_size:
                order = torch.randperm(len(images), device=self.device)
                if self.shifted and seen >= 2 * len(images):       # every image has a feature by then
                    shifts = self._shifts(latest, labels)
            chosen, order = order[:batch_size], order[batch_size:]
            features, y = self._features(crop_and_flip(images[chosen], mirror=self.mirror)), labels[chosen]
            latest[chosen], seen = features.detach(), seen + batch_size
            logits = self.head(features + step / steps * shifts[y]) + log_prior
            if self.source:
                moments.update(features.detach(), y)
                strength = config.strength * step / steps
                logits = logits + strength / 2 * moments.penalty(self.head.weight, self.source)[y]
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(parameters, config.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
        if not torch.isfinite(loss):
            raise FloatingPointError("the training loss is not finite")

    def _shifts(self, features: Tensor, labels: Tensor) -> Tensor:
        """The shift of every class, with the means of the same features as reference."""
        means = torch.stack([features[labels == label].mean(0) for label in range(self.num_classes)])
        return corrected_means(features, labels, self.num_classes, seed=self.seed) - means

    def run(self) -> dict[str, float]:
        """Train and return the scores on the reporting half."""
        self._train()
        self.model.eval()
        with torch.no_grad():
            train, tune, report = (torch.cat([self._features(part) for part in x.split(512)]) for x in self.images)
        task = Task(train, self.labels[0], tune, self.labels[1], report, self.labels[2], self.num_classes, self.seed)
        head = LinearHead(self.head.weight.detach(), self.head.bias.detach())
        scores = score_head(head, task).report
        return {"balanced_accuracy": scores.balanced_accuracy, "rarest_third": scores.rarest_third}
