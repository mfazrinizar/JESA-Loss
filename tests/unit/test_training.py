# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Training networks: fine-tuning, the running estimates, the augmentation and a short run."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from jesa import penalties
from jesa.data.pools import DATASETS
from jesa.methods import METHODS
from jesa.training import ResNet32, RunningCovariances, ScratchConfig, ScratchRun, fine_tuning
from jesa.training.scratch import SOURCE, crop_and_flip


def small_pool(rng):
    """Four classes with 30 images of 8 x 8 pixels each."""
    labels = np.repeat(np.arange(4), 30)
    images = rng.normal(size=(120, 8, 8, 3)) * 20 + 60 * labels[:, None, None, None] + 20
    images = images.clip(0, 255).astype(np.uint8)
    spec = SimpleNamespace(held_out=10, mirror=True)
    return SimpleNamespace(labels=labels, spec=spec, take=lambda positions: images[positions])


def test_running_covariances_equal_those_of_all_images(task, weight):
    moments = RunningCovariances(task.num_classes, task.features.shape[1], task.features.device)
    for part in torch.randperm(task.num_images, generator=torch.Generator().manual_seed(0)).split(9):
        moments.update(task.features[part], task.labels[part])
    torch.testing.assert_close(moments.means, task.means)
    scores = task.residuals @ weight.T
    expected = {"class_wise": penalties.class_wise(scores, task.labels, task.counts),
                "pooled": penalties.pooled(scores, task.counts)}
    for source, penalty in expected.items():
        torch.testing.assert_close(moments.penalty(weight, source), penalty, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("method", ["ce", "la", "isda_fixed", "pooled_fixed", "joint_fixed"])
def test_fine_tuning_trains_every_layer(method, rng, monkeypatch):
    layers = [torch.nn.Flatten(), torch.nn.Linear(3 * 8 * 8, 6), torch.nn.Tanh(), torch.nn.Linear(6, 6)]
    network = torch.nn.Sequential(*layers)
    before = [parameter.clone() for parameter in network.parameters()]
    monkeypatch.setattr(fine_tuning, "create_backbone", lambda name: network.requires_grad_(False))
    config = fine_tuning.FineTuningConfig(epochs=2, batch_size=16, input_size=8)
    record = fine_tuning.FineTuningRun(small_pool(rng), "resnet18", method, 0, 2, config, "cpu").run()
    assert all(not torch.equal(old, new) for old, new in zip(before, network.parameters(), strict=True))
    assert set(record) == {"trained", "fitted_biases", "variance_ratio", "refitted"}
    assert method != "joint_fixed" or record["trained"] == record["fitted_biases"]


def test_cross_entropy_has_no_prior(task):
    assert not METHODS["ce"](task).log_prior.any() and METHODS["la"](task).log_prior.equal(task.log_prior)


def test_letters_and_digits_are_not_mirrored():
    images = torch.rand(8, 3, 6, 6)
    assert torch.equal(crop_and_flip(images, margin=0, mirror=False), images)
    ramp = torch.linspace(0, 1, 32).expand(16, 3, 32, 32)          # brighter to the right
    slope = fine_tuning.augment(ramp, 32, mirror=False)[:, 0, 16].diff(dim=1)[:, 8:24].mean(1)
    assert (slope > 0).all()
    assert {spec.name for spec in DATASETS.values() if not spec.mirror} == {"svhn", "emnist_letters"}


def test_crop_and_flip_keeps_the_size_and_the_rows():
    columns = torch.arange(16.0).expand(200, 1, 16, 16)
    out = crop_and_flip(columns, margin=2)
    assert out.shape == columns.shape and torch.equal(out[:, :, :1].expand_as(out), out)
    assert torch.equal(crop_and_flip(columns, margin=0).sort(3).values, columns)


def test_resnet32_has_the_published_size():
    model = ResNet32()
    assert model(torch.zeros(2, 3, 32, 32)).shape == (2, 64)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == pytest.approx(0.46e6, rel=0.02)


@pytest.mark.parametrize("method", list(SOURCE))
def test_a_short_run(method, rng):
    config = ScratchConfig(size=8, steps=12, batch_size=16, lr=0.01)
    scores = ScratchRun(small_pool(rng), method, 0, 2, config, "cpu").run()
    assert set(scores) == {"balanced_accuracy", "rarest_third"} and 0 <= scores["balanced_accuracy"] <= 100
