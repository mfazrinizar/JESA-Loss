# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The joint correction of the class means."""
from __future__ import annotations

import pytest
import torch
from conftest import make_task

from jesa.experiments.correction import removed_parts, run_correction
from jesa.means import contrast_basis, corrected_means, random_halves, shrink
from jesa.methods import METHODS


def test_contrasts_are_orthonormal_and_ignore_a_common_shift(task):
    basis = contrast_basis(task.counts)
    torch.testing.assert_close(basis.T @ basis, torch.eye(task.num_classes - 1), atol=1e-5, rtol=0)
    assert (basis.T @ task.counts.sqrt()).abs().max() < 1e-4


def test_shrinkage_removes_the_noise_energy():
    contrasts = torch.randn(4, 30, generator=torch.Generator().manual_seed(0))
    energy = torch.linalg.eigvalsh(contrasts @ contrasts.T)
    noise = float(energy[1:3].mean())
    result = torch.linalg.svdvals(shrink(contrasts, noise)).flip(0)
    torch.testing.assert_close(result, (energy - noise).clamp_min(0) / energy.sqrt(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(shrink(contrasts, 0.0), contrasts, atol=1e-4, rtol=1e-4)


def test_halves_split_every_class(task):
    halves = random_halves(task.labels, task.num_classes, seed=3)
    second = torch.bincount(task.labels[halves == 1], minlength=task.num_classes)
    assert ((task.counts - 2 * second).abs() <= 1).all()
    assert torch.equal(halves, random_halves(task.labels, task.num_classes, seed=3))


def test_strength_and_centre(task):
    options = dict(features=task.features, labels=task.labels, num_classes=task.num_classes)
    torch.testing.assert_close(corrected_means(**options, strength=0), task.means)
    half, full = (corrected_means(**options, strength=value) for value in (0.5, 1))
    torch.testing.assert_close(half, (task.means + full) / 2, atol=1e-5, rtol=1e-5)
    centre = (task.counts[:, None] * task.means).sum(0)
    torch.testing.assert_close((task.counts[:, None] * full).sum(0), centre, atol=1e-3, rtol=1e-4)


def test_correction_does_not_depend_on_the_origin(task):
    options = dict(labels=task.labels, num_classes=task.num_classes)
    moved = corrected_means(task.features + 2, **options)
    torch.testing.assert_close(moved - 2, corrected_means(task.features, **options), atol=1e-3, rtol=1e-3)


def test_correction_reduces_the_error_of_rare_classes():
    """Classes that differ in two of 60 directions: the corrected means are closer to the true ones."""
    generator, plain, corrected = torch.Generator().manual_seed(0), 0.0, 0.0
    labels = torch.repeat_interleave(torch.arange(6), torch.tensor([120, 60, 30, 12, 6, 4]))
    for seed in range(5):
        truth = torch.zeros(6, 60)
        truth[:, :2] = 3 * torch.randn(6, 2, generator=generator)
        features = truth[labels] + torch.randn(len(labels), 60, generator=generator)
        means = torch.stack([features[labels == label].mean(0) for label in range(6)])
        plain += (means - truth)[3:].norm() / 5
        corrected += (corrected_means(features, labels, 6, seed=seed, strength=1) - truth)[3:].norm() / 5
    assert corrected < 0.7 * plain


def test_only_the_training_features_differ(task):
    plain, corrected = METHODS["pooled"](task), METHODS["joint"](task)
    assert plain.grid() == corrected.grid()
    assert torch.equal(plain.train_features, task.features)
    shift = corrected.train_features - task.features
    for label in range(task.num_classes):
        rows = shift[task.labels == label]
        torch.testing.assert_close(rows, rows[:1].expand_as(rows), atol=1e-5, rtol=1e-4)
    assert shift.abs().max() > 1e-3


def test_many_classes_and_few_features():
    task = make_task(num_classes=25, dimension=8)
    means = corrected_means(task.features, task.labels, task.num_classes)
    assert means.shape == task.means.shape and torch.isfinite(means).all()


def test_result_depends_little_on_the_random_splits(task):
    options = dict(features=task.features, labels=task.labels, num_classes=task.num_classes)
    spread = [torch.stack([corrected_means(**options, seed=seed, splits=splits) for seed in range(6)]).std(0).norm()
              for splits in (1, 8)]
    assert spread[1] < 0.6 * spread[0]


def test_biases_keep_the_prior_condition_on_the_real_features(task):
    method = METHODS["joint"](task)
    head = method.fit(strength=1.0, l2=0.1)
    margin = 0.5 * method.class_penalty(head.weight)[task.labels]
    probability = (head.scores(task.features) + task.log_prior + margin).softmax(1)
    torch.testing.assert_close(probability.sum(0), task.counts, atol=0.05, rtol=1e-2)


def test_separate_shrinkage_moves_every_mean_towards_the_centre(task):
    options = dict(features=task.features, labels=task.labels, num_classes=task.num_classes, strength=1)
    centre = (task.counts[:, None] * task.means).sum(0) / task.num_images
    separate = corrected_means(**options, joint=False)
    assert ((separate - centre).norm(dim=1) <= (task.means - centre).norm(dim=1) + 1e-5).all()
    assert (separate - corrected_means(**options)).norm() > 1e-3


@pytest.mark.parametrize("name", ["icda", "risda", "metasaug"])
def test_published_losses_receive_the_joint_estimates(task, name):
    joint, pooled = METHODS[f"{name}_joint"](task), METHODS[f"{name}_pooled"](task)
    assert joint.grid() == pooled.grid()
    expected = corrected_means(task.features, task.labels, task.num_classes, seed=task.seed)
    torch.testing.assert_close(joint.task.means, expected, atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(joint.task.covariance, task.covariance, atol=1e-5, rtol=1e-3)
    head = joint.fit(**joint.grid()[0])
    assert torch.isfinite(head.weight).all() and (head.weight - pooled.fit(**pooled.grid()[0]).weight).norm() > 1e-4


def test_noise_makes_rare_classes_look_too_far(task):
    record = run_correction(task)
    plain, half, full = (record[f"strength_{key}"] for key in ("0", "0.5", "1"))
    assert plain["expected_distance"] > plain["true_distance"]
    assert plain["distance"] > half["distance"] > full["distance"]
    assert all(0 <= part["balanced_accuracy"] <= 100 for part in record.values())


def test_the_two_parts_of_the_shift_add_up(task):
    noise, lost = removed_parts(task, task.means + 0.3 * torch.randn_like(task.means))
    full = corrected_means(task.features, task.labels, task.num_classes, seed=task.seed, strength=1.0) - task.means
    torch.testing.assert_close(noise + lost, full, rtol=1e-4, atol=1e-5)


def test_without_noise_the_shift_is_lost_difference(task):
    noise, lost = removed_parts(task, task.means)
    torch.testing.assert_close(noise, torch.zeros_like(noise), rtol=0, atol=1e-6)
    assert lost.abs().max() > 0
