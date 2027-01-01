# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Every method runs on a small task, and the variants relate to each other as they should."""
from __future__ import annotations

import dataclasses

import pytest
import torch
from conftest import make_task

from jesa.experiments import run_method
from jesa.methods import LABELS, METHODS
from jesa.methods.base import (
    DEFAULT_L2,
    EXTRA_IMAGES,
    L2_VALUES,
    add_extra_images,
    class_moments,
    extra_images,
    without_extra_images,
)
from jesa.methods.metasaug import positive_part
from jesa.methods.risda import repeated_mixing

GRID_SIZES = {"la": 7, "la_whitened": 24, "isda": 28, "pooled": 28, "joint": 28, "icda": 7, "metasaug": 15,
              "risda": 128, "cbs": 32, "ifa": 64}


def test_every_method_has_a_label():
    assert set(METHODS) == set(LABELS)


@pytest.mark.parametrize("name", list(METHODS))
def test_first_setting_fits(name, task):
    method = METHODS[name](task)
    head = method.fit(**method.grid()[0])
    assert torch.isfinite(head.weight).all() and torch.isfinite(head.bias).all()
    accuracy = (head.scores(task.report_features).argmax(1) == task.report_labels).float().mean()
    assert accuracy > 1.5 / task.num_classes


@pytest.mark.parametrize(("name", "size"), GRID_SIZES.items())
def test_grids_have_no_duplicates(name, size, task):
    grid = METHODS[name](task).grid()
    assert len(grid) == size
    assert len({tuple(sorted(setting.items())) for setting in grid}) == size


def test_proposed_loss_has_the_grid_of_isda():
    for classes in (5, 25):
        task = make_task(num_classes=classes)
        assert METHODS["joint"](task).grid() == METHODS["isda"](task).grid()


@pytest.mark.parametrize("name", ["metasaug", "icda", "risda"])
def test_variants_of_a_published_loss_differ_only_in_the_covariance(name, task):
    variants = [METHODS[name + suffix](task) for suffix in ("", "_pooled")]
    assert [method.own_covariance for method in variants] == ["class_wise", "pooled"]
    assert variants[0].grid() == variants[1].grid()
    setting = variants[0].grid()[0]
    first, second = (method.fit(**setting).weight for method in variants)
    assert not torch.allclose(first, second, atol=1e-3)


@pytest.mark.parametrize("name", ["icda", "metasaug", "risda"])
def test_published_losses_reach_every_l2_weight(name, task):
    method = METHODS[name](task)
    grid = method.grid()
    accuracy = [0.0] * len(grid)
    accuracy[3] = 1.0
    refined = [setting["l2"] for setting in method.refine(grid, accuracy) if {**setting, "l2": DEFAULT_L2} == grid[3]]
    assert sorted([DEFAULT_L2, *refined]) == sorted(L2_VALUES)
    assert {setting["l2"] for setting in METHODS["joint"](task).grid()} == set(L2_VALUES)


def test_repeated_mixing_is_the_limit_of_many_rounds():
    generator = torch.Generator().manual_seed(0)
    share = torch.rand(6, 6, generator=generator)
    share, tail = share / share.sum(1, keepdim=True), torch.tensor([False, False, True, True, True, True])
    own = torch.eye(6)
    state = own.clone()
    for _ in range(200):
        state = torch.where(tail[:, None], share @ (0.95 * state + 0.05 * own), own)
    torch.testing.assert_close(repeated_mixing(share, tail, new=0.05), state, atol=1e-5, rtol=0)
    limit = repeated_mixing(share, tail)
    torch.testing.assert_close(limit.sum(1), torch.ones(6))
    assert limit[tail][:, tail].sum(1).max() < 0.02
    # a tail class that is never confused keeps its own covariance
    torch.testing.assert_close(repeated_mixing(torch.eye(6), tail), own)


@pytest.mark.parametrize("source", ["class_wise", "pooled"])
def test_risda_follows_the_equations_of_the_paper(source, task, weight):
    method = METHODS["risda" if source == "class_wise" else "risda_pooled"](task)
    graph = method._graphs["cross_validation"]
    rare = int(task.counts.argmin())
    parts = task.residuals.split(task.sizes)
    covariances = torch.stack([part.T @ part / (len(part) - 1) for part in parts])
    others = torch.stack([covariances[j] * graph[rare, j] for j in range(task.num_classes) if j != rare]).sum(0)
    own = covariances[rare]
    if source == "pooled":
        own = task.covariance
    difference = weight - weight[rare]
    mean = sum(graph[rare, j] * task.means[j] for j in range(task.num_classes) if j != rare)
    expected = ((difference @ (own + others)) * difference).sum(1) + 0.25 * difference @ mean
    margin = method._margin("paper", "cross_validation", alpha=0.25, beta=2.0)(weight)
    torch.testing.assert_close(margin[task.labels == rare][0], expected, atol=1e-4, rtol=1e-4)
    # head classes are not augmented
    assert margin[task.labels == int(task.counts.argmax())].abs().max() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compares the GPU with the CPU")
def test_positive_part_is_the_same_on_a_gpu():
    root = torch.randn(3, 20, 20, generator=torch.Generator().manual_seed(0))
    matrices = root + root.transpose(1, 2)
    expected = positive_part(matrices)
    assert torch.linalg.eigvalsh(expected).min() > -1e-4
    torch.testing.assert_close(positive_part(matrices.cuda()).cpu(), expected, atol=1e-3, rtol=1e-3)


def test_values_by_class(task, weight):
    scores = task.residuals @ weight.T
    blocks = task.by_class(scores)
    torch.testing.assert_close(blocks[task.labels, task.slots], scores)
    assert blocks.shape[1] == max(task.sizes) and (blocks.abs().sum(2) > 0).sum() == task.num_images
    moments = torch.stack([part.T @ part / len(part) for part in scores.split(task.sizes)])
    torch.testing.assert_close(class_moments(task, weight), moments)


def test_extra_images_come_from_the_tuning_half(task):
    chosen = extra_images(task)
    assert len(chosen) == EXTRA_IMAGES * task.num_classes == len(chosen.unique())
    assert (task.tune_labels[chosen].bincount() == EXTRA_IMAGES).all()


def test_run_method_record(task):
    assert run_method("joint_fixed", task)["settings_tried"] == 1
    record = run_method("la", task)
    assert record["settings_tried"] == 7


def test_equal_data_shares_out_the_extra_images(task):
    larger, smaller = add_extra_images(task), without_extra_images(task)
    extra = EXTRA_IMAGES * task.num_classes
    assert larger.num_images == task.num_images + extra and len(smaller.tune_labels) == len(task.tune_labels) - extra
    assert (larger.counts == task.counts + EXTRA_IMAGES).all() and (larger.labels.diff() >= 0).all()
    # the enlarged training set defines the centre and the scale
    torch.testing.assert_close(larger.features.mean(0), torch.zeros(12), atol=1e-6, rtol=0)
    torch.testing.assert_close(larger.features.pow(2).sum(1).mean(), torch.tensor(1.0))
    rest = without_extra_images(larger)
    assert rest.tune_labels.equal(smaller.tune_labels)
    distance = torch.cdist(torch.cat([rest.tune_features, rest.report_features]), larger.features)
    assert distance.min() > 1e-3
    assert smaller.report_features is task.report_features and smaller.log_prior.equal(task.log_prior)


def test_equal_data_runs(task):
    equal = run_method("joint_fixed", task, equal_data=True)
    assert equal["smallest_tuning_class"] == 15 - EXTRA_IMAGES
    # MetaSAug has the same classifiers as before and only another tuning half
    method = METHODS["metasaug"]
    assert method.receives_extra_images and not METHODS["risda"].receives_extra_images
    assert run_method("metasaug", task, equal_data=True)["settings_tried"] == 18


def test_balanced_softmax_with_beta_one_is_logit_adjustment(task):
    one = METHODS["cbs"](task).fit(beta=1.0, l2=DEFAULT_L2)
    assert torch.allclose(one.weight, METHODS["la"](task).fit(l2=DEFAULT_L2).weight)
    two = METHODS["cbs"](task).fit(beta=2.0, l2=DEFAULT_L2)
    rare, frequent = task.counts.argmin(), task.counts.argmax()
    shift = (two.scores(task.report_features) - one.scores(task.report_features)).mean(0)
    assert shift[rare] > shift[frequent]


@pytest.mark.parametrize("borrowed", [1, 3])
def test_ifa_uses_own_variances_only_for_support_classes(borrowed, task, weight):
    method = METHODS["ifa"](task)
    support = torch.tensor([3, 0, 4])
    chosen = method.choose(method.start, support, borrowed)
    strength = torch.arange(1.0, 6.0)
    margin = method.margin(support, chosen, strength)(weight)
    cosine = torch.nn.functional.cosine_similarity(task.features[:, None], method.start.weight[None], dim=2)
    for i in range(0, task.num_images, 7):
        label = int(task.labels[i])
        used = [label] if label in support else sorted(support.tolist(), key=lambda s: -cosine[i, s])[:borrowed]
        variances = torch.stack([task.features[task.labels == s].var(0, correction=0) for s in used]).mean(0)
        expected = 0.5 * strength[label] * ((weight - weight[label]) ** 2 @ variances)
        assert torch.allclose(margin[i], expected, rtol=1e-3, atol=1e-5)


def test_ifa_counts_wrong_classes_and_scales_the_strength(task):
    method = METHODS["ifa"](task)
    assert method.mistakes.shape == (task.num_classes,) and method.mistakes.sum() % 3 == 0
    for alpha in (0.5, 0.9999):
        strength = method.class_strength(alpha)
        assert strength.mean().item() == pytest.approx(1)
        assert (strength[task.counts.argsort()].diff() >= 0).all()
        published = method.class_strength(alpha, scaled=False)
        series = sum(alpha**k * (task.counts > k) for k in range(int(task.counts.max())))
        assert torch.allclose(published, series.float())


def test_ifa_support_classes_have_the_most_mistakes(task):
    method = METHODS["ifa"](task)
    method.mistakes = torch.tensor([0, 7, 0, 9, 0])
    assert method.support_classes(0.4).tolist() == [3, 1]
    first = set()
    for seed in range(20):    # ties do not follow the order of the labels
        method.task = dataclasses.replace(task, seed=seed)
        first.add(method.support_classes(0.6)[2].item())
    assert first == {0, 2, 4}


def test_balanced_softmax_changes_only_the_biases(task):
    one, two = (METHODS["cbs"](task).fit(beta=beta, l2=DEFAULT_L2) for beta in (1.0, 2.0))
    assert torch.allclose(one.weight, two.weight, atol=0.02 * one.weight.abs().max().item())
    shift = one.bias - two.bias - task.log_prior
    assert torch.allclose(shift - shift.mean(), torch.zeros_like(shift), atol=0.05)
