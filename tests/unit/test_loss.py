# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The loss module for mini-batches."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from jesa import JESALoss, penalties
from jesa.heads import fit_head
from jesa.methods.semantic import JointFixed


@pytest.fixture
def criterion(task):
    module = JESALoss(task.num_classes, seed=task.seed)
    module.update(task.features, task.labels)
    return module


def test_value_equals_the_formula(task, weight, criterion):
    bias = torch.linspace(-1, 1, task.num_classes)
    method = JointFixed(task)
    penalty = penalties.with_covariance(weight, task.covariance)
    logits = method.train_features @ weight.T + bias + task.log_prior + 0.5 * penalty[task.labels]
    loss = criterion(task.features, weight, bias, task.labels)
    torch.testing.assert_close(loss, F.cross_entropy(logits, task.labels), rtol=1e-4, atol=1e-4)


def test_without_augmentation_it_is_logit_adjustment(task, weight):
    criterion = JESALoss(task.num_classes, strength=0.0, correction=0.0)
    criterion.update(task.features, task.labels)
    expected = F.cross_entropy(task.features @ weight.T + task.log_prior, task.labels)
    torch.testing.assert_close(criterion(task.features, weight, None, task.labels), expected)


def test_update_is_required(task, weight):
    with pytest.raises(RuntimeError):
        JESALoss(task.num_classes)(task.features, weight, None, task.labels)


def test_gradient_descent_reaches_the_converged_head(task, criterion):
    """Full-batch training with the module and refitted biases approaches the classifier of the L-BFGS solver."""
    l2 = 0.1 / task.num_images
    weight = torch.zeros(task.num_classes, task.features.shape[1], requires_grad=True)
    bias = torch.zeros(task.num_classes, requires_grad=True)
    optimizer = torch.optim.Adam([weight, bias], lr=0.05)
    for _ in range(1500):
        optimizer.zero_grad()
        (criterion(task.features, weight, bias, task.labels) + l2 / 2 * weight.pow(2).sum()).backward()
        optimizer.step()
    solved = JointFixed(task).fit()
    refitted = criterion.biases(task.features, weight, bias, task.labels)
    ours = (task.report_features @ weight.T + refitted).softmax(1)
    torch.testing.assert_close(ours, solved.scores(task.report_features).softmax(1), rtol=0, atol=2e-2)


def test_solver_is_independent_of_the_start(task):
    method = JointFixed(task)
    margin = method._per_image(method.class_penalty, 1.0)
    heads = [fit_head(method.train_features, task.labels, task.num_classes, 0.1 / task.num_images,
                      log_prior=task.log_prior, margin=margin, init=init, max_iter=500)
             for init in (None, method.start)]
    probability = [head.scores(task.report_features).softmax(1) for head in heads]
    torch.testing.assert_close(*probability, rtol=0, atol=2e-2)
