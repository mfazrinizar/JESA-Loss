# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Splits and tasks."""
from __future__ import annotations

import numpy as np
import torch
from conftest import make_task

from jesa.data.pools import DATASETS, capped
from jesa.data.splits import long_tailed_split


def test_long_tailed_profile_and_disjoint_parts():
    labels = np.repeat(np.arange(10), 1000)
    split = long_tailed_split(labels, seed=3, ratio=100, held_out=600)
    counts = np.sort(np.bincount(labels[split.train]))[::-1]
    assert counts[0] == 400 and counts[-1] == 4
    assert (np.bincount(labels[split.tune]) == 166).all() and (np.bincount(labels[split.report]) == 167).all()
    everything = np.concatenate([split.train, split.tune, split.report])
    assert len(np.unique(everything)) == len(everything)


def test_splits_depend_on_the_seed_only():
    labels = np.repeat(np.arange(4), 300)
    first, again, other = (long_tailed_split(labels, seed, 10, 100) for seed in (1, 1, 2))
    assert (first.train == again.train).all()
    assert len(first.train) == len(other.train) and set(first.train) != set(other.train)


def test_cap_keeps_order_and_limits_every_class():
    labels = np.array([0] * 50 + [1] * 5 + [0] * 50)
    kept = capped(labels, 20)
    assert (np.diff(kept) > 0).all()
    assert np.bincount(labels[kept]).tolist() == [20, 5]


def test_task_is_sorted_and_normalised():
    task = make_task()
    assert (task.labels.diff() >= 0).all()
    assert task.features.mean(0).abs().max() < 1e-5
    assert abs(task.features.pow(2).sum(1).mean().item() - 1) < 1e-5
    assert sum(task.sizes) == task.num_images
    torch.testing.assert_close(task.residuals + task.means[task.labels], task.features)
    rare = set(task.rarest_third.tolist())
    assert max(task.counts[list(rare)]) <= min(c for i, c in enumerate(task.counts) if i not in rare)


def test_dataset_specifications():
    for name, spec in DATASETS.items():
        assert name == spec.name and spec.held_out <= 600 < spec.cap + 1
