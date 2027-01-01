# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Metrics, selection and paired tests."""
from __future__ import annotations

import itertools
import json

import numpy as np
import pytest
import torch

from jesa.evaluation import (
    OFFSETS,
    compare,
    confusion,
    holm,
    macro_f1,
    score_head,
    select,
    sign_flip_test,
)
from jesa.evaluation.metrics import HalfScores, HeadScores
from jesa.evaluation.tables import Results
from jesa.methods.semantic import JointFixed


def test_confusion_and_macro_f1():
    labels = torch.tensor([0, 0, 0, 1, 1, 2])
    predictions = torch.tensor([[0, 0, 1, 1, 0, 2], [0, 0, 0, 1, 1, 2]])
    matrix = confusion(predictions, labels, 3)
    expected = torch.tensor([[2 / 3, 1 / 3, 0], [0.5, 0.5, 0], [0, 0, 1]])
    torch.testing.assert_close(matrix[0], expected)
    torch.testing.assert_close(matrix[1], torch.eye(3))
    # with the class frequencies of the sample, the value is the ordinary macro-F1
    prior = torch.tensor([3.0, 2.0, 1.0]) / 6
    ordinary = 100 * np.mean([2 * 2 / (3 + 3), 2 * 1 / (2 + 2), 1])
    assert macro_f1(matrix, prior)[0].item() == pytest.approx(ordinary, abs=1e-4)
    assert macro_f1(matrix, prior)[1].item() == pytest.approx(100, abs=1e-4)


def test_selection_uses_the_tuning_half_only():
    def scores(tune, report, f1_at):
        f1 = tuple(float(j == f1_at) * tune for j in range(len(OFFSETS)))
        return HeadScores(HalfScores(tune, 0.0, f1), HalfScores(report, report / 2, tuple(range(len(OFFSETS)))))

    record = select([{"l2": 1}, {"l2": 2}], [scores(60, 99, 3), scores(70, 50, 5)])
    assert record["balanced_accuracy"] == 50 and record["rarest_third"] == 25
    assert record["setting"] == {"l2": 2}
    assert record["macro_f1"] == 5 and record["setting_f1"] == {"l2": 2, "offset": OFFSETS[5]}


@pytest.mark.parametrize("size", [1, 2, 7, 10])
def test_sign_flip_test_equals_enumeration(size, rng):
    values = rng.normal(0.4, 1, size)
    signs = np.array(list(itertools.product((1, -1), repeat=size)))
    expected = np.mean(np.abs(signs @ values) >= abs(values.sum()) - 1e-9)
    assert sign_flip_test(values) == pytest.approx(expected)


def test_smallest_p_value_and_holm():
    assert sign_flip_test([1.0] * 6) == pytest.approx(2 / 64)
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_compare():
    result = compare([2.0, 3.0, 5.0], [1.0, 3.5, 3.0])
    assert result.mean == pytest.approx(2.5 / 3) and result.positive == 2 and result.size == 3
    assert result.low < result.mean < result.high


def test_score_head_ranges(task):
    scores = score_head(JointFixed(task).fit(), task)
    for half in (scores.tune, scores.report):
        assert 0 <= half.balanced_accuracy <= 100 and len(half.macro_f1) == len(OFFSETS)


def test_every_dataset_has_the_same_weight(tmp_path):
    """Two backbones of one dataset and two seeds of one backbone do not count twice."""
    runs = [("a", "small", 1, 10.0), ("a", "small", 2, 20.0), ("a", "large", 1, 35.0), ("b", "small", 1, 50.0)]
    for number, (dataset, backbone, seed, value) in enumerate(runs):
        results = {"joint": {"balanced_accuracy": value + 1}, "la": {"balanced_accuracy": value}}
        (tmp_path / f"{number}.json").write_text(json.dumps(
            dict(dataset=dataset, backbone=backbone, seed=seed, level=100, results=results)))
    ours, other = Results([tmp_path]).dataset_means(100, "balanced_accuracy", "la", "joint")
    assert other.tolist() == [25.0, 50.0] and ours.tolist() == [26.0, 51.0]
