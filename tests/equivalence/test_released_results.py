# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Recomputed runs reproduce the released result files.

Set ``JESA_FEATURES`` to the folder with the feature files of ``jesa-features``. The tolerance covers the rounding of
single precision, which differs between devices.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from jesa.data import FeatureStore
from jesa.data.features import feature_path
from jesa.experiments import run_method

pytestmark = pytest.mark.equivalence

RESULTS = Path(__file__).parents[2] / "results" / "main"
CASES = [("bloodmnist", "deit_ti", 600), ("dermamnist", "dinov2_s", 601), ("resisc45", "deit_ti", 600)]
METHODS = ("la", "isda", "pooled", "joint_fixed", "joint")
TOLERANCE = 1.0
"""Points. On DermaMNIST, one image of the smallest class changes the balanced accuracy by almost a point."""


@pytest.mark.parametrize(("dataset", "backbone", "seed"), CASES)
def test_run_is_reproduced(dataset, backbone, seed):
    features = os.environ.get("JESA_FEATURES")
    if not features or not feature_path(features, dataset, backbone).exists():
        pytest.skip("set JESA_FEATURES to the folder with the feature files")
    path = RESULTS / f"{dataset}_{backbone}_seed{seed}_level100.json"
    if not path.exists():
        pytest.skip(f"{path.name} is not among the released results")
    released = json.loads(path.read_text())["results"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    task = FeatureStore(features, device).long_tailed(dataset, backbone, seed, ratio=100)
    for method in METHODS:
        record = run_method(method, task)
        for metric in ("balanced_accuracy", "macro_f1"):
            assert record[metric] == pytest.approx(released[method][metric], abs=TOLERANCE), (method, metric)
