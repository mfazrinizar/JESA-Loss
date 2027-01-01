# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The examples of the README run as printed."""
from __future__ import annotations

import re
from pathlib import Path

import torch
from conftest import make_task

README = (Path(__file__).parents[2] / "README.md").read_text()
MINI_BATCHES, FIXED_FEATURES = re.findall(r"```python\n(.*?)```", README, re.DOTALL)


def test_fixed_features():
    task = make_task()
    names = dict(features=task.features, labels=task.labels, num_classes=task.num_classes,
                 new_features=task.report_features)
    exec(FIXED_FEATURES, names)
    assert (names["predictions"] == task.report_labels).float().mean() > 2 / task.num_classes


def test_mini_batches():
    task = make_task(num_classes=5)
    model = torch.nn.Linear(task.features.shape[1], 8)
    names = dict(epochs=2, model=model, classifier=torch.nn.Linear(8, 5), train_labels=task.labels,
                 train_features=lambda network: network(task.features).detach(),
                 loader=[(task.features[part], task.labels[part]) for part in torch.arange(task.num_images).split(16)])
    exec(MINI_BATCHES.replace("num_classes=100", "num_classes=5"), names)
    names["loss"].backward()
    assert torch.isfinite(names["loss"]) and model.weight.grad.abs().sum() > 0
