# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Long-tailed training sets on frozen features: the main comparison, the ablations and other imbalance ratios."""
from __future__ import annotations

from dataclasses import replace

import torch

from ..data.splits import Task
from ..evaluation import score_head, select
from ..methods import METHODS, add_extra_images, without_extra_images


def run_method(name: str, task: Task, equal_data: bool = False) -> dict:
    """Fit every setting of a method, choose on the tuning half and score on the reporting half.

    With ``equal_data``, every method receives the extra labelled images of MetaSAug. MetaSAug uses them in its meta
    step, and all other methods add them to the training set. The tuning half then no longer contains these images.
    """
    if name not in METHODS:
        raise ValueError(f"unknown method {name!r}, choose from {', '.join(METHODS)}")
    trained = add_extra_images(task) if equal_data and not METHODS[name].receives_extra_images else task
    method = METHODS[name](trained)
    if equal_data:
        # the metrics keep the class counts of the original training set
        rest = without_extra_images(trained)
        task = replace(task, tune_features=rest.tune_features, tune_labels=rest.tune_labels,
                       report_features=rest.report_features)
    settings = method.grid()
    heads = [method.fit(**setting) for setting in settings]
    scores = [score_head(head, task) for head in heads]
    for setting in method.refine(settings, [score.tune.balanced_accuracy for score in scores]):
        settings.append(setting)
        heads.append(method.fit(**setting))
        scores.append(score_head(heads[-1], task))
    record = select(settings, scores)
    if equal_data:
        record["smallest_tuning_class"] = int(torch.bincount(task.tune_labels).min())
    return record
