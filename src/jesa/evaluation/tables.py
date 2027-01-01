# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tables from result files: means over cells, and paired comparisons with a reference method."""
from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from .statistics import compare, holm

Cells = dict[tuple[str, str], dict[int, float]]
"""Scores by cell (dataset, backbone) and seed."""


def _flatten(results: dict) -> dict[str, dict[str, float]]:
    """``{method: {metric: value}}`` with nested values joined by dots."""

    def walk(content: dict, prefix: str = "") -> Iterable[tuple[str, float]]:
        for key, value in content.items():
            if key in ("setting", "setting_f1", "settings_tried"):
                continue
            if isinstance(value, dict):
                yield from walk(value, f"{prefix}{key}.")
            else:
                yield f"{prefix}{key}", value

    return {method: dict(walk(content)) for method, content in results.items()}


class Results:
    """The result files of one or more experiments. Files of the same run are joined."""

    def __init__(self, folders: Iterable[str | Path]) -> None:
        self.scores: dict[int, dict[str, dict[str, Cells]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
        )
        paths = [path for folder in folders for path in sorted(Path(folder).glob("*.json"))]
        if not paths:
            raise FileNotFoundError("no result files found")
        for path in paths:
            record = json.loads(path.read_text())
            cell = record["dataset"], record["backbone"]
            for method, metrics in _flatten(record["results"]).items():
                for metric, value in metrics.items():
                    self.scores[record["level"]][metric][method][cell][record["seed"]] = value

    @property
    def levels(self) -> list[int]:
        return sorted(self.scores)

    def metrics(self, level: int) -> list[str]:
        return list(self.scores[level])

    def methods(self, level: int, metric: str) -> list[str]:
        return list(self.scores[level][metric])

    def dataset_means(self, level: int, metric: str, method: str, reference: str) -> tuple[np.ndarray, np.ndarray]:
        """Means of a method and of the reference for every dataset, from the runs that both have.

        The scores are averaged over the seeds of a cell first and then over the backbones of a dataset.
        """
        ours, other = self.scores[level][metric][reference], self.scores[level][metric][method]
        pairs = defaultdict(list)
        for cell in sorted(set(ours) & set(other)):
            seeds = sorted(set(ours[cell]) & set(other[cell]))
            if seeds:
                pairs[cell[0]].append([np.mean([scores[cell][seed] for seed in seeds]) for scores in (ours, other)])
        if not pairs:
            raise ValueError(f"{method} and {reference} have no run in common")
        reference_means, method_means = np.array([np.mean(values, axis=0) for values in pairs.values()]).T
        return reference_means, method_means

    def incomplete(self, level: int, metric: str) -> list[str]:
        """Methods that lack runs which another method has."""
        runs = {
            method: {(cell, seed) for cell, seeds in cells.items() for seed in seeds}
            for method, cells in self.scores[level][metric].items()
        }
        everything = set().union(*runs.values())
        total = len(everything)
        return [f"{method}: {len(done)} of {total} runs" for method, done in runs.items() if done != everything]


def comparison_table(results: Results, level: int, metric: str, reference: str, labels: dict[str, str],
                     methods: Sequence[str] | None = None) -> str:
    """A Markdown table of all methods. Differences are the reference minus the row, in points."""
    names = [name for name in methods or results.methods(level, metric) if name != reference]
    means = {name: results.dataset_means(level, metric, name, reference) for name in names}
    tests = {name: compare(*means[name]) for name in names}
    adjusted = holm({name: test.p_value for name, test in tests.items()})
    lines = [
        "| Method | Mean | Reference minus method [95% interval] | Positive datasets | p | p (Holm) |",
        "|---|---|---|---|---|---|",
    ]
    for name in names:
        test = tests[name]
        lines.append(
            f"| {labels.get(name, name)} | {means[name][1].mean():.2f} "
            f"| {test.mean:+.2f} [{test.low:+.2f}, {test.high:+.2f}] | {test.positive}/{test.size} "
            f"| {test.p_value:.4f} | {adjusted[name]:.4f} |"
        )
    value = results.dataset_means(level, metric, reference, reference)[0].mean()
    lines.append(f"| **{labels.get(reference, reference)}** (reference) | **{value:.2f}** | | | | |")
    return "\n".join(lines)
