# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Paired tests over cells. A cell is one dataset with one backbone, averaged over seeds."""
from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import t as student


def sign_flip_test(differences: Sequence[float]) -> float:
    """Exact two-sided sign-flip permutation test of a zero mean.

    All ``2^n`` sign patterns are counted. The patterns of the two halves of the data are enumerated separately and
    combined by sorting, which keeps ``n`` around 30 affordable.
    """
    values = np.asarray(differences, dtype=float)
    if not 1 <= len(values) <= 40:
        raise ValueError("the exact test supports 1 to 40 differences")
    observed = abs(values.sum()) - 1e-9
    half = len(values) // 2

    def sums(part: np.ndarray) -> np.ndarray:
        signs = np.array(list(itertools.product((1, -1), repeat=len(part))), dtype=float)
        return signs.reshape(2 ** len(part), len(part)) @ part

    left, right = sums(values[:half]), np.sort(sums(values[half:]))
    below = np.searchsorted(right, -observed - left, side="right")
    above = len(right) - np.searchsorted(right, observed - left, side="left")
    return float(min(1.0, (below + above).mean() / len(right)))


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values."""
    adjusted, running = {}, 0.0
    for rank, (name, p) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        running = max(running, min(1.0, p * (len(p_values) - rank)))
        adjusted[name] = running
    return adjusted


@dataclass(frozen=True)
class Comparison:
    """Mean paired difference with its 95% t interval, the number of positive differences and the sign-flip p-value."""

    mean: float
    low: float
    high: float
    positive: int
    size: int
    p_value: float


def compare(ours: Sequence[float], other: Sequence[float]) -> Comparison:
    difference = np.asarray(ours, dtype=float) - np.asarray(other, dtype=float)
    n = len(difference)
    width = student.ppf(0.975, n - 1) * difference.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    mean = float(difference.mean())
    return Comparison(mean, mean - width, mean + width, int((difference > 0).sum()), n, sign_flip_test(difference))
