# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Run the experiments of a configuration. Every run is one JSON file, and finished parts are never repeated."""
from __future__ import annotations

import itertools
import json
import os
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path

import torch
import yaml

from ..data import BACKBONES, DATASETS, FeatureStore, ImagePool
from ..methods import METHODS
from .correction import run_correction, run_shift_parts
from .long_tailed import run_method

VARIANTS = {"correction": run_correction, "shift_parts": run_shift_parts}
"""Kinds that compare variants of the proposed loss, which are computed together."""

KINDS = ("long_tailed", "equal_data", *VARIANTS, "fine_tuning", "from_scratch")


@dataclass(frozen=True)
class ExperimentConfig:
    """One experiment: the product of datasets, backbones, seeds and levels.

    A level is an imbalance ratio.
    """

    name: str
    kind: str
    datasets: list[str]
    backbones: list[str]
    seeds: list[int]
    levels: list[int]
    methods: list[str] = field(default_factory=list)
    epochs: int = 20            # fine-tuning only

    def __post_init__(self) -> None:
        for values, known, what in (
            ([self.kind], KINDS, "kind"),
            (self.datasets, DATASETS, "dataset"),
            (self.backbones, ("resnet32",) if self.kind == "from_scratch" else BACKBONES, "backbone"),
            (self.methods, METHODS, "method"),
        ):
            unknown = [value for value in values if value not in known]
            if unknown:
                raise ValueError(f"{self.name}: unknown {what} {', '.join(unknown)}; choose from {', '.join(known)}")
        if self.kind not in VARIANTS and not self.methods:
            raise ValueError(f"{self.name}: list the methods to run")

    @classmethod
    def load(cls, path: str | Path) -> ExperimentConfig:
        content = yaml.safe_load(Path(path).read_text())
        unknown = set(content) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"{path}: unknown keys {', '.join(sorted(unknown))}")
        return cls(**content)


@dataclass(frozen=True)
class Run:
    dataset: str
    backbone: str
    seed: int
    level: int

    @property
    def file_name(self) -> str:
        return f"{self.dataset}_{self.backbone}_seed{self.seed}_level{self.level}.json"


def runs(config: ExperimentConfig, datasets: Sequence[str] | None = None, backbones: Sequence[str] | None = None,
         seeds: Sequence[int] | None = None) -> Iterator[Run]:
    """The runs of a configuration, optionally restricted to some datasets, backbones or seeds."""
    for level, seed, dataset, backbone in itertools.product(
        config.levels, config.seeds, config.datasets, config.backbones
    ):
        if (not datasets or dataset in datasets) and (not backbones or backbone in backbones) \
                and (not seeds or seed in seeds):
            yield Run(dataset, backbone, seed, level)


def write_json(path: Path, content: dict) -> None:
    """Write through a temporary file, so that an interrupted run never leaves a broken result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=1) + "\n")
    os.replace(temporary, path)


class Runner:
    def __init__(self, config: ExperimentConfig, out: str | Path, features: str | Path, data_root: str | Path,
                 device: torch.device | str) -> None:
        self.config, self.out, self.data_root, self.device = config, Path(out) / config.name, data_root, device
        self.store = FeatureStore(features, device)
        self._pool: ImagePool | None = None

    def _part(self, run: Run, method: str) -> dict:
        kind = self.config.kind
        if kind in ("long_tailed", "equal_data"):
            task = self.store.long_tailed(run.dataset, run.backbone, run.seed, run.level)
            return run_method(method, task, equal_data=kind == "equal_data")
        from ..training import FineTuningConfig, FineTuningRun, ScratchRun

        if self._pool is None or self._pool.spec.name != run.dataset:
            self._pool = ImagePool(run.dataset, self.data_root)
        if kind == "from_scratch":
            return ScratchRun(self._pool, method, run.seed, run.level, device=self.device).run()
        config = FineTuningConfig(epochs=self.config.epochs)
        return FineTuningRun(self._pool, run.backbone, method, run.seed, run.level, config, self.device).run()

    def __call__(self, run: Run, log: Callable[[str], None] = print) -> dict:
        """Compute the missing methods of a run and return its record."""
        path = self.out / run.file_name
        record = json.loads(path.read_text()) if path.exists() else {
            "experiment": self.config.name, "dataset": run.dataset, "backbone": run.backbone, "seed": run.seed,
            "level": run.level, "results": {},
        }
        if self.config.kind in VARIANTS and not record["results"]:
            task = self.store.long_tailed(run.dataset, run.backbone, run.seed, run.level)
            record["results"] = VARIANTS[self.config.kind](task)
            write_json(path, record)
            log(path.stem)
        for method in self.config.methods:
            if method in record["results"]:
                continue
            record["results"][method] = self._part(run, method)
            write_json(path, record)
            log(f"{path.stem}: {method}")
        return record
