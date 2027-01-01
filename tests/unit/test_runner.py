# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Configurations, result files, tables and the command line."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from jesa.cli import run as run_cli
from jesa.cli import tables as tables_cli
from jesa.data import save_features
from jesa.experiments import ExperimentConfig, runs

CONFIGS = sorted((Path(__file__).parents[2] / "configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.stem)
def test_released_configurations(path):
    config = ExperimentConfig.load(path)
    assert config.name == path.stem and config.seeds == [600, 601, 602, 603, 604]
    count = len(config.datasets) * len(config.backbones) * len(config.seeds) * len(config.levels)
    assert len(list(runs(config))) == count
    assert len(list(runs(config, config.datasets[:1], seeds=[600]))) == len(config.backbones) * len(config.levels)


def test_wrong_configurations_are_rejected(tmp_path):
    good = dict(name="x", kind="long_tailed", datasets=["cifar100"], backbones=["deit_ti"], seeds=[1], levels=[10],
                methods=["la"])
    for change in ({"methods": ["nothing"]}, {"datasets": ["mnist"]}, {"kind": "other"}, {"methods": []}):
        with pytest.raises(ValueError):
            ExperimentConfig(**{**good, **change})
    path = tmp_path / "x.yaml"
    path.write_text(json.dumps({**good, "seed": 1}))
    with pytest.raises(ValueError, match="unknown keys seed"):
        ExperimentConfig.load(path)


@pytest.fixture
def experiment(tmp_path, rng):
    labels = np.repeat(np.arange(6), 60)
    for backbone in ("deit_ti", "dinov2_s"):
        features = rng.normal(size=(len(labels), 10)) + 2 * rng.normal(size=(6, 10))[labels]
        save_features(tmp_path / "features", "bloodmnist", backbone, features.astype(np.float32), labels)
    path = tmp_path / "small.yaml"
    path.write_text(json.dumps(dict(name="small", kind="long_tailed", datasets=["bloodmnist"], seeds=[1, 2],
                                    backbones=["deit_ti", "dinov2_s"], levels=[10],
                                    methods=["la", "joint_fixed"])))
    return tmp_path


def run(folder, *extra):
    run_cli.main([str(folder / "small.yaml"), "--features", str(folder / "features"), "--out", str(folder / "results"),
                  "--device", "cpu", *extra])


def test_run_resume_and_tables(experiment, capsys):
    run(experiment)
    files = sorted((experiment / "results" / "small").glob("*.json"))
    assert len(files) == 4
    record = json.loads(files[0].read_text())
    assert set(record["results"]) == {"la", "joint_fixed"}
    # a finished method is kept and a missing one is computed again
    record["results"]["la"]["balanced_accuracy"] = -1.0
    removed = record["results"].pop("joint_fixed")
    files[0].write_text(json.dumps(record))
    run(experiment)
    again = json.loads(files[0].read_text())["results"]
    assert again["la"]["balanced_accuracy"] == -1.0
    assert again["joint_fixed"] == removed
    capsys.readouterr()
    tables_cli.main([str(experiment / "results" / "small"), "--reference", "joint_fixed"])
    printed = capsys.readouterr().out
    assert printed.count("| LA |") == 3 and "### macro_f1, level 10" in printed and "Incomplete" not in printed


def test_tables_warn_about_missing_runs(experiment, capsys):
    run(experiment)
    path = sorted((experiment / "results" / "small").glob("*.json"))[0]
    record = json.loads(path.read_text())
    del record["results"]["la"]
    path.write_text(json.dumps(record))
    tables_cli.main([str(experiment / "results" / "small"), "--reference", "joint_fixed"])
    assert "Incomplete: la: 3 of 4 runs" in capsys.readouterr().out
