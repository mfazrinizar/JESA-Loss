# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Run an experiment.

    jesa-run configs/main.yaml --features features --out results
    jesa-run configs/main.yaml --datasets bloodmnist --backbones deit_ti --seeds 600

Every combination of dataset, backbone, seed and level is one file ``<out>/<experiment>/*.json``. Finished methods are
skipped, so an interrupted experiment continues where it stopped.
"""
from __future__ import annotations

import argparse
import time
from collections.abc import Sequence

import torch

from ..experiments import ExperimentConfig, Runner, runs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="a file in configs/")
    parser.add_argument("--features", default="features", help="folder with the files of jesa-features")
    parser.add_argument("--data-root", default="data", help="folder with the datasets (to train networks)")
    parser.add_argument("--out", default="results")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--backbones", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, help="CPU threads of PyTorch")
    args = parser.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    config = ExperimentConfig.load(args.config)
    selected = list(runs(config, args.datasets, args.backbones, args.seeds))
    if not selected:
        parser.error("no run matches the given datasets, backbones and seeds")
    runner = Runner(config, args.out, args.features, args.data_root, args.device)
    for number, run in enumerate(selected, 1):
        start = time.time()
        runner(run)
        print(f"[{number}/{len(selected)}] {run.file_name} ({time.time() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
