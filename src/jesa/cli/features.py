# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Extract frozen features of the image pools.

    jesa-features bloodmnist cifar100 --data-root data --out features
    jesa-features all --backbones dinov2_s deit_ti
"""
from __future__ import annotations

import argparse
import time
from collections.abc import Sequence

import torch

from ..data import BACKBONES, DATASETS, ImagePool, extract_features, save_features
from ..data.features import feature_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="+", choices=[*DATASETS, "all"], metavar="DATASET",
                        help=f"{', '.join(DATASETS)} or all")
    parser.add_argument("--backbones", nargs="+", choices=list(BACKBONES), default=list(BACKBONES))
    parser.add_argument("--data-root", default="data", help="folder with the datasets (docs/data.md)")
    parser.add_argument("--out", default="features", help="folder for the feature files")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true", help="extract again when the file exists")
    args = parser.parse_args(argv)
    for name in DATASETS if "all" in args.datasets else args.datasets:
        todo = [b for b in args.backbones if args.overwrite or not feature_path(args.out, name, b).exists()]
        if not todo:
            print(f"{name}: up to date")
            continue
        pool = ImagePool(name, args.data_root)
        for backbone in todo:
            start = time.time()
            features = extract_features(pool, backbone, args.device, args.batch_size)
            path = save_features(args.out, name, backbone, features, pool.labels)
            print(f"{path}: {features.shape[0]} images, {features.shape[1]} dimensions, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
