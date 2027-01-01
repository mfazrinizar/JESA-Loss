# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Print the comparison of all methods with a reference method as Markdown tables.

    jesa-tables results/main
    jesa-tables results/main results/plug_in_joint --reference risda_joint --methods risda

Several folders are joined by dataset, backbone, seed and level. Scores are averaged over the seeds and the
backbones of a dataset. The tests are exact sign-flip tests over datasets, with Holm correction over the rows.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence

from ..evaluation.tables import Results, comparison_table
from ..methods import LABELS

DEFAULT_METRICS = ("balanced_accuracy", "rarest_third", "macro_f1")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--reference", default="joint")
    parser.add_argument("--methods", nargs="+", help="rows of the table (all by default)")
    parser.add_argument("--metrics", nargs="+", help=f"default: {', '.join(DEFAULT_METRICS)}, or every metric found")
    args = parser.parse_args(argv)
    results = Results(args.folders)
    for level in results.levels:
        available = results.metrics(level)
        metrics = args.metrics or [metric for metric in DEFAULT_METRICS if metric in available] or available
        for metric in metrics:
            if args.reference not in results.methods(level, metric):
                parser.error(f"no result of {args.reference!r}; found {', '.join(results.methods(level, metric))}")
            print(f"\n### {metric}, level {level}\n")
            print(comparison_table(results, level, metric, args.reference, LABELS, args.methods))
            for warning in results.incomplete(level, metric):
                print(f"\nIncomplete: {warning}")


if __name__ == "__main__":
    main()
