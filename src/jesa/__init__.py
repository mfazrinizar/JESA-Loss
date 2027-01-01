# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Jointly estimated semantic augmentation for long-tailed classification."""
from .losses import JESALoss

__version__ = "0.1.0"
__all__ = ["JESALoss", "__version__"]
