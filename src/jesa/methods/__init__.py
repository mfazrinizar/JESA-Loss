# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The compared losses by name."""
from __future__ import annotations

from .base import Method, add_extra_images, without_extra_images
from .corrected import JointICDA, JointMetaSAug, JointRISDA
from .icda import ICDA, PooledICDA
from .ifa import ImplicitFeatureAugmentation
from .logit_adjustment import (
    ClassBalancedSoftmax,
    CrossEntropy,
    LogitAdjustment,
    LogitAdjustmentMeans,
    WhitenedLogitAdjustment,
)
from .metasaug import MetaSAug, PooledMetaSAug
from .risda import RISDA, PooledRISDA
from .semantic import (
    ClassWise,
    ClassWiseFixed,
    ClassWiseMeans,
    Diagonal,
    Identity,
    Joint,
    JointFixed,
    JointFull,
    JointShiftedBiases,
    Pooled,
    PooledFixed,
    SeparateMeans,
)

METHODS: dict[str, type[Method]] = {
    # the proposed loss
    "joint": Joint,
    "joint_fixed": JointFixed,
    # its parts
    "joint_full": JointFull,
    "joint_shifted_biases": JointShiftedBiases,
    "separate_means": SeparateMeans,
    "la_means": LogitAdjustmentMeans,
    "isda_means": ClassWiseMeans,
    # published losses
    "ce": CrossEntropy,
    "la": LogitAdjustment,
    "cbs": ClassBalancedSoftmax,
    "la_whitened": WhitenedLogitAdjustment,
    "isda": ClassWise,
    "metasaug": MetaSAug,
    "icda": ICDA,
    "risda": RISDA,
    "ifa": ImplicitFeatureAugmentation,
    # the jointly estimated means and covariance inside published losses
    "metasaug_joint": JointMetaSAug,
    "icda_joint": JointICDA,
    "risda_joint": JointRISDA,
    # the pooled covariance inside published losses
    "metasaug_pooled": PooledMetaSAug,
    "icda_pooled": PooledICDA,
    "risda_pooled": PooledRISDA,
    # covariance ablations
    "pooled": Pooled,
    "pooled_fixed": PooledFixed,
    "isda_fixed": ClassWiseFixed,
    "identity": Identity,
    "diagonal": Diagonal,
}

LABELS: dict[str, str] = {
    "joint": "JESA (ours)",
    "joint_fixed": "JESA (ours), fixed settings",
    "joint_full": "JESA, full correction",
    "joint_shifted_biases": "JESA, biases from the corrected features",
    "separate_means": "JESA, each mean by itself",
    "la_means": "LA with corrected means",
    "isda_means": "ISDA with corrected means",
    "ce": "Cross-entropy",
    "la": "LA",
    "cbs": "LA, tuned prior strength (CBS)",
    "la_whitened": "LA, whitened features",
    "isda": "ISDA, class-wise",
    "metasaug": "MetaSAug",
    "icda": "ICDA",
    "risda": "RISDA",
    "ifa": "IFA (from EIFA-KD)",
    "metasaug_joint": "MetaSAug with joint estimates",
    "icda_joint": "ICDA with joint estimates",
    "risda_joint": "RISDA with joint estimates",
    "metasaug_pooled": "MetaSAug with the pooled covariance",
    "icda_pooled": "ICDA with the pooled covariance",
    "risda_pooled": "RISDA with the pooled covariance",
    "pooled": "Pooled covariance",
    "pooled_fixed": "Pooled covariance, fixed settings",
    "isda_fixed": "ISDA, class-wise, fixed settings",
    "identity": "Scaled identity",
    "diagonal": "Diagonal of the pooled covariance",
}

__all__ = ["LABELS", "METHODS", "Method", "add_extra_images", "without_extra_images"]
