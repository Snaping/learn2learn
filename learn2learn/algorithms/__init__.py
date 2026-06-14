#!/usr/bin/env python3

r"""
A set of high-level algorithm implementations, with easy-to-use API.
"""

# Original algorithms (backward compatible)
from .maml import MAML, maml_update
from .meta_sgd import MetaSGD, meta_sgd_update

try:
    from .gbml import GBML
except ImportError:
    pass

try:
    from .lightning import (
        LightningEpisodicModule,
        LightningMAML,
        LightningANIL,
        LightningPrototypicalNetworks,
        LightningMetaOptNet,
    )
except ImportError:
    pass

# New unified abstractions
from .base import MetaLearningAlgorithm, TaskBatch
from .inner_loops import (
    InnerLoop,
    GradientInnerLoop,
    SGDInnerLoop,
    NoInnerLoop,
    PartialInnerLoop,
)
from .outer_loops import (
    OuterLoop,
    MAMLOuterLoop,
    ReptileOuterLoop,
    PrototypeOuterLoop,
    LearnedOuterLoop,
)

# New algorithm implementations
from .reptile import Reptile
from .anil import ANIL
from .boil import BOIL
from .leo import LEO
