#!/usr/bin/env python3

r"""
A set of high-level algorithm implementations, with easy-to-use API.
"""

from .maml import MAML, maml_update
from .meta_sgd import MetaSGD, meta_sgd_update
from .gbml import GBML
from .meta_algorithm import MetaLearningAlgorithm
from .loops import (
    InnerLoop,
    GradientInnerLoop,
    OuterLoop,
    GradientOuterLoop,
    fast_adapt,
)
from .anil import ANIL
from .boil import BOIL
from .leo import LEO, leo_fast_adapt
from .lightning import (
    LightningEpisodicModule,
    LightningMAML,
    LightningANIL,
    LightningPrototypicalNetworks,
    LightningMetaOptNet,
)
