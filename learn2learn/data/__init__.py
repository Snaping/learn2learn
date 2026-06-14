#!/usr/bin/env python3

r"""
A set of utilities for data & tasks loading, preprocessing, and sampling.
"""

# Cython-based imports (require compiled extensions)
try:
    from . import transforms
    from .meta_dataset import MetaDataset, UnionMetaDataset, FilteredMetaDataset
    from .task_dataset import TaskDataset, Taskset, DataDescription
except ImportError:
    # Cython extensions not compiled; skip these components
    pass

from .utils import OnDeviceDataset, partition_task, InfiniteIterator, split_task

# New data loading components
from .few_shot_loader import FewShotDataLoader, CachedFewShotLoader, Task
from .sampling import (
    SamplingStrategy,
    UniformSampling,
    BalancedSampling,
    HardExampleSampling,
    ProgressiveDifficultySampling,
)
from .cache import TaskCache, DiskCache, TwoLevelCache
