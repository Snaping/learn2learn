#!/usr/bin/env python3

r"""
A high-level data loader for few-shot classification.

`FewShotDataLoader` hides the canonical `learn2learn` task pipeline -- wrap in `MetaDataset`,
choose a class/shot sampler, then `LoadData` + `RemapLabels` + `ConsecutiveLabels`, then build a
`Taskset` -- behind a single constructor. It produces episodes laid out as `ways` contiguous
blocks of `shots + query` samples per class, exactly the layout expected by
`learn2learn.algorithms.fast_adapt` and `learn2learn.data.partition_task`.

    loader = FewShotDataLoader(dataset, ways=5, shots=1, query=15, sampler='balanced')
    for task in loader:
        (X_s, y_s), (X_q, y_q) = l2l.data.partition_task(*task, shots=loader.shots)
"""

from .meta_dataset import MetaDataset
from .task_dataset import Taskset
from .transforms import LoadData, RemapLabels, ConsecutiveLabels
from .sampling import (
    ClassBalancedNWaysKShots,
    HardExampleKShots,
    ProgressiveNWays,
)
from .cache import CachedTaskset


class FewShotDataLoader(object):

    r"""
    [[Source]](https://github.com/learnables/learn2learn/blob/master/learn2learn/data/loaders.py)

    **Description**

    Convenience loader that builds a few-shot `Taskset` from any classification dataset.

    Each task contains `shots + query` samples per class for `ways` classes, ordered as
    contiguous per-class blocks (support samples first within each block). Use
    `learn2learn.data.partition_task` or `learn2learn.algorithms.fast_adapt` to split support
    and query.

    **Arguments**

    * **dataset** (Dataset) - Any torch classification dataset (wrapped in `MetaDataset`
        automatically if needed).
    * **ways** (int) - Number of classes per task.
    * **shots** (int) - Support samples per class.
    * **query** (int, *optional*, default=None) - Query samples per class. Defaults to `shots`.
    * **num_tasks** (int, *optional*, default=-1) - Number of tasks (`-1` = infinite stream).
    * **sampler** (str | TaskTransform, *optional*, default='balanced') - One of
        `'balanced'` (`ClassBalancedNWaysKShots`), `'hard'` (`HardExampleKShots`),
        `'progressive'` (`ProgressiveNWays`), or a ready-made `TaskTransform` instance to use
        as the first (class/shot-selecting) transform.
    * **cache** (bool, *optional*, default=False) - Wrap the taskset in a `CachedTaskset`.
    * **cache_dir** (str, *optional*, default=None) - On-disk cache directory (implies caching).
    * **filter_labels** (list, *optional*, default=None) - Restrict tasks to these labels.
    * **sampler_kwargs** - Extra keyword arguments for the chosen sampler. `'hard'` requires
        `score_fn`; `'progressive'` requires `schedule`.

    **Example**
    ~~~python
    loader = FewShotDataLoader(dataset, ways=5, shots=1, query=15)
    for task in loader:
        X, y = task                     # shape: (ways * (shots + query), ...)

    hard = FewShotDataLoader(dataset, ways=5, shots=5, sampler='hard',
                             score_fn=per_sample_loss)
    curr = FewShotDataLoader(dataset, ways=5, shots=1, sampler='progressive',
                             schedule={0: 2, 1000: 5})
    ~~~
    """

    def __init__(
            self,
            dataset,
            ways,
            shots,
            query=None,
            num_tasks=-1,
            sampler='balanced',
            cache=False,
            cache_dir=None,
            filter_labels=None,
            **sampler_kwargs
    ):
        if not isinstance(dataset, MetaDataset):
            dataset = MetaDataset(dataset)
        if query is None:
            query = shots
        self.dataset = dataset
        self.ways = ways
        self.shots = shots
        self.query = query
        self.num_tasks = num_tasks
        samples_per_class = shots + query

        self.task_sampler = self._build_sampler(
            sampler, dataset, ways, samples_per_class, filter_labels, sampler_kwargs,
        )
        task_transforms = [
            self.task_sampler,
            LoadData(dataset),
            RemapLabels(dataset),
            ConsecutiveLabels(dataset),
        ]
        taskset = Taskset(
            dataset,
            task_transforms=task_transforms,
            num_tasks=num_tasks,
        )
        if cache or cache_dir is not None:
            taskset = CachedTaskset(taskset, cache_dir=cache_dir)
        self.taskset = taskset

    @staticmethod
    def _build_sampler(sampler, dataset, ways, samples_per_class, filter_labels, kwargs):
        if not isinstance(sampler, str):
            # Assume a ready-made TaskTransform (or callable) selecting classes/shots.
            return sampler
        if sampler == 'balanced':
            return ClassBalancedNWaysKShots(
                dataset,
                n=ways,
                k=samples_per_class,
                replacement=kwargs.get('replacement', False),
                filter_labels=filter_labels,
            )
        if sampler == 'hard':
            if 'score_fn' not in kwargs:
                raise ValueError("sampler='hard' requires a score_fn keyword argument.")
            return HardExampleKShots(
                dataset,
                n=ways,
                k=samples_per_class,
                score_fn=kwargs['score_fn'],
                replacement=kwargs.get('replacement', True),
                temperature=kwargs.get('temperature', 1.0),
                refresh_every=kwargs.get('refresh_every', None),
                filter_labels=filter_labels,
            )
        if sampler == 'progressive':
            if 'schedule' not in kwargs:
                raise ValueError("sampler='progressive' requires a schedule keyword argument.")
            return ProgressiveNWays(
                dataset,
                schedule=kwargs['schedule'],
                k=samples_per_class,
                replacement=kwargs.get('replacement', False),
                filter_labels=filter_labels,
            )
        raise ValueError(
            "Unknown sampler '{0}'. Expected 'balanced', 'hard', 'progressive', or a "
            "TaskTransform instance.".format(sampler)
        )

    def sample(self):
        r"""Returns a single sampled task `(data, labels)`."""
        return self.taskset.sample()

    def __iter__(self):
        return iter(self.taskset)

    def __len__(self):
        return len(self.taskset)
