#!/usr/bin/env python3

r"""
Pure-Python memoization wrapper around a `Taskset`.

Sampling a few-shot task means sampling a task *description* (which classes / samples) and
then materializing it (indexing the dataset, applying per-sample transforms, collating). For
finite tasksets that are iterated many times -- e.g. a fixed validation/test split reused every
epoch -- re-materializing identical tasks is wasteful. `CachedTaskset` memoizes the
materialized `(data, labels)` task by its index, in memory and (optionally) on disk.

Caching is only well-defined for **finite** tasksets (`num_tasks > 0`), where index `i` maps
to a stable, cached task description. For an infinite taskset (`num_tasks == -1`) every access
resamples a brand-new task, so `CachedTaskset` transparently passes through (and warns once).
"""

import os
import warnings

import torch


class CachedTaskset(object):

    r"""
    [[Source]](https://github.com/learnables/learn2learn/blob/master/learn2learn/data/cache.py)

    **Description**

    Wraps a `Taskset` and caches the materialized tasks it produces.

    On first access of task `i` the wrapped taskset builds the task; the result is stored in an
    in-memory dictionary and, if `cache_dir` is given, also written to disk with `torch.save`.
    Subsequent accesses return the cached task (memory first, then disk) without re-running the
    transform pipeline.

    All other attributes are delegated to the wrapped taskset, so a `CachedTaskset` can be used
    wherever a `Taskset` is expected (`len`, iteration, `.sample()`, `.dataset`, ...).

    **Arguments**

    * **taskset** (Taskset) - The taskset whose tasks should be cached.
    * **cache_dir** (str, *optional*, default=None) - Directory for on-disk caching. If None,
        only in-memory caching is used.
    * **prefix** (str, *optional*, default='task') - Filename prefix for on-disk task files.

    **Example**
    ~~~python
    taskset = Taskset(dataset, transforms, num_tasks=600)
    cached = CachedTaskset(taskset, cache_dir='/tmp/l2l_tasks')
    for epoch in range(10):
        for task in cached:          # materialized once, reused thereafter
            X, y = task
    ~~~
    """

    def __init__(self, taskset, cache_dir=None, prefix='task'):
        self.taskset = taskset
        self.cache_dir = cache_dir
        self.prefix = prefix
        self._memory = {}
        self._infinite = getattr(taskset, 'num_tasks', -1) == -1
        self._warned_infinite = False
        if cache_dir is not None:
            os.makedirs(cache_dir, exist_ok=True)

    def _disk_path(self, index):
        return os.path.join(self.cache_dir, '{0}_{1}.pt'.format(self.prefix, index))

    def _warn_infinite_once(self):
        if not self._warned_infinite:
            warnings.warn(
                'CachedTaskset wraps an infinite taskset (num_tasks == -1); tasks are '
                'resampled on every access and cannot be cached. Use a finite taskset to '
                'enable caching.'
            )
            self._warned_infinite = True

    def __getitem__(self, index):
        if self._infinite:
            self._warn_infinite_once()
            return self.taskset[index]
        if index in self._memory:
            return self._memory[index]
        if self.cache_dir is not None:
            path = self._disk_path(index)
            if os.path.exists(path):
                task = torch.load(path)
                self._memory[index] = task
                return task
        task = self.taskset[index]
        self._memory[index] = task
        if self.cache_dir is not None:
            torch.save(task, self._disk_path(index))
        return task

    def __len__(self):
        return len(self.taskset)

    def __iter__(self):
        if self._infinite:
            return iter(self.taskset)
        return (self[i] for i in range(len(self)))

    def sample(self):
        r"""Returns a (possibly cached) task at a random index."""
        if self._infinite:
            self._warn_infinite_once()
            return self.taskset.sample()
        import random
        return self[random.randint(0, len(self) - 1)]

    def clear_memory(self):
        r"""Drops all in-memory cached tasks (on-disk files, if any, are kept)."""
        self._memory = {}

    def __getattr__(self, attr):
        # Delegate unknown attributes (e.g. `dataset`, `num_tasks`) to the wrapped taskset.
        # `__getattr__` is only called when normal lookup fails, so the attributes set in
        # `__init__` are unaffected.
        return getattr(self.__dict__['taskset'], attr)
