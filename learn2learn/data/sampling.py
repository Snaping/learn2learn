#!/usr/bin/env python3

r"""
Additional task-sampling strategies, implemented as pure-Python `TaskTransform`s.

These complement the (Cython) transforms in `learn2learn.data.transforms`
(`NWays`, `KShots`, `FusedNWaysKShots`, ...). Each strategy subclasses the Cython
`TaskTransform` base from pure Python -- exactly as `LoadData` / `RemapLabels` do -- so it
plugs into a `Taskset` transform chain without recompilation:

    taskset = Taskset(
        dataset,
        task_transforms=[
            ClassBalancedNWaysKShots(dataset, n=5, k=1),  # picks classes + shots
            LoadData(dataset),
            RemapLabels(dataset),
            ConsecutiveLabels(dataset),
        ],
        num_tasks=-1,
    )

Each strategy is designed to be the **first** transform in the chain: when the chain starts,
`Taskset` calls the transform with `None`, which routes to `new_task()` and builds a fresh
task description from the dataset's `labels_to_indices`. They also support being applied to an
existing task description (sub-sampling it), preserving any transforms already attached to the
surviving `DataDescription`s.
"""

import collections
import random

import numpy as np

from .transforms import TaskTransform
from .task_dataset import DataDescription


def _copy_description(data_description, index=None):
    r"""Make a fresh `DataDescription` that carries over the upstream `transforms`.

    Used when a strategy selects an existing sample (possibly more than once): returning
    independent objects avoids aliasing the same `transforms` list across duplicated picks.
    """
    new_dd = DataDescription(data_description.index if index is None else index)
    new_dd.transforms = list(data_description.transforms)
    return new_dd


class ClassBalancedNWaysKShots(TaskTransform):

    r"""
    [[Source]](https://github.com/learnables/learn2learn/blob/master/learn2learn/data/sampling.py)

    **Description**

    Samples `n` classes and *exactly* `k` samples per class, guaranteeing a perfectly
    class-balanced task. Unlike `FusedNWaysKShots`, an explicit, informative error is raised
    when a selected class has fewer than `k` samples (and `replacement=False`), rather than
    failing deep inside `random.sample`.

    **Arguments**

    * **dataset** (MetaDataset) - The dataset to sample from (exposes `labels`,
        `labels_to_indices`, `indices_to_labels`).
    * **n** (int, *optional*, default=5) - Number of classes (ways) per task.
    * **k** (int, *optional*, default=1) - Number of samples (shots) per class.
    * **replacement** (bool, *optional*, default=False) - Sample shots with replacement.
    * **filter_labels** (list, *optional*, default=None) - Restrict sampling to these labels.
        Defaults to all labels in the dataset.

    **Example**
    ~~~python
    transform = ClassBalancedNWaysKShots(dataset, n=5, k=1)
    taskset = Taskset(dataset, [transform, LoadData(dataset)], num_tasks=-1)
    ~~~
    """

    def __init__(self, dataset, n=5, k=1, replacement=False, filter_labels=None):
        super(ClassBalancedNWaysKShots, self).__init__(dataset)
        self.n = n
        self.k = k
        self.replacement = replacement
        if filter_labels is None:
            filter_labels = list(dataset.labels)
        self.filter_labels = filter_labels

    def _sample_from(self, indices, label):
        if self.replacement:
            return [random.choice(indices) for _ in range(self.k)]
        if len(indices) < self.k:
            raise ValueError(
                'ClassBalancedNWaysKShots: class {0} has only {1} samples but k={2} '
                'were requested (set replacement=True to allow repeats).'.format(
                    label, len(indices), self.k,
                )
            )
        return random.sample(indices, k=self.k)

    def _check_ways(self, num_available):
        if self.n > num_available:
            raise ValueError(
                'ClassBalancedNWaysKShots: requested n={0} classes but only {1} are '
                'available.'.format(self.n, num_available)
            )

    def new_task(self):
        self._check_ways(len(self.filter_labels))
        selected = random.sample(self.filter_labels, k=self.n)
        task_description = []
        for label in selected:
            indices = self.dataset.labels_to_indices[label]
            for idx in self._sample_from(list(indices), label):
                task_description.append(DataDescription(idx))
        return task_description

    def __call__(self, task_description):
        if task_description is None:
            return self.new_task()
        by_label = collections.defaultdict(list)
        for dd in task_description:
            by_label[self.dataset.indices_to_labels[dd.index]].append(dd)
        self._check_ways(len(by_label))
        selected = random.sample(list(by_label.keys()), k=self.n)
        result = []
        for label in selected:
            dds = by_label[label]
            if self.replacement:
                chosen = [random.choice(dds) for _ in range(self.k)]
            else:
                if len(dds) < self.k:
                    raise ValueError(
                        'ClassBalancedNWaysKShots: class {0} has only {1} samples in the '
                        'task description but k={2} were requested.'.format(
                            label, len(dds), self.k,
                        )
                    )
                chosen = random.sample(dds, k=self.k)
            seen = set()
            for dd in chosen:
                if id(dd) in seen:
                    result.append(_copy_description(dd))
                else:
                    seen.add(id(dd))
                    result.append(dd)
        return result


class HardExampleKShots(TaskTransform):

    r"""
    [[Source]](https://github.com/learnables/learn2learn/blob/master/learn2learn/data/sampling.py)

    **Description**

    Samples `n` classes uniformly, but draws the `k` shots within each class *weighted by a
    difficulty score* (hard-example mining). The per-sample difficulty is given by a
    `score_fn(index) -> float`; higher scores are sampled more often. Scores are turned into
    sampling probabilities via a temperature-controlled softmax over each class's samples.

    A common `score_fn` is a model's per-sample loss; because that can be expensive, scores
    are cached and (optionally) refreshed every `refresh_every` tasks, or on demand via
    `refresh_scores()`.

    **Arguments**

    * **dataset** (MetaDataset) - The dataset to sample from.
    * **n** (int, *optional*, default=5) - Number of classes (ways) per task.
    * **k** (int, *optional*, default=1) - Number of samples (shots) per class.
    * **score_fn** (callable) - `score_fn(index) -> float`; the difficulty of a sample. Higher
        means more likely to be sampled.
    * **replacement** (bool, *optional*, default=True) - Sample shots with replacement (the
        usual setting for hard mining; falls back to True automatically when a class has fewer
        than `k` samples).
    * **temperature** (float, *optional*, default=1.0) - Softmax temperature. Lower values
        concentrate sampling on the hardest examples; higher values approach uniform.
    * **refresh_every** (int, *optional*, default=None) - Recompute (clear) the score cache
        every this-many tasks. None keeps scores cached indefinitely.
    * **filter_labels** (list, *optional*, default=None) - Restrict sampling to these labels.

    **Example**
    ~~~python
    # score_fn returns the model's loss on each sample (computed elsewhere)
    transform = HardExampleKShots(dataset, n=5, k=5, score_fn=per_sample_loss)
    taskset = Taskset(dataset, [transform, LoadData(dataset)], num_tasks=-1)
    ~~~
    """

    def __init__(
            self,
            dataset,
            n=5,
            k=1,
            score_fn=None,
            replacement=True,
            temperature=1.0,
            refresh_every=None,
            filter_labels=None,
    ):
        super(HardExampleKShots, self).__init__(dataset)
        if score_fn is None:
            raise ValueError('HardExampleKShots requires a score_fn(index) -> float.')
        self.n = n
        self.k = k
        self.score_fn = score_fn
        self.replacement = replacement
        self.temperature = temperature
        self.refresh_every = refresh_every
        if filter_labels is None:
            filter_labels = list(dataset.labels)
        self.filter_labels = filter_labels
        self._scores = {}
        self._calls = 0

    def refresh_scores(self):
        r"""Clears the score cache so `score_fn` is re-evaluated on next use."""
        self._scores = {}

    def _score(self, index):
        if index not in self._scores:
            self._scores[index] = float(self.score_fn(index))
        return self._scores[index]

    def _maybe_refresh(self):
        if self.refresh_every is not None and self._calls % self.refresh_every == 0:
            self.refresh_scores()
        self._calls += 1

    def _probabilities(self, indices):
        scores = np.array([self._score(i) for i in indices], dtype=np.float64)
        scores = scores / max(self.temperature, 1e-12)
        scores = scores - scores.max()
        probs = np.exp(scores)
        total = probs.sum()
        if total <= 0 or not np.isfinite(total):
            return np.full(len(indices), 1.0 / len(indices))
        return probs / total

    def _weighted_pick(self, indices):
        probs = self._probabilities(indices)
        replace = self.replacement or len(indices) < self.k
        positions = np.random.choice(len(indices), size=self.k, replace=replace, p=probs)
        return [indices[p] for p in positions]

    def new_task(self):
        self._maybe_refresh()
        if self.n > len(self.filter_labels):
            raise ValueError(
                'HardExampleKShots: requested n={0} classes but only {1} are '
                'available.'.format(self.n, len(self.filter_labels))
            )
        selected = random.sample(self.filter_labels, k=self.n)
        task_description = []
        for label in selected:
            indices = list(self.dataset.labels_to_indices[label])
            for idx in self._weighted_pick(indices):
                task_description.append(DataDescription(idx))
        return task_description

    def __call__(self, task_description):
        if task_description is None:
            return self.new_task()
        self._maybe_refresh()
        by_label = collections.defaultdict(list)
        for dd in task_description:
            by_label[self.dataset.indices_to_labels[dd.index]].append(dd)
        if self.n > len(by_label):
            raise ValueError(
                'HardExampleKShots: requested n={0} classes but only {1} present in the '
                'task description.'.format(self.n, len(by_label))
            )
        selected = random.sample(list(by_label.keys()), k=self.n)
        result = []
        for label in selected:
            dds = by_label[label]
            index_to_dd = {}
            for dd in dds:
                index_to_dd.setdefault(dd.index, dd)
            indices = list(index_to_dd.keys())
            for picked_index in self._weighted_pick(indices):
                result.append(_copy_description(index_to_dd[picked_index]))
        return result


class ProgressiveNWays(TaskTransform):

    r"""
    [[Source]](https://github.com/learnables/learn2learn/blob/master/learn2learn/data/sampling.py)

    **Description**

    Curriculum sampler whose number of ways grows over time according to a `schedule`. An
    internal step counter advances by one each time a task is produced, and the schedule maps
    that step to the current number of classes.

    Intended for streaming use (`num_tasks=-1`), where every requested task is freshly
    resampled and therefore reflects the current curriculum step. (With a finite, cached
    `Taskset`, task descriptions are sampled once and reused, so the curriculum would only
    advance while tasks are first materialized.)

    The `schedule` may be:

    * a **callable** `schedule(step) -> int`;
    * a **dict** `{step_threshold: ways}` (the ways for the largest threshold `<= step`);
    * a **sequence** `[ways_0, ways_1, ...]` (indexed by step, clamped to the last entry).

    The resulting ways is always clamped to `[1, len(filter_labels)]`.

    **Arguments**

    * **dataset** (MetaDataset) - The dataset to sample from.
    * **schedule** (callable | dict | sequence) - Maps a step to the number of ways.
    * **k** (int, *optional*, default=None) - Shots per class. If None, all samples of each
        selected class are kept (combine with a downstream `KShots`).
    * **replacement** (bool, *optional*, default=False) - Sample shots with replacement (only
        relevant when `k` is not None).
    * **filter_labels** (list, *optional*, default=None) - Restrict sampling to these labels.

    **Example**
    ~~~python
    # 2-way for the first 1000 tasks, then 5-way thereafter
    schedule = {0: 2, 1000: 5}
    transform = ProgressiveNWays(dataset, schedule=schedule, k=1)
    taskset = Taskset(dataset, [transform, LoadData(dataset)], num_tasks=-1)
    ~~~
    """

    def __init__(self, dataset, schedule, k=None, replacement=False, filter_labels=None):
        super(ProgressiveNWays, self).__init__(dataset)
        self.schedule = schedule
        self.k = k
        self.replacement = replacement
        if filter_labels is None:
            filter_labels = list(dataset.labels)
        self.filter_labels = filter_labels
        self._step = 0

    def reset(self):
        r"""Resets the curriculum step counter to 0."""
        self._step = 0

    def set_step(self, step):
        r"""Sets the curriculum step counter explicitly."""
        self._step = step

    def current_ways(self, step=None):
        r"""Returns the number of ways for `step` (defaults to the internal counter)."""
        step = self._step if step is None else step
        schedule = self.schedule
        if callable(schedule):
            ways = int(schedule(step))
        elif isinstance(schedule, dict):
            applicable = [threshold for threshold in schedule if threshold <= step]
            if applicable:
                ways = int(schedule[max(applicable)])
            else:
                ways = int(schedule[min(schedule)])
        else:
            sequence = list(schedule)
            ways = int(sequence[min(step, len(sequence) - 1)])
        return max(1, min(ways, len(self.filter_labels)))

    def _pick_shots(self, items):
        if self.k is None:
            return list(items)
        if self.replacement:
            return [random.choice(items) for _ in range(self.k)]
        return random.sample(items, k=min(self.k, len(items)))

    def new_task(self):
        ways = self.current_ways()
        self._step += 1
        selected = random.sample(self.filter_labels, k=ways)
        task_description = []
        for label in selected:
            indices = list(self.dataset.labels_to_indices[label])
            for idx in self._pick_shots(indices):
                task_description.append(DataDescription(idx))
        return task_description

    def __call__(self, task_description):
        if task_description is None:
            return self.new_task()
        ways = self.current_ways()
        self._step += 1
        by_label = collections.defaultdict(list)
        for dd in task_description:
            by_label[self.dataset.indices_to_labels[dd.index]].append(dd)
        ways = min(ways, len(by_label))
        selected = random.sample(list(by_label.keys()), k=ways)
        result = []
        for label in selected:
            chosen = self._pick_shots(by_label[label])
            seen = set()
            for dd in chosen:
                if id(dd) in seen:
                    result.append(_copy_description(dd))
                else:
                    seen.add(id(dd))
                    result.append(dd)
        return result
