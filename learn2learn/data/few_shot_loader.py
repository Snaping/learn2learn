#!/usr/bin/env python3

r"""
Few-shot data loader for meta-learning.

Encapsulates few-shot task construction from any standard ``torch.utils.data.Dataset``,
with support for custom sampling strategies and task caching.
"""

import random
from collections import namedtuple

import torch
from torch.utils.data import Dataset

from learn2learn.data.sampling import UniformSampling, SamplingStrategy
from learn2learn.data.cache import TaskCache

# Import MetaDataset with fallback for when Cython extensions aren't compiled
try:
    from learn2learn.data.meta_dataset import MetaDataset
except ImportError:
    class MetaDataset(Dataset):
        """

        Pure-Python fallback for MetaDataset when Cython extensions aren't compiled.

        Wraps a standard Dataset and builds a label-to-indices mapping for
        efficient class-based sampling.
        """

        def __init__(self, dataset, labels_to_indices=None, indices_to_labels=None):
            self.dataset = dataset
            if labels_to_indices is not None:
                self.labels_to_indices = labels_to_indices
                self.indices_to_labels = indices_to_labels
                self.labels = sorted(labels_to_indices.keys())
            else:
                self.labels_to_indices = {}
                self.indices_to_labels = {}
                self._build_index()
                self.labels = sorted(self.labels_to_indices.keys())

        def _build_index(self):
            for i in range(len(self.dataset)):
                _, label = self.dataset[i]
                if isinstance(label, torch.Tensor):
                    label = label.item()
                if label not in self.labels_to_indices:
                    self.labels_to_indices[label] = []
                self.labels_to_indices[label].append(i)
                self.indices_to_labels[i] = label

        def __getitem__(self, item):
            return self.dataset[item]

        def __len__(self):
            return len(self.dataset)


Task = namedtuple('Task', [
    'support_data',
    'support_labels',
    'query_data',
    'query_labels',
])


class FewShotDataLoader:
    """

    **Description**

    Unified few-shot data loader that wraps any ``torch.utils.data.Dataset``
    and produces task batches with automatic support/query splitting.

    Supports:
    - Custom sampling strategies (uniform, balanced, hard examples, progressive difficulty)
    - LRU task caching to avoid redundant construction
    - Optional device placement for faster training
    - Iteration via ``__iter__`` and random sampling via ``sample()``

    **Arguments**

    * **dataset** (Dataset) - Any standard PyTorch dataset. Will be automatically wrapped
        in ``MetaDataset`` if not already one.
    * **ways** (int, *optional*, default=5) - Number of classes per task (N-way).
    * **shots** (int, *optional*, default=1) - Number of support samples per class (K-shot).
    * **queries** (int, *optional*, default=15) - Number of query samples per class.
    * **num_tasks** (int, *optional*, default=-1) - Total number of tasks per epoch.
        -1 means infinite (sample with replacement).
    * **sampling_strategy** (SamplingStrategy or str, *optional*, default='uniform') -
        Class sampling strategy. Can be a ``SamplingStrategy`` instance or one of:
        ``'uniform'``, ``'balanced'``.
    * **cache_size** (int, *optional*, default=0) - Maximum number of tasks to cache.
        0 disables caching.
    * **device** (torch.device, *optional*, default=None) - Device to place task tensors.
    * **seed** (int, *optional*, default=None) - Random seed for reproducibility.

    **Example**

    ~~~python
    from torchvision.datasets import CIFAR10
    loader = FewShotDataLoader(CIFAR10(root='~/data'), ways=5, shots=5, queries=15)
    for task in loader:
        s_data, s_labels, q_data, q_labels = task
        # train on support, evaluate on query
    ~~~
    """

    def __init__(self, dataset, ways=5, shots=1, queries=15, num_tasks=-1,
                 sampling_strategy='uniform', cache_size=0, device=None, seed=None):
        if seed is not None:
            random.seed(seed)
            torch.manual_seed(seed)

        # Wrap in MetaDataset if needed
        if isinstance(dataset, MetaDataset):
            self.meta_dataset = dataset
        else:
            self.meta_dataset = MetaDataset(dataset)

        self.ways = ways
        self.shots = shots
        self.queries = queries
        self.num_tasks = num_tasks
        self.device = device

        # Set up sampling strategy
        if isinstance(sampling_strategy, str):
            if sampling_strategy == 'uniform':
                self.sampling_strategy = UniformSampling()
            elif sampling_strategy == 'balanced':
                from learn2learn.data.sampling import BalancedSampling
                self.sampling_strategy = BalancedSampling(
                    labels_to_indices=self.meta_dataset.labels_to_indices
                )
            else:
                raise ValueError(f'Unknown sampling strategy: {sampling_strategy}')
        elif isinstance(sampling_strategy, SamplingStrategy):
            self.sampling_strategy = sampling_strategy
        else:
            raise TypeError(
                'sampling_strategy must be a SamplingStrategy instance or a string.'
            )

        # Set up cache
        self.cache = TaskCache(max_size=cache_size) if cache_size > 0 else None

    def sample(self):
        """

        **Description**

        Sample a single random few-shot task.

        **Returns**

        * **task** (Task) - A namedtuple with ``(support_data, support_labels,
            query_data, query_labels)`` tensors.
        """
        cache_key = None
        if self.cache is not None:
            # Use a random key for cache lookup (only useful for deterministic tasks)
            cache_key = id(self)  # fallback

        # Sample classes
        selected_labels = self.sampling_strategy(
            self.meta_dataset.labels, self.ways
        )

        # Collect samples for each class
        samples_per_class = self.shots + self.queries
        all_data = []
        all_labels = []

        for i, label in enumerate(selected_labels):
            indices = self.meta_dataset.labels_to_indices[label]
            if len(indices) < samples_per_class:
                # Sample with replacement if not enough samples
                selected_indices = random.choices(indices, k=samples_per_class)
            else:
                selected_indices = random.sample(indices, samples_per_class)

            for idx in selected_indices:
                data_item, _ = self.meta_dataset[idx]
                all_data.append(data_item)
                all_labels.append(i)  # Remap labels to 0..ways-1

        # Stack into tensors
        if isinstance(all_data[0], torch.Tensor):
            data_tensor = torch.stack(all_data)
        else:
            data_tensor = torch.tensor(all_data)
        labels_tensor = torch.tensor(all_labels, dtype=torch.long)

        # Split into support and query
        n = self.ways * samples_per_class
        support_data = torch.empty(
            (self.ways * self.shots,) + data_tensor.shape[1:],
            dtype=data_tensor.dtype,
        )
        support_labels = torch.empty(
            self.ways * self.shots, dtype=torch.long,
        )
        query_data = torch.empty(
            (self.ways * self.queries,) + data_tensor.shape[1:],
            dtype=data_tensor.dtype,
        )
        query_labels = torch.empty(
            self.ways * self.queries, dtype=torch.long,
        )

        s_idx, q_idx = 0, 0
        samples_per_class = self.shots + self.queries
        for c in range(self.ways):
            start = c * samples_per_class
            # Support samples
            for j in range(self.shots):
                support_data[s_idx] = data_tensor[start + j]
                support_labels[s_idx] = labels_tensor[start + j]
                s_idx += 1
            # Query samples
            for j in range(self.queries):
                query_data[q_idx] = data_tensor[start + self.shots + j]
                query_labels[q_idx] = labels_tensor[start + self.shots + j]
                q_idx += 1

        # Move to device
        if self.device is not None:
            support_data = support_data.to(self.device)
            support_labels = support_labels.to(self.device)
            query_data = query_data.to(self.device)
            query_labels = query_labels.to(self.device)

        task = Task(
            support_data=support_data,
            support_labels=support_labels,
            query_data=query_data,
            query_labels=query_labels,
        )

        if self.cache is not None and cache_key is not None:
            self.cache.put(cache_key, task)

        return task

    def __iter__(self):
        if self.num_tasks == -1:
            # Infinite iterator
            while True:
                yield self.sample()
        else:
            for _ in range(self.num_tasks):
                yield self.sample()

    def __len__(self):
        if self.num_tasks == -1:
            raise TypeError('Cannot get length of infinite FewShotDataLoader.')
        return self.num_tasks

    def get_cache_stats(self):
        """Return cache statistics, or None if caching is disabled."""
        if self.cache is not None:
            return self.cache.stats
        return None

    def clear_cache(self):
        """Clear the task cache."""
        if self.cache is not None:
            self.cache.clear()


class CachedFewShotLoader(FewShotDataLoader):
    """

    **Description**

    A ``FewShotDataLoader`` with deterministic task caching.

    Pre-generates and caches a fixed set of tasks, enabling reproducible
    evaluation and faster iteration over the same task set.

    **Arguments**

    * **dataset** (Dataset) - PyTorch dataset.
    * **ways** (int) - Number of classes per task.
    * **shots** (int) - Support samples per class.
    * **queries** (int) - Query samples per class.
    * **num_tasks** (int) - Number of tasks to pre-generate and cache.
    * **cache_dir** (str, *optional*) - Directory for disk cache persistence.
    * **sampling_strategy** - Sampling strategy.
    * **device** - Device for tensors.
    * **seed** - Random seed.

    **Example**

    ~~~python
    loader = CachedFewShotLoader(dataset, ways=5, shots=5, queries=15, num_tasks=1000)
    # First epoch: tasks are generated and cached
    # Second epoch: same tasks are returned from cache
    ~~~
    """

    def __init__(self, dataset, ways=5, shots=1, queries=15, num_tasks=100,
                 cache_dir=None, sampling_strategy='uniform', device=None, seed=None):
        super().__init__(
            dataset=dataset,
            ways=ways,
            shots=shots,
            queries=queries,
            num_tasks=num_tasks,
            sampling_strategy=sampling_strategy,
            cache_size=0,  # We manage our own cache
            device=device,
            seed=seed,
        )
        self._num_tasks = num_tasks
        self._tasks = []
        self._cache_dir = cache_dir
        self._disk_cache = None

        if cache_dir is not None:
            from learn2learn.data.cache import DiskCache
            self._disk_cache = DiskCache(cache_dir, max_size=num_tasks)

        # Pre-generate tasks
        self._populate_cache()

    def _populate_cache(self):
        """Generate and cache all tasks."""
        if self._disk_cache is not None:
            # Try loading from disk first
            for i in range(self._num_tasks):
                task = self._disk_cache.get(i)
                if task is not None:
                    self._tasks.append(task)
                else:
                    task = super().sample()
                    self._tasks.append(task)
                    self._disk_cache.put(i, task)
        else:
            for _ in range(self._num_tasks):
                self._tasks.append(super().sample())

    def sample(self):
        """Return a random task from the cache."""
        return random.choice(self._tasks)

    def __iter__(self):
        for task in self._tasks:
            yield task

    def __len__(self):
        return self._num_tasks

    def regenerate(self):
        """Discard cached tasks and regenerate new ones."""
        self._tasks.clear()
        if self._disk_cache is not None:
            self._disk_cache.clear()
        self._populate_cache()
