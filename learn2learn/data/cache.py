#!/usr/bin/env python3

r"""
Task caching mechanism for few-shot data loading.

Provides an LRU cache to avoid redundant task construction, with optional
disk persistence for long-running experiments.
"""

import os
import pickle
import hashlib
from collections import OrderedDict


class TaskCache:
    """

    **Description**

    LRU (Least Recently Used) cache for few-shot tasks.

    Stores constructed tasks in memory with a configurable maximum size.
    When the cache is full, the least recently used task is evicted.

    **Arguments**

    * **max_size** (int, *optional*, default=1000) - Maximum number of tasks to cache.
        Set to 0 or negative for unlimited cache.

    **Example**

    ~~~python
    cache = TaskCache(max_size=500)
    task = cache.get(key)
    if task is None:
        task = build_task(key)
        cache.put(key, task)
    ~~~
    """

    def __init__(self, max_size=1000):
        self.max_size = max_size if max_size > 0 else float('inf')
        self._cache = OrderedDict()
        self._hits = 0
        self._misses = 0

    def get(self, key):
        """
        Retrieve a task from the cache.

        **Arguments**

        * **key** (hashable) - Cache key.

        **Returns**

        * **task** or None - The cached task, or None if not found.
        """
        if key in self._cache:
            self._hits += 1
            # Move to end (most recently used)
            self._cache.move_to_end(key)
            return self._cache[key]
        self._misses += 1
        return None

    def put(self, key, task):
        """
        Store a task in the cache.

        If the cache is full, evicts the least recently used entry.

        **Arguments**

        * **key** (hashable) - Cache key.
        * **task** - The task to cache.
        """
        if key in self._cache:
            self._cache.move_to_end(key)
            self._cache[key] = task
        else:
            if len(self._cache) >= self.max_size:
                # Evict least recently used
                self._cache.popitem(last=False)
            self._cache[key] = task

    def clear(self):
        """Clear all cached tasks and reset statistics."""
        self._cache.clear()
        self._hits = 0
        self._misses = 0

    @property
    def size(self):
        """Current number of cached tasks."""
        return len(self._cache)

    @property
    def hit_rate(self):
        """Cache hit rate as a fraction."""
        total = self._hits + self._misses
        if total == 0:
            return 0.0
        return self._hits / total

    @property
    def stats(self):
        """Return cache statistics."""
        return {
            'size': self.size,
            'hits': self._hits,
            'misses': self._misses,
            'hit_rate': self.hit_rate,
        }

    def __contains__(self, key):
        return key in self._cache

    def __len__(self):
        return len(self._cache)


class DiskCache:
    """

    **Description**

    Disk-persistent cache for few-shot tasks.

    Stores tasks as pickled files on disk. Useful for caching across
    sessions or for very large datasets that don't fit in memory.

    **Arguments**

    * **cache_dir** (str) - Directory for cache files.
    * **max_size** (int, *optional*, default=10000) - Maximum number of files.

    **Example**

    ~~~python
    cache = DiskCache(cache_dir='./task_cache', max_size=5000)
    task = cache.get(key)
    if task is None:
        task = build_task(key)
        cache.put(key, task)
    ~~~
    """

    def __init__(self, cache_dir, max_size=10000):
        self.cache_dir = cache_dir
        self.max_size = max_size
        os.makedirs(cache_dir, exist_ok=True)

    def _key_to_path(self, key):
        key_str = str(key)
        key_hash = hashlib.md5(key_str.encode()).hexdigest()
        return os.path.join(self.cache_dir, f'{key_hash}.pkl')

    def get(self, key):
        """Retrieve a task from disk cache."""
        path = self._key_to_path(key)
        if os.path.exists(path):
            try:
                with open(path, 'rb') as f:
                    return pickle.load(f)
            except (pickle.UnpicklingError, EOFError):
                return None
        return None

    def put(self, key, task):
        """Store a task to disk cache."""
        # Evict oldest files if needed
        files = sorted(
            [os.path.join(self.cache_dir, f) for f in os.listdir(self.cache_dir) if f.endswith('.pkl')],
            key=os.path.getmtime,
        )
        while len(files) >= self.max_size:
            os.remove(files.pop(0))

        path = self._key_to_path(key)
        with open(path, 'wb') as f:
            pickle.dump(task, f)

    def clear(self):
        """Clear all cached files."""
        if os.path.exists(self.cache_dir):
            for f in os.listdir(self.cache_dir):
                if f.endswith('.pkl'):
                    os.remove(os.path.join(self.cache_dir, f))

    def __contains__(self, key):
        return os.path.exists(self._key_to_path(key))


class TwoLevelCache:
    """

    **Description**

    Two-level cache combining in-memory LRU cache (L1) with disk persistence (L2).

    Fast access from memory with fallback to disk for cache misses.

    **Arguments**

    * **max_memory_size** (int, *optional*, default=1000) - L1 cache size.
    * **cache_dir** (str, *optional*, default=None) - L2 cache directory.
        If None, disk caching is disabled.
    * **max_disk_size** (int, *optional*, default=10000) - L2 cache size.

    **Example**

    ~~~python
    cache = TwoLevelCache(max_memory_size=500, cache_dir='./task_cache')
    task = cache.get(key)
    if task is None:
        task = build_task(key)
        cache.put(key, task)
    ~~~
    """

    def __init__(self, max_memory_size=1000, cache_dir=None, max_disk_size=10000):
        self.l1 = TaskCache(max_size=max_memory_size)
        self.l2 = DiskCache(cache_dir, max_size=max_disk_size) if cache_dir else None

    def get(self, key):
        # Try L1 first
        task = self.l1.get(key)
        if task is not None:
            return task
        # Try L2
        if self.l2 is not None:
            task = self.l2.get(key)
            if task is not None:
                # Promote to L1
                self.l1.put(key, task)
                return task
        return None

    def put(self, key, task):
        self.l1.put(key, task)
        if self.l2 is not None:
            self.l2.put(key, task)

    def clear(self):
        self.l1.clear()
        if self.l2 is not None:
            self.l2.clear()

    @property
    def stats(self):
        return self.l1.stats
