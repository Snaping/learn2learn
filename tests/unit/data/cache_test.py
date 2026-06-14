#!/usr/bin/env python3

import os
import shutil
import tempfile
import unittest
import warnings

import torch
from torch.utils.data import TensorDataset

from learn2learn.data import MetaDataset, Taskset, CachedTaskset
from learn2learn.data.transforms import NWays, KShots, LoadData

NUM_CLASSES = 10
PER_CLASS = 40
FEATURES = 16


def balanced_metadataset():
    data = torch.randn(NUM_CLASSES * PER_CLASS, FEATURES)
    labels = torch.arange(NUM_CLASSES).repeat_interleave(PER_CLASS)
    return MetaDataset(TensorDataset(data, labels))


def make_taskset(dataset, num_tasks=10):
    return Taskset(
        dataset,
        task_transforms=[
            NWays(dataset, n=3),
            KShots(dataset, k=2),
            LoadData(dataset),
        ],
        num_tasks=num_tasks,
    )


class TestCachedTaskset(unittest.TestCase):

    def test_memory_cache_returns_same_object(self):
        dataset = balanced_metadataset()
        cached = CachedTaskset(make_taskset(dataset))
        a = cached[0]
        b = cached[0]
        self.assertIs(a, b)

    def test_len_and_iteration(self):
        dataset = balanced_metadataset()
        cached = CachedTaskset(make_taskset(dataset, num_tasks=10))
        self.assertEqual(len(cached), 10)
        self.assertEqual(len(list(cached)), 10)

    def test_attribute_delegation(self):
        dataset = balanced_metadataset()
        taskset = make_taskset(dataset, num_tasks=10)
        cached = CachedTaskset(taskset)
        self.assertEqual(cached.num_tasks, 10)
        self.assertIs(cached.dataset, dataset)

    def test_clear_memory_forces_rebuild(self):
        dataset = balanced_metadataset()
        cached = CachedTaskset(make_taskset(dataset))
        a = cached[0]
        cached.clear_memory()
        b = cached[0]
        self.assertIsNot(a, b)

    def test_disk_roundtrip(self):
        dataset = balanced_metadataset()
        cache_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, cache_dir, ignore_errors=True)

        cached = CachedTaskset(make_taskset(dataset, num_tasks=5), cache_dir=cache_dir)
        a = cached[0]
        self.assertTrue(os.path.exists(os.path.join(cache_dir, 'task_0.pt')))

        # A fresh taskset sharing the cache directory loads task 0 from disk.
        cached2 = CachedTaskset(make_taskset(dataset, num_tasks=5), cache_dir=cache_dir)
        b = cached2[0]
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertTrue(torch.equal(a[1], b[1]))

    def test_infinite_taskset_passthrough(self):
        dataset = balanced_metadataset()
        cached = CachedTaskset(make_taskset(dataset, num_tasks=-1))
        self.assertTrue(cached._infinite)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            a = cached[0]
            b = cached[0]
        self.assertIsNot(a, b)


if __name__ == '__main__':
    unittest.main()
