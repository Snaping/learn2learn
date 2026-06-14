#!/usr/bin/env python3

import unittest

import torch
from torch.utils.data import TensorDataset

from learn2learn.data import FewShotDataLoader, CachedTaskset, partition_task

NUM_CLASSES = 12
PER_CLASS = 40
FEATURES = 16
WAYS = 5
SHOTS = 1
QUERY = 3
NUM_TASKS = 20


def balanced_dataset():
    data = torch.randn(NUM_CLASSES * PER_CLASS, FEATURES)
    labels = torch.arange(NUM_CLASSES).repeat_interleave(PER_CLASS)
    return TensorDataset(data, labels)


class TestFewShotDataLoader(unittest.TestCase):

    def test_task_shape_and_balance(self):
        loader = FewShotDataLoader(
            balanced_dataset(), ways=WAYS, shots=SHOTS, query=QUERY, num_tasks=NUM_TASKS,
        )
        for task in loader:
            X, y = task
            self.assertEqual(X.size(0), WAYS * (SHOTS + QUERY))
            bins = y.bincount()
            self.assertEqual(int((bins > 0).sum()), WAYS)
            counts = bins[bins > 0]
            self.assertTrue(bool((counts == SHOTS + QUERY).all()))

    def test_len(self):
        loader = FewShotDataLoader(
            balanced_dataset(), ways=WAYS, shots=SHOTS, query=QUERY, num_tasks=NUM_TASKS,
        )
        self.assertEqual(len(loader), NUM_TASKS)

    def test_sample(self):
        loader = FewShotDataLoader(
            balanced_dataset(), ways=WAYS, shots=SHOTS, query=QUERY, num_tasks=NUM_TASKS,
        )
        X, y = loader.sample()
        self.assertEqual(X.size(0), WAYS * (SHOTS + QUERY))

    def test_partition_split(self):
        loader = FewShotDataLoader(
            balanced_dataset(), ways=WAYS, shots=SHOTS, query=QUERY, num_tasks=NUM_TASKS,
        )
        X, y = loader.sample()
        (xs, ys), (xq, yq) = partition_task(X, y, shots=loader.shots)
        self.assertEqual(xs.size(0), WAYS * SHOTS)
        self.assertEqual(xq.size(0), WAYS * QUERY)

    def test_query_defaults_to_shots(self):
        loader = FewShotDataLoader(
            balanced_dataset(), ways=WAYS, shots=2, num_tasks=NUM_TASKS,
        )
        X, y = loader.sample()
        self.assertEqual(X.size(0), WAYS * 4)

    def test_hard_sampler(self):
        loader = FewShotDataLoader(
            balanced_dataset(), ways=WAYS, shots=SHOTS, query=QUERY,
            num_tasks=NUM_TASKS, sampler='hard', score_fn=lambda i: 1.0,
        )
        X, y = loader.sample()
        self.assertEqual(X.size(0), WAYS * (SHOTS + QUERY))

    def test_progressive_sampler_keeps_balance(self):
        loader = FewShotDataLoader(
            balanced_dataset(), ways=WAYS, shots=SHOTS, query=QUERY,
            num_tasks=NUM_TASKS, sampler='progressive', schedule=[2, 3, 5],
        )
        for task in loader:
            X, y = task
            bins = y.bincount()
            counts = bins[bins > 0]
            self.assertTrue(bool((counts == SHOTS + QUERY).all()))

    def test_unknown_sampler_raises(self):
        with self.assertRaises(ValueError):
            FewShotDataLoader(balanced_dataset(), ways=WAYS, shots=SHOTS, sampler='nope')

    def test_hard_requires_score_fn(self):
        with self.assertRaises(ValueError):
            FewShotDataLoader(balanced_dataset(), ways=WAYS, shots=SHOTS, sampler='hard')

    def test_cache_wraps_taskset(self):
        loader = FewShotDataLoader(
            balanced_dataset(), ways=WAYS, shots=SHOTS, query=QUERY,
            num_tasks=NUM_TASKS, cache=True,
        )
        self.assertTrue(isinstance(loader.taskset, CachedTaskset))
        a = loader.taskset[0]
        b = loader.taskset[0]
        self.assertIs(a, b)


if __name__ == '__main__':
    unittest.main()
