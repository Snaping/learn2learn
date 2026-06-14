#!/usr/bin/env python3

import unittest

import torch
from torch.utils.data import TensorDataset

from learn2learn.data import MetaDataset, Taskset
from learn2learn.data.transforms import LoadData
from learn2learn.data.sampling import (
    ClassBalancedNWaysKShots,
    HardExampleKShots,
    ProgressiveNWays,
)

NUM_CLASSES = 10
PER_CLASS = 40
FEATURES = 16
NUM_TASKS = 20


def balanced_metadataset():
    data = torch.randn(NUM_CLASSES * PER_CLASS, FEATURES)
    labels = torch.arange(NUM_CLASSES).repeat_interleave(PER_CLASS)
    return MetaDataset(TensorDataset(data, labels))


def ways_in(dataset, description):
    return len(set(dataset.indices_to_labels[dd.index] for dd in description))


class TestClassBalancedNWaysKShots(unittest.TestCase):

    def test_balance(self):
        dataset = balanced_metadataset()
        for ways in [2, 5]:
            for shots in [1, 3]:
                taskset = Taskset(
                    dataset,
                    task_transforms=[
                        ClassBalancedNWaysKShots(dataset, n=ways, k=shots),
                        LoadData(dataset),
                    ],
                    num_tasks=NUM_TASKS,
                )
                for task in taskset:
                    bins = task[1].bincount()
                    self.assertEqual(int((bins == shots).sum()), ways)
                    self.assertEqual(task[1].numel(), ways * shots)

    def test_raises_when_insufficient_without_replacement(self):
        dataset = balanced_metadataset()
        taskset = Taskset(
            dataset,
            task_transforms=[ClassBalancedNWaysKShots(dataset, n=2, k=PER_CLASS + 5)],
            num_tasks=NUM_TASKS,
        )
        with self.assertRaises(ValueError):
            taskset.sample()

    def test_replacement_allows_large_k(self):
        dataset = balanced_metadataset()
        k = PER_CLASS + 5
        taskset = Taskset(
            dataset,
            task_transforms=[
                ClassBalancedNWaysKShots(dataset, n=2, k=k, replacement=True),
                LoadData(dataset),
            ],
            num_tasks=NUM_TASKS,
        )
        task = taskset.sample()
        self.assertEqual(task[1].numel(), 2 * k)


class TestHardExampleKShots(unittest.TestCase):

    def test_requires_score_fn(self):
        dataset = balanced_metadataset()
        with self.assertRaises(ValueError):
            HardExampleKShots(dataset, n=2, k=1)

    def test_shapes(self):
        dataset = balanced_metadataset()
        ways, shots = 4, 2
        taskset = Taskset(
            dataset,
            task_transforms=[
                HardExampleKShots(dataset, n=ways, k=shots,
                                  score_fn=lambda i: 1.0, replacement=True),
                LoadData(dataset),
            ],
            num_tasks=NUM_TASKS,
        )
        for task in taskset:
            bins = task[1].bincount()
            self.assertEqual(int((bins > 0).sum()), ways)
            self.assertEqual(task[1].numel(), ways * shots)

    def test_refresh_scores_clears_cache(self):
        dataset = balanced_metadataset()
        hard = HardExampleKShots(dataset, n=2, k=1, score_fn=lambda i: float(i))
        hard._score(0)
        self.assertEqual(len(hard._scores), 1)
        hard.refresh_scores()
        self.assertEqual(len(hard._scores), 0)

    def test_weighting_concentrates_on_hard_examples(self):
        dataset = balanced_metadataset()
        hard_index = dataset.labels_to_indices[0][0]

        def score(i):
            return 100.0 if i == hard_index else 0.0

        transform = HardExampleKShots(
            dataset, n=1, k=50, score_fn=score, temperature=0.01,
            replacement=True, filter_labels=[0],
        )
        description = transform(None)
        indices = [dd.index for dd in description]
        self.assertGreater(indices.count(hard_index), 40)


class TestProgressiveNWays(unittest.TestCase):

    def test_dict_schedule(self):
        dataset = balanced_metadataset()
        transform = ProgressiveNWays(dataset, schedule={0: 2, 2: 4}, k=1)
        self.assertEqual(ways_in(dataset, transform(None)), 2)  # step 0
        self.assertEqual(ways_in(dataset, transform(None)), 2)  # step 1
        self.assertEqual(ways_in(dataset, transform(None)), 4)  # step 2

    def test_sequence_schedule_clamps(self):
        dataset = balanced_metadataset()
        transform = ProgressiveNWays(dataset, schedule=[1, 3], k=1)
        self.assertEqual(ways_in(dataset, transform(None)), 1)
        self.assertEqual(ways_in(dataset, transform(None)), 3)
        self.assertEqual(ways_in(dataset, transform(None)), 3)  # clamped

    def test_callable_schedule(self):
        dataset = balanced_metadataset()
        transform = ProgressiveNWays(dataset, schedule=lambda s: 2 if s < 1 else 5, k=1)
        self.assertEqual(ways_in(dataset, transform(None)), 2)
        self.assertEqual(ways_in(dataset, transform(None)), 5)

    def test_reset(self):
        dataset = balanced_metadataset()
        transform = ProgressiveNWays(dataset, schedule=[2, 5], k=1)
        transform(None)
        transform(None)
        transform.reset()
        self.assertEqual(ways_in(dataset, transform(None)), 2)

    def test_integration_keeps_balance(self):
        dataset = balanced_metadataset()
        taskset = Taskset(
            dataset,
            task_transforms=[
                ProgressiveNWays(dataset, schedule={0: 2, 5: 3}, k=2),
                LoadData(dataset),
            ],
            num_tasks=NUM_TASKS,
        )
        for task in taskset:
            bins = task[1].bincount()
            counts = bins[bins > 0]
            self.assertTrue(bool((counts == 2).all()))
            self.assertIn(int((bins > 0).sum()), (2, 3))


if __name__ == '__main__':
    unittest.main()
