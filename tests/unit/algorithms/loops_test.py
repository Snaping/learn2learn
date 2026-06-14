#!/usr/bin/env python3

import unittest

import torch
import torch.nn.functional as F

from learn2learn.algorithms import (
    MAML,
    fast_adapt,
    GradientInnerLoop,
    GradientOuterLoop,
)
from learn2learn.algorithms.loops import _support_query_split

INPUT_SIZE = 8
WAYS = 3
SHOTS = 1
QUERIES = 2
EPSILON = 1e-5


def make_batch():
    # Contiguous per-class blocks of (SHOTS + QUERIES) samples.
    block = SHOTS + QUERIES
    data = torch.randn(WAYS * block, INPUT_SIZE)
    labels = torch.arange(WAYS).repeat_interleave(block)
    return data, labels


def make_model():
    model = torch.nn.Sequential(torch.nn.Linear(INPUT_SIZE, WAYS))
    return MAML(model, lr=0.5)


class TestLoops(unittest.TestCase):

    def test_support_query_split(self):
        support, query = _support_query_split(WAYS * (SHOTS + QUERIES), WAYS, SHOTS, QUERIES)
        self.assertEqual(int(support.sum()), WAYS * SHOTS)
        self.assertEqual(int(query.sum()), WAYS * QUERIES)
        # Support and query are disjoint and cover everything.
        self.assertEqual(int((support & query).sum()), 0)
        self.assertEqual(int((support | query).sum()), WAYS * (SHOTS + QUERIES))

    def test_fast_adapt_returns_error_and_accuracy(self):
        maml = make_model()
        batch = make_batch()
        error, acc = fast_adapt(
            batch, maml.clone(), F.cross_entropy, adaptation_steps=1,
            shots=SHOTS, ways=WAYS, queries=QUERIES,
        )
        self.assertTrue(torch.is_tensor(error))
        self.assertTrue(error.requires_grad)
        self.assertTrue(0.0 <= acc.item() <= 1.0)
        error.backward()
        for p in maml.parameters():
            self.assertTrue(p.grad is not None)

    def test_gradient_inner_loop_adapts_in_place(self):
        maml = make_model()
        data, labels = make_batch()
        support, _ = _support_query_split(data.size(0), WAYS, SHOTS, QUERIES)
        support_x, support_y = data[support], labels[support]
        learner = maml.clone()
        initial = F.cross_entropy(learner(support_x), support_y).item()
        inner = GradientInnerLoop(adaptation_steps=5)
        adapted = inner(learner, support_x, support_y, F.cross_entropy)
        self.assertIs(adapted, learner)
        final = F.cross_entropy(adapted(support_x), support_y).item()
        self.assertLessEqual(final, initial + EPSILON)

    def test_gradient_outer_loop_updates_params(self):
        maml = make_model()
        tasks = [make_batch() for _ in range(4)]
        optimizer = torch.optim.SGD(maml.parameters(), lr=0.1)
        before = [p.clone().detach() for p in maml.parameters()]
        outer = GradientOuterLoop(
            ways=WAYS, shots=SHOTS, adaptation_steps=1, queries=QUERIES,
        )
        error, acc = outer(maml, optimizer, tasks, F.cross_entropy)
        self.assertTrue(isinstance(error, float))
        self.assertTrue(0.0 <= acc <= 1.0)
        changed = any(
            not torch.equal(b, p) for b, p in zip(before, maml.parameters())
        )
        self.assertTrue(changed)


if __name__ == '__main__':
    unittest.main()
