#!/usr/bin/env python3

import unittest

import torch
import torch.nn.functional as F

from learn2learn.algorithms import BOIL, MetaLearningAlgorithm

INPUT_SIZE = 10
HIDDEN_SIZE = 20
WAYS = 5
NUM_INPUTS = 15
INNER_LR = 0.5
EPSILON = 1e-5


def close(x, y):
    return (x - y).norm(p=2) <= 1e-8


class TestBOIL(unittest.TestCase):

    def setUp(self):
        self.features = torch.nn.Sequential(
            torch.nn.Linear(INPUT_SIZE, HIDDEN_SIZE),
            torch.nn.ReLU(),
        )
        self.classifier = torch.nn.Linear(HIDDEN_SIZE, WAYS)
        self.X = torch.randn(NUM_INPUTS, INPUT_SIZE)
        self.y = torch.randint(0, WAYS, (NUM_INPUTS,))

    def make(self):
        return BOIL(self.features, self.classifier, lr=INNER_LR)

    def test_is_meta_learning_algorithm(self):
        self.assertTrue(isinstance(self.make(), MetaLearningAlgorithm))

    def test_clone_matches_output(self):
        boil = self.make()
        ref = boil(self.X)
        for clone in [boil.clone(), boil.clone()]:
            self.assertTrue(close(ref, clone(self.X)))

    def test_adaptation_reduces_loss(self):
        boil = self.make()
        clone = boil.clone()
        initial = F.cross_entropy(clone(self.X), self.y).item()
        for _ in range(5):
            loss = F.cross_entropy(clone(self.X), self.y)
            clone.adapt(loss)
        final = F.cross_entropy(clone(self.X), self.y).item()
        self.assertLessEqual(final, initial + EPSILON)

    def test_head_not_adapted_in_inner_loop(self):
        boil = self.make()
        before = [p.clone().detach() for p in boil.classifier.parameters()]
        clone = boil.clone()
        clone.adapt(F.cross_entropy(clone(self.X), self.y))
        # The head is shared and frozen during the inner loop.
        for b, p in zip(before, clone.classifier.parameters()):
            self.assertTrue(close(b, p))

    def test_body_is_adapted_in_inner_loop(self):
        boil = self.make()
        before = [p.clone().detach() for p in boil.features.parameters()]
        clone = boil.clone()
        clone.adapt(F.cross_entropy(clone(self.X), self.y))
        # The body changes during the inner loop.
        changed = any(
            not close(b, p) for b, p in zip(before, clone.features.parameters())
        )
        self.assertTrue(changed)

    def test_meta_gradients_reach_body_and_head(self):
        boil = self.make()
        clone = boil.clone()
        clone.adapt(F.cross_entropy(clone(self.X), self.y))
        F.cross_entropy(clone(self.X), self.y).backward()
        for p in boil.parameters():
            self.assertTrue(p.grad is not None)


if __name__ == '__main__':
    unittest.main()
