#!/usr/bin/env python3

import unittest

import torch
import torch.nn.functional as F

from learn2learn.algorithms import ANIL, MetaLearningAlgorithm

INPUT_SIZE = 10
HIDDEN_SIZE = 20
WAYS = 5
NUM_INPUTS = 15
INNER_LR = 0.5
EPSILON = 1e-5


def close(x, y):
    return (x - y).norm(p=2) <= 1e-8


class TestANIL(unittest.TestCase):

    def setUp(self):
        self.features = torch.nn.Sequential(
            torch.nn.Linear(INPUT_SIZE, HIDDEN_SIZE),
            torch.nn.ReLU(),
        )
        self.classifier = torch.nn.Linear(HIDDEN_SIZE, WAYS)
        self.X = torch.randn(NUM_INPUTS, INPUT_SIZE)
        self.y = torch.randint(0, WAYS, (NUM_INPUTS,))

    def make(self):
        return ANIL(self.features, self.classifier, lr=INNER_LR)

    def test_is_meta_learning_algorithm(self):
        self.assertTrue(isinstance(self.make(), MetaLearningAlgorithm))

    def test_clone_matches_output(self):
        anil = self.make()
        ref = anil(self.X)
        for clone in [anil.clone(), anil.clone()]:
            self.assertTrue(close(ref, clone(self.X)))

    def test_adaptation_reduces_loss(self):
        anil = self.make()
        clone = anil.clone()
        initial = F.cross_entropy(clone(self.X), self.y).item()
        for _ in range(5):
            loss = F.cross_entropy(clone(self.X), self.y)
            clone.adapt(loss)
        final = F.cross_entropy(clone(self.X), self.y).item()
        self.assertLessEqual(final, initial + EPSILON)

    def test_body_not_adapted_in_inner_loop(self):
        anil = self.make()
        before = [p.clone().detach() for p in anil.features.parameters()]
        clone = anil.clone()
        clone.adapt(F.cross_entropy(clone(self.X), self.y))
        # The body is shared and frozen during the inner loop.
        for b, p in zip(before, clone.features.parameters()):
            self.assertTrue(close(b, p))

    def test_meta_gradients_reach_body_and_head(self):
        anil = self.make()
        clone = anil.clone()
        clone.adapt(F.cross_entropy(clone(self.X), self.y))
        F.cross_entropy(clone(self.X), self.y).backward()
        for p in anil.parameters():
            self.assertTrue(p.grad is not None)


if __name__ == '__main__':
    unittest.main()
