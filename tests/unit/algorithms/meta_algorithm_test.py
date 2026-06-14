#!/usr/bin/env python3

import unittest

import torch

import learn2learn as l2l
from learn2learn.algorithms import (
    MetaLearningAlgorithm,
    MAML,
    MetaSGD,
    ANIL,
    BOIL,
    LEO,
    GBML,
)

INPUT_SIZE = 10
HIDDEN_SIZE = 20
WAYS = 5
NUM_INPUTS = 7


def small_model():
    return torch.nn.Sequential(
        torch.nn.Linear(INPUT_SIZE, HIDDEN_SIZE),
        torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN_SIZE, WAYS),
    )


class TestMetaLearningAlgorithm(unittest.TestCase):

    def test_cannot_instantiate_abstract(self):
        with self.assertRaises(TypeError):
            MetaLearningAlgorithm()

    def test_existing_algorithms_are_instances(self):
        maml = MAML(small_model(), lr=0.1)
        metasgd = MetaSGD(small_model(), lr=0.1)
        anil = ANIL(
            torch.nn.Linear(INPUT_SIZE, HIDDEN_SIZE),
            torch.nn.Linear(HIDDEN_SIZE, WAYS),
            lr=0.1,
        )
        boil = BOIL(
            torch.nn.Linear(INPUT_SIZE, HIDDEN_SIZE),
            torch.nn.Linear(HIDDEN_SIZE, WAYS),
            lr=0.1,
        )
        leo = LEO(input_size=INPUT_SIZE, ways=WAYS)
        for algorithm in [maml, metasgd, anil, boil, leo]:
            self.assertTrue(isinstance(algorithm, MetaLearningAlgorithm))

    def test_gbml_registered_as_subclass(self):
        # GBML is registered as a virtual subclass (no MRO change).
        self.assertTrue(issubclass(GBML, MetaLearningAlgorithm))

    def test_meta_update_backpropagates(self):
        model = small_model()
        maml = MAML(model, lr=0.5)
        X = torch.randn(NUM_INPUTS, INPUT_SIZE)
        learner = maml.clone()
        support_loss = learner(X).norm(p=2)
        learner.adapt(support_loss)
        query_loss = learner(X).norm(p=2)
        maml.zero_grad()
        returned = maml.meta_update(query_loss)
        self.assertTrue(torch.equal(returned, query_loss))
        for p in maml.parameters():
            self.assertTrue(p.grad is not None)

    def test_meta_update_with_optimizer_steps(self):
        model = small_model()
        maml = MAML(model, lr=0.5)
        X = torch.randn(NUM_INPUTS, INPUT_SIZE)
        before = [p.clone().detach() for p in maml.parameters()]
        learner = maml.clone()
        learner.adapt(learner(X).norm(p=2))
        query_loss = learner(X).norm(p=2)
        optimizer = torch.optim.SGD(maml.parameters(), lr=0.1)
        maml.meta_update(query_loss, optimizer=optimizer)
        changed = any(
            not torch.equal(b, p) for b, p in zip(before, maml.parameters())
        )
        self.assertTrue(changed)


if __name__ == '__main__':
    unittest.main()
