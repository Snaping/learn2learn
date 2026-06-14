#!/usr/bin/env python3

import unittest

import torch
import torch.nn.functional as F

from learn2learn.algorithms import LEO, leo_fast_adapt, MetaLearningAlgorithm

INPUT_SIZE = 16
HIDDEN_SIZE = 12
LATENT_SIZE = 12
WAYS = 3
SHOTS = 5
QUERIES = 4
ADAPT_STEPS = 3


def make_leo():
    return LEO(
        input_size=INPUT_SIZE,
        ways=WAYS,
        hidden_size=HIDDEN_SIZE,
        latent_size=LATENT_SIZE,
        adaptation_steps=ADAPT_STEPS,
        inner_lr=0.1,
    )


def make_support():
    # Contiguous per-class blocks of SHOTS samples.
    support_x = torch.randn(WAYS * SHOTS, INPUT_SIZE)
    support_y = torch.arange(WAYS).repeat_interleave(SHOTS)
    return support_x, support_y


def make_query():
    query_x = torch.randn(WAYS * QUERIES, INPUT_SIZE)
    query_y = torch.arange(WAYS).repeat_interleave(QUERIES)
    return query_x, query_y


def make_task_batch():
    block = SHOTS + QUERIES
    data = torch.randn(WAYS * block, INPUT_SIZE)
    labels = torch.arange(WAYS).repeat_interleave(block)
    return data, labels


class TestLEO(unittest.TestCase):

    def test_is_meta_learning_algorithm(self):
        self.assertTrue(isinstance(make_leo(), MetaLearningAlgorithm))

    def test_adapt_sets_classifier_weights(self):
        leo = make_leo()
        learner = leo.clone()
        support_x, support_y = make_support()
        learner.adapt(support_x, support_y)
        self.assertIsNotNone(learner._classifier_weights)
        self.assertEqual(tuple(learner._classifier_weights.shape), (WAYS, INPUT_SIZE))

    def test_forward_shape(self):
        leo = make_leo()
        learner = leo.clone()
        support_x, support_y = make_support()
        learner.adapt(support_x, support_y)
        query_x, _ = make_query()
        logits = learner(query_x)
        self.assertEqual(tuple(logits.shape), (WAYS * QUERIES, WAYS))

    def test_forward_before_adapt_raises(self):
        leo = make_leo()
        learner = leo.clone()
        query_x, _ = make_query()
        with self.assertRaises(RuntimeError):
            learner(query_x)

    def test_meta_loss_and_second_order_gradients(self):
        leo = make_leo()
        learner = leo.clone()
        support_x, support_y = make_support()
        query_x, query_y = make_query()
        learner.adapt(support_x, support_y)
        error, acc = learner.meta_loss(query_x, query_y, F.cross_entropy)
        self.assertTrue(torch.is_tensor(error))
        self.assertEqual(error.dim(), 0)
        self.assertTrue(0.0 <= acc.item() <= 1.0)
        error.backward()
        # Second-order gradients flow back to the meta-parameters.
        self.assertIsNotNone(leo.decoder.weight.grad)
        self.assertTrue(leo.decoder.weight.grad.norm().item() > 0.0)
        self.assertIsNotNone(leo.encoder.weight.grad)
        self.assertTrue(torch.isfinite(leo.encoder.weight.grad).all())

    def test_clone_is_independent(self):
        leo = make_leo()
        clone = leo.clone()
        support_x, support_y = make_support()
        clone.adapt(support_x, support_y)
        # Adapting the clone does not populate the original's task state.
        self.assertIsNone(leo._classifier_weights)

    def test_leo_fast_adapt(self):
        leo = make_leo()
        batch = make_task_batch()
        error, acc = leo_fast_adapt(
            batch, leo.clone(), F.cross_entropy,
            shots=SHOTS, ways=WAYS, queries=QUERIES,
        )
        self.assertTrue(error.requires_grad)
        self.assertTrue(0.0 <= acc.item() <= 1.0)
        error.backward()
        self.assertIsNotNone(leo.decoder.weight.grad)


if __name__ == '__main__':
    unittest.main()
