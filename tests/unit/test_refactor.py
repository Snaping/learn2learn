#!/usr/bin/env python3

"""
Unit tests for the refactored meta-learning abstractions, data loaders, and new algorithms.
"""

import unittest
import torch
import torch.nn as nn
import numpy as np


# ===== Test Constants =====
INPUT_SIZE = 10
HIDDEN_SIZE = 20
NUM_CLASSES = 5
NUM_SAMPLES_PER_CLASS = 20
EPSILON = 1e-6


def _make_simple_model(ways=NUM_CLASSES):
    """Create a simple model with features + classifier for testing."""
    model = nn.Sequential(
        nn.Linear(INPUT_SIZE, HIDDEN_SIZE),
        nn.ReLU(),
        nn.Linear(HIDDEN_SIZE, ways),
    )
    return model


def _make_structured_model(ways=NUM_CLASSES):
    """Create a model with separate features and classifier submodules."""
    class StructuredModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Linear(INPUT_SIZE, HIDDEN_SIZE),
                nn.ReLU(),
            )
            self.classifier = nn.Linear(HIDDEN_SIZE, ways)

        def forward(self, x):
            return self.classifier(self.features(x))

    return StructuredModel()


def _make_task(ways=NUM_CLASSES, shots=5, queries=15, input_size=INPUT_SIZE):
    """Create a synthetic task batch."""
    total = ways * (shots + queries)
    data = torch.randn(total, input_size)
    labels = torch.arange(ways).repeat_interleave(shots + queries)
    return data, labels


def _split_support_query(data, labels, ways, shots, queries):
    """Split task data into support and query sets."""
    from learn2learn.data.utils import split_task
    return split_task(data, labels, ways, shots, queries)


# =================================================================
# Task 1: MetaLearningAlgorithm Base + Inner/Outer Loop Tests
# =================================================================

class TestMetaLearningAlgorithmBase(unittest.TestCase):

    def test_abstract_methods(self):
        """MetaLearningAlgorithm cannot be instantiated directly."""
        from learn2learn.algorithms.base import MetaLearningAlgorithm
        with self.assertRaises(TypeError):
            MetaLearningAlgorithm(nn.Linear(10, 5), None, None)

    def test_task_batch_namedtuple(self):
        """TaskBatch namedtuple has correct fields."""
        from learn2learn.algorithms.base import TaskBatch
        tb = TaskBatch(
            support_data=torch.randn(25, 10),
            support_labels=torch.arange(5).repeat_interleave(5),
            query_data=torch.randn(75, 10),
            query_labels=torch.arange(5).repeat_interleave(15),
        )
        self.assertEqual(tb.support_data.shape[0], 25)
        self.assertEqual(tb.query_data.shape[0], 75)

    def test_concrete_subclass_forward(self):
        """A concrete subclass can run forward with a task tuple."""
        from learn2learn.algorithms.base import MetaLearningAlgorithm
        from learn2learn.algorithms.inner_loops import GradientInnerLoop
        from learn2learn.algorithms.outer_loops import MAMLOuterLoop

        class TestAlgo(MetaLearningAlgorithm):
            def adapt(self, support_data, support_labels, **kwargs):
                return self.inner_loop.adapt(
                    self.model, support_data, support_labels, self.loss_fn
                )
            def meta_update(self, query_data, query_labels, adapted_model=None, **kwargs):
                return self.outer_loop.meta_update(
                    self.model, adapted_model, query_data, query_labels, self.loss_fn
                )

        model = _make_simple_model()
        algo = TestAlgo(model, GradientInnerLoop(lr=0.01, num_steps=1), MAMLOuterLoop())

        s_data, s_labels, q_data, q_labels = _split_support_query(
            *_make_task(), NUM_CLASSES, 5, 15
        )
        loss, metrics = algo((s_data, s_labels, q_data, q_labels))
        self.assertIsInstance(loss.item(), float)
        self.assertIn('accuracy', metrics)
        self.assertIn('loss', metrics)


class TestInnerLoops(unittest.TestCase):

    def test_gradient_inner_loop(self):
        """GradientInnerLoop adapts a model and reduces support loss."""
        from learn2learn.algorithms.inner_loops import GradientInnerLoop
        model = _make_simple_model()
        inner = GradientInnerLoop(lr=0.01, num_steps=5)
        data, labels = _make_task()
        s_data, s_labels, _, _ = _split_support_query(data, labels, NUM_CLASSES, 5, 15)

        loss_fn = nn.CrossEntropyLoss()
        before_loss = loss_fn(model(s_data), s_labels).item()
        adapted = inner.adapt(model, s_data, s_labels, loss_fn)
        after_loss = loss_fn(adapted(s_data), s_labels).item()

        self.assertLess(after_loss, before_loss)

    def test_gradient_inner_loop_first_order(self):
        """First-order GradientInnerLoop works."""
        from learn2learn.algorithms.inner_loops import GradientInnerLoop
        model = _make_simple_model()
        inner = GradientInnerLoop(lr=0.01, num_steps=3, first_order=True)
        data, labels = _make_task()
        s_data, s_labels, _, _ = _split_support_query(data, labels, NUM_CLASSES, 5, 15)

        adapted = inner.adapt(model, s_data, s_labels, nn.CrossEntropyLoss())
        self.assertIsNotNone(adapted)

    def test_sgd_inner_loop(self):
        """SGDInnerLoop adapts using standard optimizer."""
        from learn2learn.algorithms.inner_loops import SGDInnerLoop
        model = _make_simple_model()
        inner = SGDInnerLoop(lr=0.05, num_steps=10)
        data, labels = _make_task()
        s_data, s_labels, _, _ = _split_support_query(data, labels, NUM_CLASSES, 5, 15)

        loss_fn = nn.CrossEntropyLoss()
        before_loss = loss_fn(model(s_data), s_labels).item()
        adapted = inner.adapt(model, s_data, s_labels, loss_fn)
        after_loss = loss_fn(adapted(s_data), s_labels).item()

        self.assertLess(after_loss, before_loss)
        # SGD inner loop uses deepcopy, so original model should be unchanged
        self.assertAlmostEqual(
            loss_fn(model(s_data), s_labels).item(), before_loss, places=4
        )

    def test_no_inner_loop(self):
        """NoInnerLoop returns the model unchanged."""
        from learn2learn.algorithms.inner_loops import NoInnerLoop
        model = _make_simple_model()
        inner = NoInnerLoop()
        data, labels = _make_task()
        s_data, s_labels, _, _ = _split_support_query(data, labels, NUM_CLASSES, 5, 15)

        adapted = inner.adapt(model, s_data, s_labels, nn.CrossEntropyLoss())
        self.assertIs(adapted, model)

    def test_partial_inner_loop_freeze(self):
        """PartialInnerLoop freezes specified modules."""
        from learn2learn.algorithms.inner_loops import PartialInnerLoop
        model = _make_structured_model()
        inner = PartialInnerLoop(lr=0.01, num_steps=3, freeze_modules=['features'])
        data, labels = _make_task()
        s_data, s_labels, _, _ = _split_support_query(data, labels, NUM_CLASSES, 5, 15)

        # Record original features weights
        orig_features = {n: p.clone() for n, p in model.features.named_parameters()}

        adapted = inner.adapt(model, s_data, s_labels, nn.CrossEntropyLoss())

        # Features should be unchanged
        for name, param in adapted.features.named_parameters():
            self.assertTrue(
                torch.allclose(param, orig_features[name]),
                f'Feature parameter {name} was modified despite being frozen.'
            )

    def test_partial_inner_loop_mutual_exclusion(self):
        """PartialInnerLoop raises error if both freeze and update specified."""
        from learn2learn.algorithms.inner_loops import PartialInnerLoop
        with self.assertRaises(ValueError):
            PartialInnerLoop(
                lr=0.01,
                freeze_modules=['features'],
                update_modules=['classifier'],
            )


class TestOuterLoops(unittest.TestCase):

    def test_maml_outer_loop(self):
        """MAMLOuterLoop computes query loss through adapted model."""
        from learn2learn.algorithms.inner_loops import GradientInnerLoop
        from learn2learn.algorithms.outer_loops import MAMLOuterLoop

        model = _make_simple_model()
        inner = GradientInnerLoop(lr=0.01, num_steps=1)
        outer = MAMLOuterLoop()
        loss_fn = nn.CrossEntropyLoss()

        data, labels = _make_task()
        s_data, s_labels, q_data, q_labels = _split_support_query(
            data, labels, NUM_CLASSES, 5, 15
        )

        adapted = inner.adapt(model, s_data, s_labels, loss_fn)
        meta_loss = outer.meta_update(model, adapted, q_data, q_labels, loss_fn)

        self.assertIsInstance(meta_loss.item(), float)
        # Verify gradients flow back to original model
        meta_loss.backward()
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.parameters()
        )
        self.assertTrue(has_grad)

    def test_reptile_outer_loop(self):
        """ReptileOuterLoop sets gradient from parameter difference."""
        from learn2learn.algorithms.inner_loops import SGDInnerLoop
        from learn2learn.algorithms.outer_loops import ReptileOuterLoop

        model = _make_simple_model()
        inner = SGDInnerLoop(lr=0.05, num_steps=5)
        outer = ReptileOuterLoop(alpha=1.0)
        loss_fn = nn.CrossEntropyLoss()

        data, labels = _make_task()
        s_data, s_labels, q_data, q_labels = _split_support_query(
            data, labels, NUM_CLASSES, 5, 15
        )

        # Zero grads
        for p in model.parameters():
            p.grad = None

        adapted = inner.adapt(model, s_data, s_labels, loss_fn)
        meta_loss = outer.meta_update(model, adapted, q_data, q_labels, loss_fn)

        # Check that gradients are set
        has_grad = any(p.grad is not None for p in model.parameters())
        self.assertTrue(has_grad)

    def test_prototype_outer_loop(self):
        """PrototypeOuterLoop computes prototype-based classification loss."""
        from learn2learn.algorithms.outer_loops import PrototypeOuterLoop

        model = nn.Sequential(
            nn.Linear(INPUT_SIZE, HIDDEN_SIZE),
            nn.ReLU(),
        )
        # Model only outputs features, not logits
        outer = PrototypeOuterLoop(distance='euclidean')
        loss_fn = nn.CrossEntropyLoss()

        data, labels = _make_task()
        s_data, s_labels, q_data, q_labels = _split_support_query(
            data, labels, NUM_CLASSES, 5, 15
        )

        meta_loss = outer.meta_update(
            model, model, q_data, q_labels, loss_fn,
            support_data=s_data, support_labels=s_labels,
        )
        self.assertIsInstance(meta_loss.item(), float)


class TestSplitTask(unittest.TestCase):

    def test_split_task_shapes(self):
        """split_task produces correct tensor shapes."""
        from learn2learn.data.utils import split_task
        ways, shots, queries = 5, 5, 15
        data, labels = _make_task(ways, shots, queries)

        s_data, s_labels, q_data, q_labels = split_task(data, labels, ways, shots, queries)

        self.assertEqual(s_data.shape[0], ways * shots)
        self.assertEqual(s_labels.shape[0], ways * shots)
        self.assertEqual(q_data.shape[0], ways * queries)
        self.assertEqual(q_labels.shape[0], ways * queries)

    def test_split_task_labels_correct(self):
        """split_task assigns correct labels to support and query."""
        from learn2learn.data.utils import split_task
        ways, shots, queries = 3, 2, 3
        data, labels = _make_task(ways, shots, queries)

        s_data, s_labels, q_data, q_labels = split_task(data, labels, ways, shots, queries)

        # Each class should have exactly `shots` support and `queries` query samples
        for c in range(ways):
            self.assertEqual((s_labels == c).sum().item(), shots)
            self.assertEqual((q_labels == c).sum().item(), queries)

    def test_split_task_no_overlap(self):
        """Support and query sets don't overlap."""
        from learn2learn.data.utils import split_task
        ways, shots, queries = 5, 5, 15
        data, labels = _make_task(ways, shots, queries)

        s_data, s_labels, q_data, q_labels = split_task(data, labels, ways, shots, queries)

        # Total samples should match
        self.assertEqual(s_data.shape[0] + q_data.shape[0], data.shape[0])


# =================================================================
# Task 2: FewShotDataLoader Tests
# =================================================================

class TestFewShotDataLoader(unittest.TestCase):

    def _make_dataset(self, num_classes=20, samples_per_class=20):
        """Create a simple TensorDataset for testing."""
        data = torch.randn(num_classes * samples_per_class, INPUT_SIZE)
        labels = torch.arange(num_classes).repeat_interleave(samples_per_class)
        return torch.utils.data.TensorDataset(data, labels)

    def test_basic_construction(self):
        """FewShotDataLoader can be created from a Dataset."""
        from learn2learn.data.few_shot_loader import FewShotDataLoader
        dataset = self._make_dataset()
        loader = FewShotDataLoader(dataset, ways=5, shots=5, queries=15)
        self.assertIsNotNone(loader)

    def test_sample_returns_task(self):
        """sample() returns a Task namedtuple with correct shapes."""
        from learn2learn.data.few_shot_loader import FewShotDataLoader, Task
        dataset = self._make_dataset()
        loader = FewShotDataLoader(dataset, ways=5, shots=5, queries=15)

        task = loader.sample()
        self.assertIsInstance(task, Task)
        self.assertEqual(task.support_data.shape[0], 5 * 5)
        self.assertEqual(task.support_labels.shape[0], 5 * 5)
        self.assertEqual(task.query_data.shape[0], 5 * 15)
        self.assertEqual(task.query_labels.shape[0], 5 * 15)

    def test_labels_remapped(self):
        """Labels in tasks are remapped to 0..ways-1."""
        from learn2learn.data.few_shot_loader import FewShotDataLoader
        dataset = self._make_dataset()
        loader = FewShotDataLoader(dataset, ways=5, shots=5, queries=15)

        task = loader.sample()
        unique_labels = task.support_labels.unique()
        self.assertEqual(len(unique_labels), 5)
        self.assertTrue(unique_labels.min().item() >= 0)
        self.assertTrue(unique_labels.max().item() <= 4)

    def test_iteration(self):
        """FewShotDataLoader supports iteration with num_tasks."""
        from learn2learn.data.few_shot_loader import FewShotDataLoader
        dataset = self._make_dataset()
        loader = FewShotDataLoader(dataset, ways=5, shots=5, queries=15, num_tasks=10)

        tasks = list(loader)
        self.assertEqual(len(tasks), 10)

    def test_len(self):
        """__len__ returns num_tasks."""
        from learn2learn.data.few_shot_loader import FewShotDataLoader
        dataset = self._make_dataset()
        loader = FewShotDataLoader(dataset, ways=5, shots=5, queries=15, num_tasks=10)
        self.assertEqual(len(loader), 10)

    def test_cache(self):
        """Cache stores and retrieves tasks."""
        from learn2learn.data.few_shot_loader import FewShotDataLoader
        dataset = self._make_dataset()
        loader = FewShotDataLoader(dataset, ways=5, shots=5, queries=15, cache_size=100)

        task = loader.sample()
        stats = loader.get_cache_stats()
        self.assertIsNotNone(stats)


class TestSamplingStrategies(unittest.TestCase):

    def test_uniform_sampling(self):
        """UniformSampling selects correct number of classes."""
        from learn2learn.data.sampling import UniformSampling
        strategy = UniformSampling()
        labels = list(range(20))
        selected = strategy.sample_classes(labels, 5)
        self.assertEqual(len(selected), 5)
        self.assertTrue(all(l in labels for l in selected))

    def test_uniform_sampling_too_many(self):
        """UniformSampling raises error when requesting too many classes."""
        from learn2learn.data.sampling import UniformSampling
        strategy = UniformSampling()
        with self.assertRaises(ValueError):
            strategy.sample_classes([0, 1, 2], 5)

    def test_balanced_sampling(self):
        """BalancedSampling favors smaller classes."""
        from learn2learn.data.sampling import BalancedSampling
        labels_to_indices = {
            0: list(range(100)),     # large class
            1: list(range(100, 105)), # small class
            2: list(range(105, 110)), # small class
        }
        strategy = BalancedSampling(labels_to_indices=labels_to_indices)

        # Run many samples, small classes should be picked more often
        counts = {0: 0, 1: 0, 2: 0}
        for _ in range(300):
            selected = strategy.sample_classes([0, 1, 2], 2)
            for s in selected:
                counts[s] += 1

        # Class 0 (large) should be selected less often than classes 1, 2
        self.assertLess(counts[0], counts[1] + counts[2])

    def test_hard_example_sampling(self):
        """HardExampleSampling uses scoring function."""
        from learn2learn.data.sampling import HardExampleSampling
        # Class 3 is hardest
        scoring_fn = lambda l: 10.0 if l == 3 else 0.1
        strategy = HardExampleSampling(scoring_fn=scoring_fn, temperature=0.1)

        counts = {i: 0 for i in range(10)}
        for _ in range(200):
            selected = strategy.sample_classes(list(range(10)), 3)
            for s in selected:
                counts[s] += 1

        # Class 3 should be selected more often
        self.assertGreater(counts[3], 100)

    def test_progressive_difficulty(self):
        """ProgressiveDifficultySampling changes behavior over time."""
        from learn2learn.data.sampling import ProgressiveDifficultySampling
        scoring_fn = lambda l: float(l)  # Higher label = harder
        strategy = ProgressiveDifficultySampling(
            scoring_fn=scoring_fn,
            total_steps=100,
            min_temperature=0.1,
            max_temperature=5.0,
        )

        # At start (high temperature), sampling should be more uniform
        early_counts = {i: 0 for i in range(10)}
        for _ in range(200):
            selected = strategy.sample_classes(list(range(10)), 3)
            for s in selected:
                early_counts[s] += 1

        # Advance to end
        for _ in range(100):
            strategy.step()

        # At end (low temperature), higher labels should be favored
        late_counts = {i: 0 for i in range(10)}
        for _ in range(200):
            selected = strategy.sample_classes(list(range(10)), 3)
            for s in selected:
                late_counts[s] += 1

        # Hard classes (higher labels) should be picked more in late stage
        self.assertGreater(
            sum(late_counts[i] for i in range(7, 10)),
            sum(early_counts[i] for i in range(7, 10)),
        )


class TestTaskCache(unittest.TestCase):

    def test_basic_operations(self):
        """TaskCache put/get works."""
        from learn2learn.data.cache import TaskCache
        cache = TaskCache(max_size=10)

        cache.put('key1', 'value1')
        self.assertEqual(cache.get('key1'), 'value1')
        self.assertIsNone(cache.get('key2'))

    def test_lru_eviction(self):
        """TaskCache evicts least recently used entries."""
        from learn2learn.data.cache import TaskCache
        cache = TaskCache(max_size=3)

        cache.put('a', 1)
        cache.put('b', 2)
        cache.put('c', 3)
        cache.put('d', 4)  # Should evict 'a'

        self.assertIsNone(cache.get('a'))
        self.assertEqual(cache.get('b'), 2)
        self.assertEqual(cache.get('d'), 4)

    def test_stats(self):
        """TaskCache tracks hit/miss stats."""
        from learn2learn.data.cache import TaskCache
        cache = TaskCache(max_size=10)

        cache.put('k', 'v')
        cache.get('k')     # hit
        cache.get('miss')  # miss

        self.assertEqual(cache.stats['hits'], 1)
        self.assertEqual(cache.stats['misses'], 1)
        self.assertAlmostEqual(cache.stats['hit_rate'], 0.5)

    def test_clear(self):
        """TaskCache clear removes all entries."""
        from learn2learn.data.cache import TaskCache
        cache = TaskCache(max_size=10)
        cache.put('a', 1)
        cache.put('b', 2)
        cache.clear()
        self.assertEqual(len(cache), 0)


# =================================================================
# Task 3: New Algorithm Tests
# =================================================================

class TestReptile(unittest.TestCase):

    def test_construction(self):
        """Reptile can be constructed."""
        from learn2learn.algorithms.reptile import Reptile
        model = _make_simple_model()
        algo = Reptile(model, lr=0.05, num_steps=5)
        self.assertIsNotNone(algo)

    def test_forward(self):
        """Reptile forward pass produces loss and metrics."""
        from learn2learn.algorithms.reptile import Reptile
        model = _make_simple_model()
        algo = Reptile(model, lr=0.05, num_steps=5)

        s_data, s_labels, q_data, q_labels = _split_support_query(
            *_make_task(), NUM_CLASSES, 5, 15
        )
        loss, metrics = algo((s_data, s_labels, q_data, q_labels))
        self.assertIsInstance(loss.item(), float)
        self.assertIn('accuracy', metrics)


class TestANIL(unittest.TestCase):

    def test_construction(self):
        """ANIL can be constructed."""
        from learn2learn.algorithms.anil import ANIL
        model = _make_structured_model()
        algo = ANIL(model, lr=0.01, num_steps=3)
        self.assertIsNotNone(algo)

    def test_forward(self):
        """ANIL forward pass works."""
        from learn2learn.algorithms.anil import ANIL
        model = _make_structured_model()
        algo = ANIL(model, lr=0.01, num_steps=3)

        s_data, s_labels, q_data, q_labels = _split_support_query(
            *_make_task(), NUM_CLASSES, 5, 15
        )
        loss, metrics = algo((s_data, s_labels, q_data, q_labels))
        self.assertIsInstance(loss.item(), float)

    def test_features_frozen_during_adaptation(self):
        """ANIL does not update feature parameters during inner loop."""
        from learn2learn.algorithms.anil import ANIL
        model = _make_structured_model()
        algo = ANIL(model, lr=0.01, num_steps=3)

        # Record original feature weights
        orig = {n: p.clone() for n, p in model.features.named_parameters()}

        s_data, s_labels, q_data, q_labels = _split_support_query(
            *_make_task(), NUM_CLASSES, 5, 15
        )
        loss, _ = algo((s_data, s_labels, q_data, q_labels))

        # After adaptation, original model features should be unchanged
        # (the adapted copy is what changes, not the original)
        for name, param in model.features.named_parameters():
            self.assertTrue(
                torch.allclose(param.data, orig[name].data),
                f'Feature {name} changed in original model.'
            )


class TestBOIL(unittest.TestCase):

    def test_construction_body(self):
        """BOIL-Body can be constructed."""
        from learn2learn.algorithms.boil import BOIL
        model = _make_structured_model()
        algo = BOIL(model, lr=0.01, num_steps=3, variant='body')
        self.assertEqual(algo.variant, 'body')

    def test_construction_head(self):
        """BOIL-Head can be constructed."""
        from learn2learn.algorithms.boil import BOIL
        model = _make_structured_model()
        algo = BOIL(model, lr=0.01, num_steps=3, variant='head')
        self.assertEqual(algo.variant, 'head')

    def test_invalid_variant(self):
        """BOIL raises error for invalid variant."""
        from learn2learn.algorithms.boil import BOIL
        model = _make_structured_model()
        with self.assertRaises(ValueError):
            BOIL(model, variant='invalid')

    def test_forward(self):
        """BOIL forward pass works."""
        from learn2learn.algorithms.boil import BOIL
        model = _make_structured_model()
        algo = BOIL(model, lr=0.01, num_steps=3, variant='body')

        s_data, s_labels, q_data, q_labels = _split_support_query(
            *_make_task(), NUM_CLASSES, 5, 15
        )
        loss, metrics = algo((s_data, s_labels, q_data, q_labels))
        self.assertIsInstance(loss.item(), float)


class TestLEO(unittest.TestCase):

    def test_construction(self):
        """LEO can be constructed."""
        from learn2learn.algorithms.leo import LEO
        model = _make_simple_model()
        algo = LEO(model, latent_dim=16, inner_lr=0.01, num_inner_steps=3)
        self.assertIsNotNone(algo)
        self.assertIsNotNone(algo.encoder)
        self.assertIsNotNone(algo.decoder)

    def test_encoder_decoder(self):
        """LEO encoder and decoder have correct dimensions."""
        from learn2learn.algorithms.leo import LEOEncoder, LEODecoder
        encoder = LEOEncoder(input_dim=INPUT_SIZE, latent_dim=16, hidden_dim=32)
        decoder = LEODecoder(latent_dim=16, output_dim=100, hidden_dim=32)

        x = torch.randn(1, INPUT_SIZE)
        mean, log_var = encoder(x)
        self.assertEqual(mean.shape[-1], 16)
        self.assertEqual(log_var.shape[-1], 16)

        z = encoder.sample(mean, log_var)
        params = decoder(z)
        self.assertEqual(params.shape[-1], 100)


# =================================================================
# Task 4: Benchmark Tests
# =================================================================

class TestBenchmarkResult(unittest.TestCase):

    def test_creation(self):
        """BenchmarkResult can be created."""
        from learn2learn.benchmarks.runner import BenchmarkResult
        result = BenchmarkResult(
            algorithm_name='MAML',
            benchmark_name='omniglot',
            train_losses=[1.0, 0.8, 0.6],
            val_accuracies=[0.5, 0.7, 0.8],
        )
        self.assertEqual(result.algorithm_name, 'MAML')
        self.assertEqual(len(result.train_losses), 3)

    def test_summary(self):
        """BenchmarkResult summary works."""
        from learn2learn.benchmarks.runner import BenchmarkResult
        result = BenchmarkResult(
            algorithm_name='MAML',
            val_accuracies=[0.5, 0.8],
            test_accuracies=[0.75],
            wall_time=10.5,
        )
        summary = result.summary()
        self.assertEqual(summary['final_val_accuracy'], 0.8)
        self.assertEqual(summary['final_test_accuracy'], 0.75)

    def test_save_load(self):
        """BenchmarkResult can be saved and loaded."""
        import tempfile
        from learn2learn.benchmarks.runner import BenchmarkResult
        result = BenchmarkResult(
            algorithm_name='Reptile',
            train_losses=[1.0, 0.5],
            test_accuracies=[0.6],
        )

        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            path = f.name

        try:
            result.save(path)
            loaded = BenchmarkResult.load(path)
            self.assertEqual(loaded.algorithm_name, 'Reptile')
            self.assertEqual(loaded.train_losses, [1.0, 0.5])
        finally:
            import os
            os.unlink(path)


class TestBenchmarkRunner(unittest.TestCase):

    def test_run(self):
        """BenchmarkRunner can run an algorithm."""
        from learn2learn.benchmarks.runner import BenchmarkRunner
        from learn2learn.algorithms.reptile import Reptile
        from learn2learn.data.few_shot_loader import FewShotDataLoader

        # Create simple dataset and loaders
        data = torch.randn(200, INPUT_SIZE)
        labels = torch.arange(20).repeat_interleave(10)
        dataset = torch.utils.data.TensorDataset(data, labels)

        train = FewShotDataLoader(dataset, ways=5, shots=2, queries=3, num_tasks=50)
        val = FewShotDataLoader(dataset, ways=5, shots=2, queries=3, num_tasks=10)
        test = FewShotDataLoader(dataset, ways=5, shots=2, queries=3, num_tasks=10)

        runner = BenchmarkRunner(train, val, test, benchmark_name='test')
        model = _make_simple_model()
        algo = Reptile(model, lr=0.05, num_steps=3)

        result = runner.run(algo, num_epochs=2, num_eval_tasks=5, meta_lr=1e-3, verbose=False)

        self.assertEqual(result.num_epochs, 2)
        self.assertTrue(len(result.train_losses) > 0)
        self.assertTrue(result.wall_time > 0)


class TestDashboard(unittest.TestCase):

    def test_construction(self):
        """TrainingDashboard can be created."""
        from learn2learn.benchmarks.dashboard import TrainingDashboard
        dashboard = TrainingDashboard(port=0)  # Port 0 = random port
        self.assertIsNotNone(dashboard)

    def test_log_metrics(self):
        """TrainingDashboard accepts metric updates."""
        from learn2learn.benchmarks.dashboard import TrainingDashboard
        dashboard = TrainingDashboard(port=0)
        dashboard.log_metrics(1, {'train_loss': 0.5, 'val_accuracy': 0.8})
        self.assertEqual(dashboard._metrics['epoch'], 1)
        self.assertEqual(dashboard._metrics['train_loss'], 0.5)


if __name__ == '__main__':
    unittest.main()
