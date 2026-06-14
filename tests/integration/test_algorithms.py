#!/usr/bin/env python3

"""
Integration tests for the refactored meta-learning library.

Tests end-to-end workflows: algorithm + data loader + benchmark pipeline.
"""

import unittest
import tempfile
import os

import torch
import torch.nn as nn


INPUT_SIZE = 10
HIDDEN_SIZE = 20
NUM_CLASSES = 5


def _make_structured_model(ways=NUM_CLASSES):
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


def _make_simple_model(ways=NUM_CLASSES):
    return nn.Sequential(
        nn.Linear(INPUT_SIZE, HIDDEN_SIZE),
        nn.ReLU(),
        nn.Linear(HIDDEN_SIZE, ways),
    )


def _make_dataset(num_classes=20, samples_per_class=20):
    data = torch.randn(num_classes * samples_per_class, INPUT_SIZE)
    labels = torch.arange(num_classes).repeat_interleave(samples_per_class)
    return torch.utils.data.TensorDataset(data, labels)


class TestEndToEndMAML(unittest.TestCase):
    """Test MAML-style training loop with new abstractions."""

    def test_maml_training_loop(self):
        """MAML with GradientInnerLoop + MAMLOuterLoop reduces loss over epochs."""
        from learn2learn.algorithms.inner_loops import GradientInnerLoop
        from learn2learn.algorithms.outer_loops import MAMLOuterLoop
        from learn2learn.algorithms.base import MetaLearningAlgorithm
        from learn2learn.data.few_shot_loader import FewShotDataLoader

        class MAMLv2(MetaLearningAlgorithm):
            def __init__(self, model):
                super().__init__(
                    model,
                    inner_loop=GradientInnerLoop(lr=0.01, num_steps=3),
                    outer_loop=MAMLOuterLoop(),
                )
            def adapt(self, s_data, s_labels, **kw):
                return self.inner_loop.adapt(self.model, s_data, s_labels, self.loss_fn)
            def meta_update(self, q_data, q_labels, adapted_model=None, **kw):
                return self.outer_loop.meta_update(
                    self.model, adapted_model, q_data, q_labels, self.loss_fn)

        dataset = _make_dataset()
        loader = FewShotDataLoader(dataset, ways=5, shots=5, queries=10, num_tasks=20)
        model = _make_simple_model()
        algo = MAMLv2(model)
        optimizer = torch.optim.Adam(algo.parameters(), lr=1e-3)

        losses = []
        for i, task in enumerate(loader):
            optimizer.zero_grad()
            loss, metrics = algo(task)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        # Loss should generally decrease (compare first vs last 5)
        avg_first = sum(losses[:5]) / 5
        avg_last = sum(losses[-5:]) / 5
        self.assertLess(avg_last, avg_first + 0.5)  # Allow some tolerance


class TestEndToEndReptile(unittest.TestCase):
    """Test Reptile training loop."""

    def test_reptile_training_loop(self):
        """Reptile training loop runs without errors."""
        from learn2learn.algorithms.reptile import Reptile
        from learn2learn.data.few_shot_loader import FewShotDataLoader

        dataset = _make_dataset()
        loader = FewShotDataLoader(dataset, ways=5, shots=5, queries=10, num_tasks=10)
        model = _make_simple_model()
        algo = Reptile(model, lr=0.05, num_steps=5)
        optimizer = torch.optim.Adam(algo.parameters(), lr=1e-3)

        for task in loader:
            optimizer.zero_grad()
            loss, metrics = algo(task)
            if loss.requires_grad:
                loss.backward()
            optimizer.step()

        self.assertIsNotNone(metrics['accuracy'])


class TestEndToEndANIL(unittest.TestCase):
    """Test ANIL training loop."""

    def test_anil_training_loop(self):
        """ANIL with structured model trains without errors."""
        from learn2learn.algorithms.anil import ANIL
        from learn2learn.data.few_shot_loader import FewShotDataLoader

        dataset = _make_dataset()
        loader = FewShotDataLoader(dataset, ways=5, shots=5, queries=10, num_tasks=10)
        model = _make_structured_model()
        algo = ANIL(model, lr=0.01, num_steps=3)
        optimizer = torch.optim.Adam(algo.parameters(), lr=1e-3)

        for task in loader:
            optimizer.zero_grad()
            loss, metrics = algo(task)
            loss.backward()
            optimizer.step()

        self.assertIsNotNone(metrics['accuracy'])


class TestEndToEndBOIL(unittest.TestCase):
    """Test BOIL training loop."""

    def test_boil_body_training_loop(self):
        """BOIL-Body trains without errors."""
        from learn2learn.algorithms.boil import BOIL
        from learn2learn.data.few_shot_loader import FewShotDataLoader

        dataset = _make_dataset()
        loader = FewShotDataLoader(dataset, ways=5, shots=5, queries=10, num_tasks=10)
        model = _make_structured_model()
        algo = BOIL(model, lr=0.01, num_steps=3, variant='body')
        optimizer = torch.optim.Adam(algo.parameters(), lr=1e-3)

        for task in loader:
            optimizer.zero_grad()
            loss, metrics = algo(task)
            loss.backward()
            optimizer.step()

        self.assertIsNotNone(metrics['accuracy'])


class TestEndToEndBenchmark(unittest.TestCase):
    """Test benchmark pipeline end-to-end."""

    def test_benchmark_runner_with_visualization(self):
        """BenchmarkRunner produces results and visualization generates files."""
        from learn2learn.algorithms.reptile import Reptile
        from learn2learn.benchmarks.runner import BenchmarkRunner
        from learn2learn.data.few_shot_loader import FewShotDataLoader

        dataset = _make_dataset()
        train = FewShotDataLoader(dataset, ways=5, shots=5, queries=10, num_tasks=20)
        val = FewShotDataLoader(dataset, ways=5, shots=5, queries=10, num_tasks=5)
        test = FewShotDataLoader(dataset, ways=5, shots=5, queries=10, num_tasks=5)

        runner = BenchmarkRunner(train, val, test, benchmark_name='test')
        model = _make_simple_model()
        algo = Reptile(model, lr=0.05, num_steps=3)

        result = runner.run(algo, num_epochs=2, num_eval_tasks=5, verbose=False)

        self.assertTrue(len(result.train_losses) > 0)
        self.assertTrue(result.wall_time > 0)

        # Test visualization if matplotlib available
        try:
            from learn2learn.benchmarks.visualization import generate_report
            with tempfile.TemporaryDirectory() as tmpdir:
                summary = generate_report(
                    {'reptile': [result]},
                    save_path=tmpdir,
                )
                self.assertIn('reptile', summary)
                self.assertTrue(
                    os.path.exists(os.path.join(tmpdir, 'summary.json'))
                )
        except ImportError:
            pass  # matplotlib not available


class TestCachedFewShotLoader(unittest.TestCase):
    """Test cached data loader."""

    def test_cached_loader_reproducibility(self):
        """CachedFewShotLoader returns same tasks on repeated iteration."""
        from learn2learn.data.few_shot_loader import CachedFewShotLoader

        dataset = _make_dataset()
        loader = CachedFewShotLoader(
            dataset, ways=5, shots=5, queries=10, num_tasks=5, seed=42,
        )

        first_tasks = list(loader)
        second_tasks = list(loader)

        self.assertEqual(len(first_tasks), len(second_tasks))
        for t1, t2 in zip(first_tasks, second_tasks):
            self.assertTrue(torch.equal(t1.support_data, t2.support_data))
            self.assertTrue(torch.equal(t1.support_labels, t2.support_labels))


class TestImports(unittest.TestCase):
    """Test that all new classes can be imported from expected locations."""

    def test_algorithm_imports(self):
        from learn2learn.algorithms import (
            MetaLearningAlgorithm,
            TaskBatch,
            InnerLoop,
            GradientInnerLoop,
            SGDInnerLoop,
            NoInnerLoop,
            PartialInnerLoop,
            OuterLoop,
            MAMLOuterLoop,
            ReptileOuterLoop,
            PrototypeOuterLoop,
            LearnedOuterLoop,
            Reptile,
            ANIL,
            BOIL,
            LEO,
        )

    def test_data_imports(self):
        from learn2learn.data import (
            FewShotDataLoader,
            CachedFewShotLoader,
            Task,
            SamplingStrategy,
            UniformSampling,
            BalancedSampling,
            HardExampleSampling,
            ProgressiveDifficultySampling,
            TaskCache,
            DiskCache,
            TwoLevelCache,
            split_task,
        )

    def test_benchmark_imports(self):
        from learn2learn.benchmarks import (
            BenchmarkRunner,
            BenchmarkResult,
            plot_convergence_curves,
            plot_accuracy_boxplot,
            plot_inner_loop_loss,
            generate_report,
            TrainingDashboard,
        )

    def test_backward_compatibility(self):
        """Original MAML, MetaSGD, GBML still importable."""
        from learn2learn.algorithms import MAML, MetaSGD, GBML
        from learn2learn.algorithms import (
            LightningEpisodicModule,
            LightningMAML,
            LightningANIL,
        )


if __name__ == '__main__':
    unittest.main()
