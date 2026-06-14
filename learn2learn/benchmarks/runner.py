#!/usr/bin/env python3

r"""
Benchmark runner for comparing meta-learning algorithms.

Provides a standardized framework for evaluating and comparing algorithms
on few-shot learning tasks with consistent metrics collection.
"""

import time
import json
import os
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional

import torch
from torch import nn


@dataclass
class BenchmarkResult:
    """

    **Description**

    Stores the results of a benchmark run for a single algorithm.
    """
    algorithm_name: str = ''
    benchmark_name: str = ''
    train_losses: List[float] = field(default_factory=list)
    val_accuracies: List[float] = field(default_factory=list)
    test_accuracies: List[float] = field(default_factory=list)
    inner_loop_losses: List[List[float]] = field(default_factory=list)
    wall_time: float = 0.0
    num_epochs: int = 0
    num_eval_tasks: int = 0
    config: Dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)

    def save(self, path):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, 'r') as f:
            data = json.load(f)
        return cls(**data)

    def summary(self):
        val_acc = self.val_accuracies[-1] if self.val_accuracies else 0.0
        test_acc = self.test_accuracies[-1] if self.test_accuracies else 0.0
        return {
            'algorithm': self.algorithm_name,
            'benchmark': self.benchmark_name,
            'final_val_accuracy': val_acc,
            'final_test_accuracy': test_acc,
            'wall_time_seconds': round(self.wall_time, 2),
            'num_epochs': self.num_epochs,
        }


class BenchmarkRunner:
    """

    **Description**

    Standardized benchmark runner for meta-learning algorithms.

    Evaluates algorithms on few-shot tasks with consistent metrics collection,
    including training loss, validation accuracy, test accuracy, and
    inner loop loss tracking.

    **Arguments**

    * **train_loader** - Training few-shot data loader (iterable of tasks).
    * **val_loader** - Validation few-shot data loader.
    * **test_loader** - Test few-shot data loader.
    * **benchmark_name** (str, *optional*, default='default') - Name of the benchmark.

    **Example**

    ~~~python
    runner = BenchmarkRunner(train_loader, val_loader, test_loader, benchmark_name='omniglot')
    result = runner.run(algorithm, num_epochs=50, num_eval_tasks=100, meta_lr=1e-3)
    print(result.summary())
    ~~~
    """

    def __init__(self, train_loader, val_loader, test_loader, benchmark_name='default'):
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.benchmark_name = benchmark_name

    def run(self, algorithm, num_epochs=50, num_eval_tasks=100, meta_lr=1e-3,
            meta_batch_size=1, seed=None, verbose=True):
        """

        **Description**

        Run a full benchmark evaluation of an algorithm.

        **Arguments**

        * **algorithm** (MetaLearningAlgorithm) - Algorithm to evaluate.
        * **num_epochs** (int) - Number of training epochs.
        * **num_eval_tasks** (int) - Number of tasks for validation/test evaluation.
        * **meta_lr** (float) - Meta-learning rate.
        * **meta_batch_size** (int) - Number of tasks per meta-update.
        * **seed** (int, *optional*) - Random seed.
        * **verbose** (bool) - Print progress.

        **Returns**

        * **result** (BenchmarkResult) - Benchmark results.
        """
        if seed is not None:
            torch.manual_seed(seed)
            import random
            random.seed(seed)

        optimizer = torch.optim.Adam(algorithm.parameters(), lr=meta_lr)
        result = BenchmarkResult(
            algorithm_name=algorithm.__class__.__name__,
            benchmark_name=self.benchmark_name,
            num_epochs=num_epochs,
            num_eval_tasks=num_eval_tasks,
            config={
                'meta_lr': meta_lr,
                'meta_batch_size': meta_batch_size,
                'num_epochs': num_epochs,
                'num_eval_tasks': num_eval_tasks,
                'seed': seed,
            },
        )

        start_time = time.time()
        train_iter = iter(self.train_loader)

        for epoch in range(num_epochs):
            # Training
            algorithm.train()
            epoch_loss = 0.0
            inner_losses = []

            for _ in range(meta_batch_size):
                optimizer.zero_grad()
                task = next(train_iter)
                loss, metrics = algorithm(task)
                if loss.requires_grad:
                    loss.backward()
                epoch_loss += loss.item()

                # Track inner loop losses if available
                if hasattr(algorithm, '_inner_loop_losses'):
                    inner_losses.append(algorithm._inner_loop_losses)

            optimizer.step()
            result.train_losses.append(epoch_loss / meta_batch_size)
            if inner_losses:
                result.inner_loop_losses.append(inner_losses)

            # Validation
            if (epoch + 1) % max(1, num_epochs // 10) == 0 or epoch == 0:
                val_acc = self._evaluate(algorithm, self.val_loader, num_eval_tasks)
                result.val_accuracies.append(val_acc)

                if verbose:
                    print(
                        f'Epoch {epoch+1}/{num_epochs} | '
                        f'Train Loss: {result.train_losses[-1]:.4f} | '
                        f'Val Acc: {val_acc:.4f}'
                    )

        # Final test evaluation
        test_acc = self._evaluate(algorithm, self.test_loader, num_eval_tasks)
        result.test_accuracies.append(test_acc)

        result.wall_time = time.time() - start_time

        if verbose:
            print(f'\nTest Accuracy: {test_acc:.4f} ({result.wall_time:.1f}s)')

        return result

    def _evaluate(self, algorithm, loader, num_tasks):
        """Evaluate algorithm on a set of tasks."""
        algorithm.eval()
        accuracies = []
        eval_iter = iter(loader)

        for _ in range(num_tasks):
            try:
                task = next(eval_iter)
            except StopIteration:
                eval_iter = iter(loader)
                task = next(eval_iter)

            with torch.no_grad():
                # For algorithms that need inner loop gradients (e.g. Reptile),
                # run adapt outside no_grad, then compute metrics in no_grad
                pass

            _, metrics = algorithm(task)
            accuracies.append(metrics['accuracy'])

        algorithm.train()
        return sum(accuracies) / max(len(accuracies), 1)

    def compare(self, algorithms, configs, num_runs=1, output_dir='results'):
        """

        **Description**

        Compare multiple algorithms on the same benchmark.

        **Arguments**

        * **algorithms** (dict) - Mapping from algorithm name to algorithm instance factory
            (callable that returns a new algorithm).
        * **configs** (dict) - Mapping from algorithm name to config dict with
            ``meta_lr``, ``num_epochs``, etc.
        * **num_runs** (int) - Number of independent runs (for statistical comparison).
        * **output_dir** (str) - Directory to save results.

        **Returns**

        * **all_results** (dict) - Mapping from algorithm name to list of BenchmarkResults.
        """
        all_results = {}
        os.makedirs(output_dir, exist_ok=True)

        for name, algo_factory in algorithms.items():
            cfg = configs.get(name, {})
            all_results[name] = []

            for run in range(num_runs):
                seed = cfg.get('seed', 42) + run
                algorithm = algo_factory()
                result = self.run(
                    algorithm,
                    num_epochs=cfg.get('num_epochs', 50),
                    num_eval_tasks=cfg.get('num_eval_tasks', 100),
                    meta_lr=cfg.get('meta_lr', 1e-3),
                    meta_batch_size=cfg.get('meta_batch_size', 1),
                    seed=seed,
                    verbose=True,
                )
                all_results[name].append(result)

                # Save individual result
                result.save(
                    os.path.join(output_dir, f'{name}_run{run}.json')
                )

        # Save comparison summary
        summary = {}
        for name, results in all_results.items():
            test_accs = [r.test_accuracies[-1] for r in results if r.test_accuracies]
            summary[name] = {
                'mean_test_accuracy': sum(test_accs) / max(len(test_accs), 1),
                'std_test_accuracy': _std(test_accs),
                'mean_wall_time': sum(r.wall_time for r in results) / max(len(results), 1),
            }

        with open(os.path.join(output_dir, 'comparison_summary.json'), 'w') as f:
            json.dump(summary, f, indent=2)

        return all_results


def _std(values):
    """Compute standard deviation."""
    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    return (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5
