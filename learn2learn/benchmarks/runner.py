#!/usr/bin/env python3

r"""
A small, dependency-light benchmarking harness for gradient-based meta-learning.

`BenchmarkRunner` trains one or more algorithms under an identical protocol -- same task
loaders, ways/shots, meta-batch size, iteration budget, and set of random seeds -- and records
per-iteration training/validation loss and accuracy plus cumulative wall-clock time. The result
is a tidy `pandas.DataFrame` (one row per logged iteration per algorithm per seed) that the
plotting helpers in `learn2learn.benchmarks.plotting` consume directly.

The harness reuses `learn2learn.algorithms.fast_adapt` for the support/query inner loop, and
mirrors the meta-batch gradient-averaging of `GradientOuterLoop`. Algorithms whose inner loop
does not follow the standard `adapt(loss)` signature (notably `LEO`) can supply a custom
fast-adapt function in their spec.
"""

import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from learn2learn.algorithms.loops import fast_adapt as default_fast_adapt

try:
    import pandas as pd
except ImportError:  # pragma: no cover - pandas is an optional benchmark dependency
    pd = None


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _unpack_spec(spec):
    r"""Normalize an algorithm spec into `(factory, fast_adapt_fn)`.

    Accepts a bare factory callable, a `(factory, fast_adapt_fn)` tuple, or a dict with a
    `'factory'` key and optional `'fast_adapt'` key.
    """
    if isinstance(spec, dict):
        return spec['factory'], spec.get('fast_adapt', default_fast_adapt)
    if isinstance(spec, (tuple, list)):
        factory, fast_adapt_fn = spec
        return factory, fast_adapt_fn
    return spec, default_fast_adapt


class BenchmarkRunner(object):

    r"""
    [[Source]](https://github.com/learnables/learn2learn/blob/master/learn2learn/benchmarks/runner.py)

    **Description**

    Trains and evaluates meta-learning algorithms under a shared protocol and records their
    convergence and wall-clock behavior.

    **Arguments**

    * **train_tasks** - A task source exposing `.sample()` (e.g. a `FewShotDataLoader` or
        `Taskset`) used for meta-training.
    * **valid_tasks** (*optional*, default=None) - A task source for evaluation. Defaults to
        `train_tasks`.
    * **ways** (int, *optional*, default=5) - Classes per task.
    * **shots** (int, *optional*, default=1) - Support samples per class.
    * **queries** (int, *optional*, default=None) - Query samples per class (inferred when
        None).
    * **adaptation_steps** (int, *optional*, default=1) - Inner-loop steps.
    * **meta_batch_size** (int, *optional*, default=16) - Tasks per meta-update.
    * **iterations** (int, *optional*, default=100) - Number of meta-updates.
    * **meta_lr** (float, *optional*, default=0.003) - Outer-loop (Adam) learning rate.
    * **eval_every** (int, *optional*, default=10) - Evaluate (and log) every this-many
        iterations.
    * **eval_tasks** (int, *optional*, default=16) - Number of tasks averaged per evaluation.
    * **device** (torch.device, *optional*, default=None) - Compute device.
    * **loss** (callable, *optional*, default=cross_entropy) - Loss `loss(logits, targets)`.
    * **seeds** (iterable, *optional*, default=(42,)) - Random seeds; each algorithm is run
        once per seed.

    **Example**
    ~~~python
    runner = BenchmarkRunner(train_loader, valid_loader, ways=5, shots=1, iterations=100)
    df = runner.run({
        'MAML': lambda: l2l.algorithms.MAML(model(), lr=0.5),
        'LEO': {'factory': lambda: l2l.algorithms.LEO(640, ways=5),
                'fast_adapt': l2l.algorithms.leo_fast_adapt},
    })
    ~~~
    """

    def __init__(
            self,
            train_tasks,
            valid_tasks=None,
            ways=5,
            shots=1,
            queries=None,
            adaptation_steps=1,
            meta_batch_size=16,
            iterations=100,
            meta_lr=0.003,
            eval_every=10,
            eval_tasks=16,
            device=None,
            loss=None,
            seeds=(42,),
    ):
        self.train_tasks = train_tasks
        self.valid_tasks = valid_tasks if valid_tasks is not None else train_tasks
        self.ways = ways
        self.shots = shots
        self.queries = queries
        self.adaptation_steps = adaptation_steps
        self.meta_batch_size = meta_batch_size
        self.iterations = iterations
        self.meta_lr = meta_lr
        self.eval_every = eval_every
        self.eval_tasks = eval_tasks
        self.device = device
        self.loss = loss if loss is not None else F.cross_entropy
        self.seeds = list(seeds)
        self.records = []

    def _adapt(self, fast_adapt_fn, algorithm, tasks):
        batch = tasks.sample()
        learner = algorithm.clone()
        return fast_adapt_fn(
            batch,
            learner,
            self.loss,
            self.adaptation_steps,
            self.shots,
            self.ways,
            device=self.device,
            queries=self.queries,
        )

    def _train_step(self, fast_adapt_fn, algorithm, optimizer):
        optimizer.zero_grad()
        total_error = 0.0
        total_accuracy = 0.0
        for _ in range(self.meta_batch_size):
            error, acc = self._adapt(fast_adapt_fn, algorithm, self.train_tasks)
            error.backward()
            total_error += error.item()
            total_accuracy += acc.item()
        for p in algorithm.parameters():
            if p.grad is not None:
                p.grad.data.mul_(1.0 / self.meta_batch_size)
        optimizer.step()
        return total_error / self.meta_batch_size, total_accuracy / self.meta_batch_size

    def _evaluate(self, fast_adapt_fn, algorithm):
        total_error = 0.0
        total_accuracy = 0.0
        for _ in range(self.eval_tasks):
            error, acc = self._adapt(fast_adapt_fn, algorithm, self.valid_tasks)
            total_error += error.item()
            total_accuracy += acc.item()
        return total_error / self.eval_tasks, total_accuracy / self.eval_tasks

    def run(self, algorithms):
        r"""Trains every algorithm in `algorithms` and returns a results `DataFrame`.

        `algorithms` maps a name to a spec: a factory callable returning a fresh algorithm, a
        `(factory, fast_adapt_fn)` tuple, or a dict `{'factory': ..., 'fast_adapt': ...}`.
        """
        if pd is None:
            raise ImportError(
                'BenchmarkRunner.run requires pandas. Install it with `pip install pandas`.'
            )
        self.records = []
        for name, spec in algorithms.items():
            factory, fast_adapt_fn = _unpack_spec(spec)
            for seed in self.seeds:
                _set_seed(seed)
                algorithm = factory()
                if self.device is not None:
                    algorithm = algorithm.to(self.device)
                optimizer = torch.optim.Adam(algorithm.parameters(), lr=self.meta_lr)
                start = time.perf_counter()
                for iteration in range(1, self.iterations + 1):
                    train_error, train_accuracy = self._train_step(
                        fast_adapt_fn, algorithm, optimizer,
                    )
                    if iteration % self.eval_every == 0 or iteration == self.iterations:
                        valid_error, valid_accuracy = self._evaluate(
                            fast_adapt_fn, algorithm,
                        )
                        self.records.append({
                            'algorithm': name,
                            'seed': seed,
                            'iteration': iteration,
                            'train_error': train_error,
                            'train_accuracy': train_accuracy,
                            'valid_error': valid_error,
                            'valid_accuracy': valid_accuracy,
                            'wall_time': time.perf_counter() - start,
                        })
        return pd.DataFrame(self.records)
