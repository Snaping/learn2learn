#!/usr/bin/env python3

r"""
Benchmarking utilities for comparing meta-learning algorithms.

* `BenchmarkRunner` - trains/evaluates algorithms under a shared protocol and returns a tidy
  results table.
* `plot_convergence` / `plot_accuracy_boxplot` / `plot_walltime` - matplotlib comparison plots.
* `TrainingMonitor` - CSV + optional live-plot / TensorBoard logging for a training loop.

Heavy/optional dependencies (`pandas`, `matplotlib`, `seaborn`, `tensorboard`) are imported
lazily, so importing this package never forces them.
"""

from .runner import BenchmarkRunner
from .plotting import (
    plot_convergence,
    plot_accuracy_boxplot,
    plot_walltime,
)
from .monitor import TrainingMonitor
