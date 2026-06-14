#!/usr/bin/env python3

r"""
Benchmarking module for comparing meta-learning algorithms.

Provides tools for running standardized evaluations, generating
visualizations, and monitoring training progress.
"""

from .runner import BenchmarkRunner, BenchmarkResult
from .visualization import (
    plot_convergence_curves,
    plot_accuracy_boxplot,
    plot_inner_loop_loss,
    generate_report,
)
from .dashboard import TrainingDashboard
