#!/usr/bin/env python3

r"""
Visualization tools for benchmark results.

Generates convergence curves, accuracy box plots, inner loop loss plots,
and summary reports using matplotlib.
"""

import os
import json
from typing import Dict, List, Optional

try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def _check_matplotlib():
    if not HAS_MATPLOTLIB:
        raise ImportError(
            'matplotlib is required for visualization. '
            'Install it with: pip install matplotlib'
        )


def plot_convergence_curves(results, save_path=None, title='Convergence Curves',
                            figsize=(10, 6)):
    """

    **Description**

    Plot convergence curves (training loss and validation accuracy) for
    multiple algorithms.

    **Arguments**

    * **results** (dict) - Mapping from algorithm name to ``BenchmarkResult`` or
        list of ``BenchmarkResult`` (for multiple runs).
    * **save_path** (str, *optional*) - Path to save the figure. If None, displays it.
    * **title** (str) - Figure title.
    * **figsize** (tuple) - Figure size.

    **Returns**

    * **fig** - matplotlib Figure object.
    """
    _check_matplotlib()

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Left: Training Loss
    ax_loss = axes[0]
    for name, result_list in results.items():
        if not isinstance(result_list, list):
            result_list = [result_list]
        for result in result_list:
            if result.train_losses:
                ax_loss.plot(result.train_losses, alpha=0.7)
        # Plot mean if multiple runs
        if len(result_list) > 1:
            max_len = min(len(r.train_losses) for r in result_list)
            mean_losses = [
                sum(r.train_losses[i] for r in result_list) / len(result_list)
                for i in range(max_len)
            ]
            ax_loss.plot(mean_losses, label=name, linewidth=2)
        elif result_list:
            ax_loss.plot(result_list[0].train_losses, label=name, linewidth=2)

    ax_loss.set_xlabel('Epoch')
    ax_loss.set_ylabel('Training Loss')
    ax_loss.set_title('Training Loss')
    ax_loss.legend()
    ax_loss.grid(True, alpha=0.3)

    # Right: Validation Accuracy
    ax_acc = axes[1]
    for name, result_list in results.items():
        if not isinstance(result_list, list):
            result_list = [result_list]
        for result in result_list:
            if result.val_accuracies:
                ax_acc.plot(result.val_accuracies, alpha=0.7)
        if len(result_list) > 1:
            max_len = min(len(r.val_accuracies) for r in result_list)
            mean_accs = [
                sum(r.val_accuracies[i] for r in result_list) / len(result_list)
                for i in range(max_len)
            ]
            ax_acc.plot(mean_accs, label=name, linewidth=2)
        elif result_list:
            ax_acc.plot(result_list[0].val_accuracies, label=name, linewidth=2)

    ax_acc.set_xlabel('Epoch')
    ax_acc.set_ylabel('Validation Accuracy')
    ax_acc.set_title('Validation Accuracy')
    ax_acc.legend()
    ax_acc.grid(True, alpha=0.3)
    ax_acc.yaxis.set_major_formatter(ticker.PercentFormatter(1.0))

    fig.suptitle(title)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


def plot_accuracy_boxplot(results, save_path=None, title='Test Accuracy Comparison',
                          figsize=(8, 6)):
    """

    **Description**

    Plot box plots of test accuracies across multiple runs for each algorithm.

    **Arguments**

    * **results** (dict) - Mapping from algorithm name to list of ``BenchmarkResult``.
    * **save_path** (str, *optional*) - Path to save the figure.
    * **title** (str) - Figure title.
    * **figsize** (tuple) - Figure size.

    **Returns**

    * **fig** - matplotlib Figure object.
    """
    _check_matplotlib()

    fig, ax = plt.subplots(figsize=figsize)

    names = []
    data = []
    for name, result_list in results.items():
        if not isinstance(result_list, list):
            result_list = [result_list]
        accs = [r.test_accuracies[-1] for r in result_list if r.test_accuracies]
        if accs:
            names.append(name)
            data.append(accs)

    if data:
        bp = ax.boxplot(data, labels=names, patch_artist=True, widths=0.6)
        colors = plt.cm.Set2([i / len(names) for i in range(len(names))])
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)

    ax.set_ylabel('Test Accuracy')
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis='y')
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(1.0))

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


def plot_inner_loop_loss(result, task_indices=None, save_path=None,
                         title='Inner Loop Loss', figsize=(10, 5)):
    """

    **Description**

    Plot inner loop loss curves showing how the loss decreases during adaptation.

    **Arguments**

    * **result** (BenchmarkResult) - Benchmark result with inner_loop_losses.
    * **task_indices** (list, *optional*) - Which task indices to plot. If None, plots first 5.
    * **save_path** (str, *optional*) - Path to save the figure.
    * **title** (str) - Figure title.
    * **figsize** (tuple) - Figure size.

    **Returns**

    * **fig** - matplotlib Figure object.
    """
    _check_matplotlib()

    fig, ax = plt.subplots(figsize=figsize)

    inner_losses = result.inner_loop_losses
    if not inner_losses:
        ax.text(0.5, 0.5, 'No inner loop loss data available.',
                ha='center', va='center', transform=ax.transAxes)
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        return fig

    if task_indices is None:
        task_indices = list(range(min(5, len(inner_losses))))

    for idx in task_indices:
        if idx < len(inner_losses):
            losses = inner_losses[idx]
            if isinstance(losses, list):
                # Flatten nested lists
                flat = []
                for item in losses:
                    if isinstance(item, list):
                        flat.extend(item)
                    else:
                        flat.append(item)
                losses = flat
            ax.plot(losses, label=f'Task {idx}', alpha=0.8)

    ax.set_xlabel('Inner Loop Step')
    ax.set_ylabel('Loss')
    ax.set_title(f'{title} ({result.algorithm_name})')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


def generate_report(results, save_path=None, title='Benchmark Report'):
    """

    **Description**

    Generate a comprehensive visual report with all plot types.

    **Arguments**

    * **results** (dict) - Mapping from algorithm name to list of ``BenchmarkResult``.
    * **save_path** (str, *optional*) - Directory to save report files.
    * **title** (str) - Report title.

    **Returns**

    * **summary** (dict) - Summary statistics for all algorithms.
    """
    _check_matplotlib()

    if save_path:
        os.makedirs(save_path, exist_ok=True)

    # 1. Convergence curves
    convergence_path = os.path.join(save_path, 'convergence_curves.png') if save_path else None
    plot_convergence_curves(results, save_path=convergence_path, title=title)
    plt.close('all')

    # 2. Accuracy boxplot
    boxplot_path = os.path.join(save_path, 'accuracy_boxplot.png') if save_path else None
    plot_accuracy_boxplot(results, save_path=boxplot_path, title=f'{title} - Test Accuracy')
    plt.close('all')

    # 3. Inner loop loss (first algorithm)
    first_name = list(results.keys())[0] if results else None
    if first_name:
        first_results = results[first_name]
        if isinstance(first_results, list) and first_results:
            first_result = first_results[0]
        elif not isinstance(first_results, list):
            first_result = first_results
        else:
            first_result = None

        if first_result is not None:
            inner_path = os.path.join(save_path, 'inner_loop_loss.png') if save_path else None
            plot_inner_loop_loss(first_result, save_path=inner_path, title=title)
            plt.close('all')

    # 4. Generate summary table
    summary = {}
    for name, result_list in results.items():
        if not isinstance(result_list, list):
            result_list = [result_list]
        test_accs = [r.test_accuracies[-1] for r in result_list if r.test_accuracies]
        wall_times = [r.wall_time for r in result_list]
        summary[name] = {
            'mean_test_accuracy': sum(test_accs) / max(len(test_accs), 1),
            'std_test_accuracy': _std(test_accs),
            'mean_wall_time': sum(wall_times) / max(len(wall_times), 1),
            'num_runs': len(result_list),
        }

    # Save summary JSON
    if save_path:
        with open(os.path.join(save_path, 'summary.json'), 'w') as f:
            json.dump(summary, f, indent=2)

        # Generate text summary
        lines = [f'# {title}\n']
        lines.append(f'{"Algorithm":<20} {"Test Acc":>10} {"Std":>8} {"Time (s)":>10}')
        lines.append('-' * 50)
        for name, stats in summary.items():
            lines.append(
                f'{name:<20} {stats["mean_test_accuracy"]:>10.4f} '
                f'{stats["std_test_accuracy"]:>8.4f} '
                f'{stats["mean_wall_time"]:>10.2f}'
            )

        with open(os.path.join(save_path, 'summary.txt'), 'w') as f:
            f.write('\n'.join(lines))

    return summary


def _std(values):
    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    return (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5
