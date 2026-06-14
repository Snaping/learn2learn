#!/usr/bin/env python3

r"""
A lightweight training monitor: CSV logging, an optional live matplotlib figure, and an
optional TensorBoard sink.

`TrainingMonitor` is meant to be dropped into a meta-training loop (e.g. to watch inner-loop
losses or per-iteration meta metrics). It always logs to CSV; the live plot and TensorBoard
sink are best-effort and silently degrade when `matplotlib` / `torch.utils.tensorboard` are not
available, so the monitor never adds a hard dependency.
"""

import csv
import warnings
from collections import defaultdict


class TrainingMonitor(object):

    r"""
    [[Source]](https://github.com/learnables/learn2learn/blob/master/learn2learn/benchmarks/monitor.py)

    **Description**

    Logs scalar training metrics to CSV and, optionally, to a live matplotlib figure and/or
    TensorBoard.

    The set of metrics is inferred from the first `log` call; subsequent calls should pass the
    same keys.

    **Arguments**

    * **csv_path** (str, *optional*, default=None) - Path to a CSV log file. If None, no CSV is
        written.
    * **live** (bool, *optional*, default=False) - Render a live-updating figure (one subplot
        per metric). Disabled automatically if matplotlib is unavailable.
    * **tensorboard_dir** (str, *optional*, default=None) - If given (and TensorBoard is
        installed), scalars are also written there.

    **Example**
    ~~~python
    monitor = TrainingMonitor(csv_path='run.csv', live=True)
    for it in range(iterations):
        error, acc = train_step()
        monitor.log(it, loss=error, accuracy=acc)
    monitor.close()
    ~~~
    """

    def __init__(self, csv_path=None, live=False, tensorboard_dir=None):
        self.csv_path = csv_path
        self.live = live
        self._fieldnames = None
        self._csv_file = None
        self._csv_writer = None

        self._history = defaultdict(list)
        self._steps = []
        self._plt = None
        self._fig = None
        self._axes = None
        if self.live:
            self._init_live()

        self._tb_writer = None
        if tensorboard_dir is not None:
            self._init_tensorboard(tensorboard_dir)

    def _init_live(self):
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            warnings.warn('TrainingMonitor: matplotlib not available; live plot disabled.')
            self.live = False
            return
        self._plt = plt
        plt.ion()

    def _init_tensorboard(self, tensorboard_dir):
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            warnings.warn(
                'TrainingMonitor: TensorBoard not available; tensorboard logging disabled.'
            )
            return
        self._tb_writer = SummaryWriter(log_dir=tensorboard_dir)

    def _init_csv(self, metric_names):
        self._fieldnames = ['step'] + list(metric_names)
        self._csv_file = open(self.csv_path, 'w', newline='')
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self._fieldnames)
        self._csv_writer.writeheader()

    def _build_axes(self, metric_names):
        n = len(metric_names)
        self._fig, axes = self._plt.subplots(n, 1, figsize=(7, 2.5 * n), squeeze=False)
        self._axes = {name: axes[i, 0] for i, name in enumerate(metric_names)}

    def _redraw(self):
        for name, ax in self._axes.items():
            ax.clear()
            ax.plot(self._steps, self._history[name], marker='o', markersize=3)
            ax.set_title(name)
            ax.set_xlabel('step')
        self._fig.tight_layout()
        self._fig.canvas.draw()
        self._fig.canvas.flush_events()
        self._plt.pause(0.001)

    def log(self, step, **metrics):
        r"""Records `metrics` (keyword scalars) at the given `step`."""
        if self.csv_path is not None and self._csv_writer is None:
            self._init_csv(metrics.keys())
        if self._csv_writer is not None:
            row = {'step': step}
            row.update({k: float(v) for k, v in metrics.items()})
            self._csv_writer.writerow(row)
            self._csv_file.flush()

        if self._tb_writer is not None:
            for name, value in metrics.items():
                self._tb_writer.add_scalar(name, float(value), step)

        if self.live:
            if self._axes is None:
                self._build_axes(list(metrics.keys()))
            self._steps.append(step)
            for name, value in metrics.items():
                self._history[name].append(float(value))
            self._redraw()

    def close(self, save_path=None):
        r"""Flushes and closes the CSV / TensorBoard sinks; optionally saves the live figure."""
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
        if self._tb_writer is not None:
            self._tb_writer.close()
            self._tb_writer = None
        if self._fig is not None:
            if save_path is not None:
                self._fig.savefig(save_path, dpi=150, bbox_inches='tight')
            if self._plt is not None:
                self._plt.ioff()
