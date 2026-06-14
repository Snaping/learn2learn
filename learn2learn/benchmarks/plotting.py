#!/usr/bin/env python3

r"""
Matplotlib plotting helpers for `BenchmarkRunner` results.

Every function takes the tidy `pandas.DataFrame` produced by
`learn2learn.benchmarks.BenchmarkRunner.run` (columns: `algorithm`, `seed`, `iteration`,
`train_error`, `train_accuracy`, `valid_error`, `valid_accuracy`, `wall_time`) and renders a
single comparison figure. `matplotlib` is imported lazily so importing this module never forces
the dependency; `seaborn` is used only for styling when present.
"""


def _get_plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover - matplotlib is an optional dependency
        raise ImportError(
            'learn2learn.benchmarks.plotting requires matplotlib. '
            'Install it with `pip install matplotlib`.'
        ) from e
    try:  # optional, prettier defaults
        import seaborn as sns
        sns.set_theme(style='whitegrid')
    except ImportError:
        pass
    return plt


def _finalize(fig, ax, save_path):
    if save_path is not None:
        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    return ax


def plot_convergence(df, metric='accuracy', split='valid', ax=None, save_path=None,
                     show_std=True):
    r"""Plots `{split}_{metric}` versus iteration, one line per algorithm.

    When multiple seeds are present, the line is the per-iteration mean across seeds and a
    shaded band shows +/- one standard deviation.

    **Arguments**

    * **df** (DataFrame) - Results from `BenchmarkRunner.run`.
    * **metric** (str, *optional*, default='accuracy') - `'accuracy'` or `'error'`.
    * **split** (str, *optional*, default='valid') - `'valid'` or `'train'`.
    * **ax** (Axes, *optional*) - Existing axes to draw on.
    * **save_path** (str, *optional*) - If given, the figure is saved here.
    * **show_std** (bool, *optional*, default=True) - Shade the seed standard deviation.
    """
    plt = _get_plt()
    column = '{0}_{1}'.format(split, metric)
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4.5))
    else:
        fig = ax.figure
    for name, group in df.groupby('algorithm'):
        stats = group.groupby('iteration')[column].agg(['mean', 'std'])
        iterations = stats.index.values
        means = stats['mean'].values
        line = ax.plot(iterations, means, marker='o', markersize=3, label=name)[0]
        if show_std:
            stds = stats['std'].fillna(0.0).values
            ax.fill_between(
                iterations, means - stds, means + stds,
                alpha=0.2, color=line.get_color(),
            )
    ax.set_xlabel('meta-iteration')
    ax.set_ylabel('{0} {1}'.format(split, metric))
    ax.set_title('Convergence ({0} {1})'.format(split, metric))
    ax.legend()
    return _finalize(fig, ax, save_path)


def _final_rows(df):
    r"""Rows at each algorithm's last logged iteration (one per seed)."""
    parts = []
    for name, group in df.groupby('algorithm'):
        last_iteration = group['iteration'].max()
        parts.append(group[group['iteration'] == last_iteration])
    return parts


def plot_accuracy_boxplot(df, split='valid', ax=None, save_path=None):
    r"""Box plot of final `{split}_accuracy` across seeds, one box per algorithm.

    **Arguments**

    * **df** (DataFrame) - Results from `BenchmarkRunner.run`.
    * **split** (str, *optional*, default='valid') - `'valid'` or `'train'`.
    * **ax** (Axes, *optional*) - Existing axes to draw on.
    * **save_path** (str, *optional*) - If given, the figure is saved here.
    """
    plt = _get_plt()
    column = '{0}_accuracy'.format(split)
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4.5))
    else:
        fig = ax.figure
    names = []
    data = []
    for part in _final_rows(df):
        names.append(part['algorithm'].iloc[0])
        data.append(part[column].values)
    ax.boxplot(data, labels=names, showmeans=True)
    ax.set_ylabel('final {0} accuracy'.format(split))
    ax.set_title('Final {0} accuracy across seeds'.format(split))
    return _finalize(fig, ax, save_path)


def plot_walltime(df, ax=None, save_path=None):
    r"""Bar chart of mean total wall-clock time (seconds) per algorithm.

    **Arguments**

    * **df** (DataFrame) - Results from `BenchmarkRunner.run`.
    * **ax** (Axes, *optional*) - Existing axes to draw on.
    * **save_path** (str, *optional*) - If given, the figure is saved here.
    """
    plt = _get_plt()
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4.5))
    else:
        fig = ax.figure
    names = []
    times = []
    for part in _final_rows(df):
        names.append(part['algorithm'].iloc[0])
        times.append(float(part['wall_time'].mean()))
    ax.bar(names, times)
    ax.set_ylabel('wall-clock time (s)')
    ax.set_title('Total training time')
    return _finalize(fig, ax, save_path)
