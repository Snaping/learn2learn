#!/usr/bin/env python3

r"""
Compare MAML / ANIL / BOIL / LEO on a small few-shot benchmark and save comparison plots.

By default this runs on a synthetic, CPU-friendly `TensorDataset` so it completes in seconds and
needs no downloads:

    python benchmarks/compare_algorithms.py --dataset synthetic --iterations 50

An Omniglot variant (flattened to feature vectors) is available with `--dataset omniglot`
(requires the vision extras and a one-time download).

Per-algorithm hyper-parameters can be overridden via JSON files in `benchmarks/configs/`
(e.g. `benchmarks/configs/maml.json`).
"""

import argparse
import json
import os

import torch
from torch import nn

import learn2learn as l2l
from learn2learn.data import FewShotDataLoader
from learn2learn.benchmarks import (
    BenchmarkRunner,
    plot_convergence,
    plot_accuracy_boxplot,
    plot_walltime,
)

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.join(HERE, 'configs')

DEFAULTS = {
    'maml': {'fast_lr': 0.5, 'first_order': False},
    'anil': {'fast_lr': 0.5, 'first_order': False},
    'boil': {'fast_lr': 0.5, 'first_order': False},
    'leo': {'inner_lr': 0.1, 'kl_weight': 1e-3, 'orthogonality_weight': 1e-3},
}


def load_config(name):
    config = dict(DEFAULTS.get(name, {}))
    path = os.path.join(CONFIG_DIR, name + '.json')
    if os.path.exists(path):
        with open(path, 'r') as f:
            config.update(json.load(f))
    return config


class _FlattenedDataset(torch.utils.data.Dataset):
    r"""Wraps an (image, label) dataset to yield flattened float vectors and int labels."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.to_tensor = None
        try:
            import torchvision.transforms as T
            self.to_tensor = T.ToTensor()
        except ImportError:
            pass

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        x, y = self.dataset[index]
        if self.to_tensor is not None and not torch.is_tensor(x):
            x = self.to_tensor(x)
        x = torch.as_tensor(x, dtype=torch.float32).reshape(-1)
        return x, int(y)


def make_synthetic_dataset(num_classes, samples_per_class, features):
    n = num_classes * samples_per_class
    data = torch.randn(n, features)
    labels = torch.arange(num_classes).repeat_interleave(samples_per_class)
    # Add a per-class shift so tasks are learnable rather than pure noise.
    centers = torch.randn(num_classes, features) * 2.0
    data = data + centers[labels]
    return torch.utils.data.TensorDataset(data, labels)


def make_omniglot_dataset():
    dataset = l2l.vision.datasets.FullOmniglot(root='~/data', download=True)
    return _FlattenedDataset(dataset)


def build_loaders(args):
    if args.dataset == 'synthetic':
        samples_per_class = (args.shots + args.queries) * 4
        num_classes = max(args.ways * 4, 20)
        dataset = make_synthetic_dataset(num_classes, samples_per_class, args.features)
        input_size = args.features
    elif args.dataset == 'omniglot':
        dataset = make_omniglot_dataset()
        input_size = 28 * 28
    else:
        raise ValueError('Unknown dataset: {0}'.format(args.dataset))

    train_loader = FewShotDataLoader(
        dataset, ways=args.ways, shots=args.shots, query=args.queries, num_tasks=-1,
    )
    valid_loader = FewShotDataLoader(
        dataset, ways=args.ways, shots=args.shots, query=args.queries, num_tasks=-1,
    )
    return train_loader, valid_loader, input_size


def make_features(input_size, hidden):
    return nn.Sequential(
        nn.Linear(input_size, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
    )


def build_algorithms(args, input_size):
    hidden = args.hidden
    ways = args.ways
    specs = {}

    if 'maml' in args.algorithms:
        cfg = load_config('maml')

        def make_maml():
            model = nn.Sequential(make_features(input_size, hidden), nn.Linear(hidden, ways))
            return l2l.algorithms.MAML(
                model, lr=cfg['fast_lr'], first_order=cfg['first_order'],
            )
        specs['MAML'] = make_maml

    if 'anil' in args.algorithms:
        cfg = load_config('anil')

        def make_anil():
            features = make_features(input_size, hidden)
            classifier = nn.Linear(hidden, ways)
            return l2l.algorithms.ANIL(
                features, classifier, lr=cfg['fast_lr'], first_order=cfg['first_order'],
            )
        specs['ANIL'] = make_anil

    if 'boil' in args.algorithms:
        cfg = load_config('boil')

        def make_boil():
            features = make_features(input_size, hidden)
            classifier = nn.Linear(hidden, ways)
            return l2l.algorithms.BOIL(
                features, classifier, lr=cfg['fast_lr'], first_order=cfg['first_order'],
            )
        specs['BOIL'] = make_boil

    if 'leo' in args.algorithms:
        cfg = load_config('leo')

        def make_leo():
            return l2l.algorithms.LEO(
                input_size=input_size,
                ways=ways,
                hidden_size=hidden,
                latent_size=hidden,
                inner_lr=cfg['inner_lr'],
                adaptation_steps=args.adaptation_steps,
                kl_weight=cfg['kl_weight'],
                orthogonality_weight=cfg['orthogonality_weight'],
            )
        specs['LEO'] = {
            'factory': make_leo,
            'fast_adapt': l2l.algorithms.leo_fast_adapt,
        }

    return specs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['synthetic', 'omniglot'], default='synthetic')
    parser.add_argument('--algorithms', nargs='+',
                        default=['maml', 'anil', 'boil', 'leo'])
    parser.add_argument('--iterations', type=int, default=50)
    parser.add_argument('--ways', type=int, default=5)
    parser.add_argument('--shots', type=int, default=1)
    parser.add_argument('--queries', type=int, default=15)
    parser.add_argument('--adaptation-steps', type=int, default=1)
    parser.add_argument('--meta-batch-size', type=int, default=8)
    parser.add_argument('--meta-lr', type=float, default=0.005)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--features', type=int, default=64,
                        help='Feature dimensionality for the synthetic dataset.')
    parser.add_argument('--seeds', nargs='+', type=int, default=[42])
    parser.add_argument('--output', default=os.path.join(HERE, 'results'))
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    train_loader, valid_loader, input_size = build_loaders(args)
    specs = build_algorithms(args, input_size)

    runner = BenchmarkRunner(
        train_loader,
        valid_loader,
        ways=args.ways,
        shots=args.shots,
        queries=args.queries,
        adaptation_steps=args.adaptation_steps,
        meta_batch_size=args.meta_batch_size,
        iterations=args.iterations,
        meta_lr=args.meta_lr,
        seeds=args.seeds,
    )
    df = runner.run(specs)

    csv_path = os.path.join(args.output, 'results.csv')
    df.to_csv(csv_path, index=False)
    plot_convergence(df, metric='accuracy', split='valid',
                     save_path=os.path.join(args.output, 'convergence_accuracy.png'))
    plot_convergence(df, metric='error', split='train',
                     save_path=os.path.join(args.output, 'convergence_loss.png'))
    plot_accuracy_boxplot(df, split='valid',
                          save_path=os.path.join(args.output, 'accuracy_boxplot.png'))
    plot_walltime(df, save_path=os.path.join(args.output, 'walltime.png'))
    print('Wrote results and plots to', args.output)


if __name__ == '__main__':
    main()
