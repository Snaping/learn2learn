#!/usr/bin/env python3

"""
Benchmark CLI script for comparing meta-learning algorithms.

Usage:
    python scripts/benchmark.py --algorithms maml,anil --benchmark omniglot --epochs 2 --num_eval_tasks 5
    python scripts/benchmark.py --algorithms maml,reptile,protonet --benchmark mini-imagenet --epochs 50
    python scripts/benchmark.py --algorithms all --benchmark omniglot --epochs 10 --output results/
"""

import argparse
import os
import sys
import json

import torch


def get_algorithm(name, ways, model_kwargs=None):
    """Factory function to create algorithm instances."""
    from learn2learn.algorithms.maml import MAML
    from learn2learn.algorithms.reptile import Reptile
    from learn2learn.algorithms.anil import ANIL
    from learn2learn.algorithms.boil import BOIL
    from learn2learn.algorithms.base import MetaLearningAlgorithm
    from learn2learn.algorithms.inner_loops import GradientInnerLoop, NoInnerLoop
    from learn2learn.algorithms.outer_loops import MAMLOuterLoop, PrototypeOuterLoop

    model_kwargs = model_kwargs or {}

    # Create a simple model for benchmarking
    model = _build_model(name, ways, model_kwargs)

    algorithms = {
        'maml': lambda: _wrap_mamlv2(model, ways),
        'reptile': lambda: Reptile(model, lr=0.05, meta_lr=1.0, num_steps=5),
        'anil': lambda: ANIL(model, lr=0.01, num_steps=5),
        'boil': lambda: BOIL(model, lr=0.01, num_steps=5, variant='body'),
    }

    if name not in algorithms:
        raise ValueError(
            f'Unknown algorithm: {name}. Available: {list(algorithms.keys())}'
        )
    return algorithms[name]()


def _build_model(algo_name, ways, kwargs):
    """Build a simple model for benchmarking."""
    input_size = kwargs.get('input_size', 784)
    hidden_size = kwargs.get('hidden_size', 64)

    features = torch.nn.Sequential(
        torch.nn.Linear(input_size, hidden_size),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden_size, hidden_size),
        torch.nn.ReLU(),
    )
    classifier = torch.nn.Linear(hidden_size, ways)

    class SimpleModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.features = features
            self.classifier = classifier

        def forward(self, x):
            if x.dim() > 2:
                x = x.view(x.size(0), -1)
            x = self.features(x)
            return self.classifier(x)

    return SimpleModel()


def _wrap_mamlv2(model, ways):
    """Create a MAMLv2-style wrapper using the new abstractions."""
    from learn2learn.algorithms.base import MetaLearningAlgorithm
    from learn2learn.algorithms.inner_loops import GradientInnerLoop
    from learn2learn.algorithms.outer_loops import MAMLOuterLoop

    class MAMLv2(MetaLearningAlgorithm):
        def __init__(self, model):
            inner = GradientInnerLoop(lr=0.01, num_steps=5, first_order=False)
            outer = MAMLOuterLoop()
            super().__init__(model, inner, outer)

        def adapt(self, support_data, support_labels, **kwargs):
            return self.inner_loop.adapt(
                self.model, support_data, support_labels, self.loss_fn,
            )

        def meta_update(self, query_data, query_labels, adapted_model=None, **kwargs):
            return self.outer_loop.meta_update(
                self.model, adapted_model, query_data, query_labels, self.loss_fn,
            )

    return MAMLv2(model)


def build_dummy_loaders(ways, shots, queries, input_size, num_train_tasks=100,
                        num_eval_tasks=20):
    """Build dummy data loaders for quick benchmarking without real datasets."""
    from learn2learn.data.few_shot_loader import FewShotDataLoader
    from learn2learn.data.cache import TaskCache

    # Create a simple synthetic dataset
    samples_per_class = shots + queries
    num_classes = ways * 4  # 4x the number of ways for variety

    data = torch.randn(num_classes * samples_per_class, input_size)
    labels = torch.arange(num_classes).repeat_interleave(samples_per_class)
    dataset = torch.utils.data.TensorDataset(data, labels)

    train_loader = FewShotDataLoader(
        dataset, ways=ways, shots=shots, queries=queries,
        num_tasks=num_train_tasks, seed=42,
    )
    val_loader = FewShotDataLoader(
        dataset, ways=ways, shots=shots, queries=queries,
        num_tasks=num_eval_tasks, seed=123,
    )
    test_loader = FewShotDataLoader(
        dataset, ways=ways, shots=shots, queries=queries,
        num_tasks=num_eval_tasks, seed=456,
    )
    return train_loader, val_loader, test_loader


def main():
    parser = argparse.ArgumentParser(description='Meta-Learning Benchmark Tool')
    parser.add_argument(
        '--algorithms', type=str, default='maml',
        help='Comma-separated list of algorithms (maml,reptile,anil,boil,all)',
    )
    parser.add_argument('--benchmark', type=str, default='synthetic',
                        help='Benchmark name (synthetic, omniglot, mini-imagenet)')
    parser.add_argument('--epochs', type=int, default=5, help='Number of training epochs')
    parser.add_argument('--num_eval_tasks', type=int, default=20,
                        help='Number of evaluation tasks')
    parser.add_argument('--meta_lr', type=float, default=1e-3, help='Meta learning rate')
    parser.add_argument('--ways', type=int, default=5, help='N-way')
    parser.add_argument('--shots', type=int, default=5, help='K-shot')
    parser.add_argument('--queries', type=int, default=15, help='Query samples per class')
    parser.add_argument('--output', type=str, default='results',
                        help='Output directory for results')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--visualize', action='store_true',
                        help='Generate visualization charts')
    parser.add_argument('--dashboard', action='store_true',
                        help='Start training dashboard')

    args = parser.parse_args()

    # Parse algorithms
    if args.algorithms == 'all':
        algo_names = ['maml', 'reptile', 'anil', 'boil']
    else:
        algo_names = [a.strip() for a in args.algorithms.split(',')]

    print(f'Benchmark: {args.benchmark}')
    print(f'Algorithms: {", ".join(algo_names)}')
    print(f'Epochs: {args.epochs} | Eval tasks: {args.num_eval_tasks}')
    print(f'Ways: {args.ways} | Shots: {args.shots} | Queries: {args.queries}')
    print('-' * 60)

    # Build data loaders
    input_size = 784  # Default for synthetic
    train_loader, val_loader, test_loader = build_dummy_loaders(
        args.ways, args.shots, args.queries, input_size,
        num_train_tasks=max(100, args.epochs * 10),
        num_eval_tasks=args.num_eval_tasks,
    )

    # Start dashboard if requested
    dashboard = None
    if args.dashboard:
        try:
            from learn2learn.benchmarks.dashboard import TrainingDashboard
            dashboard = TrainingDashboard(port=8080)
            dashboard.start()
            print(f'Dashboard running at {dashboard.url}')
        except Exception as e:
            print(f'Could not start dashboard: {e}')

    # Run benchmarks
    from learn2learn.benchmarks.runner import BenchmarkRunner
    runner = BenchmarkRunner(train_loader, val_loader, test_loader,
                             benchmark_name=args.benchmark)

    all_results = {}
    os.makedirs(args.output, exist_ok=True)

    for algo_name in algo_names:
        print(f'\nRunning {algo_name}...')
        algorithm = get_algorithm(algo_name, args.ways,
                                  {'input_size': input_size})

        result = runner.run(
            algorithm,
            num_epochs=args.epochs,
            num_eval_tasks=args.num_eval_tasks,
            meta_lr=args.meta_lr,
            seed=args.seed,
        )

        all_results[algo_name] = [result]
        result.save(os.path.join(args.output, f'{algo_name}_result.json'))

        # Log to dashboard
        if dashboard:
            dashboard.log_metrics(args.epochs, {
                'train_loss': result.train_losses[-1] if result.train_losses else 0,
                'val_accuracy': result.val_accuracies[-1] if result.val_accuracies else 0,
            })

    # Generate visualizations
    if args.visualize:
        try:
            from learn2learn.benchmarks.visualization import generate_report
            summary = generate_report(all_results, save_path=args.output)
            print('\n' + '=' * 60)
            print('Summary:')
            for name, stats in summary.items():
                print(
                    f'  {name}: {stats["mean_test_accuracy"]:.4f} '
                    f'(+/- {stats["std_test_accuracy"]:.4f})'
                )
        except ImportError:
            print('\nmatplotlib not available, skipping visualization.')

    # Print final summary
    print('\n' + '=' * 60)
    print(f'Results saved to: {args.output}/')
    for algo_name, results in all_results.items():
        r = results[0]
        print(f'  {algo_name}: test_acc={r.test_accuracies[-1]:.4f}, '
              f'time={r.wall_time:.1f}s')

    if dashboard:
        dashboard.stop()


if __name__ == '__main__':
    main()
