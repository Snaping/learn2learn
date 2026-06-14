#!/usr/bin/env python3

r"""
Abstract base class for meta-learning algorithms.

Defines a unified interface with `adapt` (inner loop) and `meta_update` (outer loop),
separating the adaptation process from the meta-optimization process.
"""

from abc import ABC, abstractmethod
from collections import namedtuple

import torch
from torch import nn


TaskBatch = namedtuple('TaskBatch', [
    'support_data',
    'support_labels',
    'query_data',
    'query_labels',
])


class MetaLearningAlgorithm(nn.Module, ABC):
    """

    **Description**

    Abstract base class for all meta-learning algorithms.

    Every meta-learning algorithm consists of two core operations:

    1. **adapt**: Fast adaptation on a support set (inner loop).
    2. **meta_update**: Meta-parameter update based on query set performance (outer loop).

    The inner loop and outer loop strategies are injected as independent components,
    enabling new algorithms to be built by composing different loop strategies.

    **Arguments**

    * **model** (nn.Module) - The base model (meta-parameters).
    * **inner_loop** (InnerLoop) - Strategy for fast adaptation on support sets.
    * **outer_loop** (OuterLoop) - Strategy for meta-parameter updates.
    * **loss_fn** (callable, *optional*, default=None) - Loss function. Defaults to
        ``nn.CrossEntropyLoss()``.

    **Example**

    ~~~python
    model = CNN4(ways=5)
    inner = GradientInnerLoop(lr=0.01, num_steps=5)
    outer = MAMLOuterLoop()
    algo = MAMLv2(model, inner_loop=inner, outer_loop=outer)
    for task in dataloader:
        loss, metrics = algo(task)
        loss.backward()
        meta_optimizer.step()
    ~~~
    """

    def __init__(self, model, inner_loop, outer_loop, loss_fn=None):
        super(MetaLearningAlgorithm, self).__init__()
        self.model = model
        self.inner_loop = inner_loop
        self.outer_loop = outer_loop
        self.loss_fn = loss_fn if loss_fn is not None else nn.CrossEntropyLoss()

    @abstractmethod
    def adapt(self, support_data, support_labels, **kwargs):
        """

        **Description**

        Performs fast adaptation on the support set (inner loop).

        **Arguments**

        * **support_data** (Tensor) - Support set inputs.
        * **support_labels** (Tensor) - Support set labels.

        **Returns**

        * adapted_model - The adapted model (or adapted parameters).
        """
        raise NotImplementedError

    @abstractmethod
    def meta_update(self, query_data, query_labels, adapted_model=None, **kwargs):
        """

        **Description**

        Computes the meta-loss on the query set (outer loop).

        **Arguments**

        * **query_data** (Tensor) - Query set inputs.
        * **query_labels** (Tensor) - Query set labels.
        * **adapted_model** - The adapted model from ``adapt()``.

        **Returns**

        * **meta_loss** (Tensor) - The meta-loss for back-propagation.
        """
        raise NotImplementedError

    def forward(self, task_batch, **kwargs):
        """

        **Description**

        Orchestrates the full meta-learning step: adapt on support, evaluate on query.

        **Arguments**

        * **task_batch** (TaskBatch or tuple) - A ``(support_data, support_labels,
            query_data, query_labels)`` tuple.

        **Returns**

        * **meta_loss** (Tensor) - Meta-loss for back-propagation.
        * **metrics** (dict) - Dictionary with ``'accuracy'`` and ``'loss'`` keys.
        """
        if isinstance(task_batch, (list, tuple)):
            support_data, support_labels, query_data, query_labels = task_batch
        elif isinstance(task_batch, TaskBatch):
            support_data = task_batch.support_data
            support_labels = task_batch.support_labels
            query_data = task_batch.query_data
            query_labels = task_batch.query_labels
        else:
            raise ValueError(
                'task_batch must be a TaskBatch namedtuple or a 4-tuple '
                '(support_data, support_labels, query_data, query_labels).'
            )

        # Inner loop: adapt on support set
        adapted_model = self.adapt(support_data, support_labels, **kwargs)

        # Outer loop: compute meta-loss on query set
        meta_loss = self.meta_update(
            query_data, query_labels, adapted_model=adapted_model, **kwargs
        )

        # Compute metrics
        with torch.no_grad():
            if adapted_model is not None:
                query_preds = adapted_model(query_data)
            else:
                query_preds = self.model(query_data)
            accuracy = (query_preds.argmax(dim=1) == query_labels).float().mean().item()

        metrics = {
            'accuracy': accuracy,
            'loss': meta_loss.item() if isinstance(meta_loss, torch.Tensor) else meta_loss,
        }
        return meta_loss, metrics
