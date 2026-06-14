#!/usr/bin/env python3

r"""
Reptile meta-learning algorithm.

Implements the Reptile algorithm (Nichol et al., 2018) using the unified
MetaLearningAlgorithm interface with SGD inner loop and Reptile outer loop.
"""

import torch
from torch import nn

from learn2learn.algorithms.base import MetaLearningAlgorithm
from learn2learn.algorithms.inner_loops import SGDInnerLoop
from learn2learn.algorithms.outer_loops import ReptileOuterLoop


class Reptile(MetaLearningAlgorithm):
    """

    **Description**

    Implementation of the Reptile meta-learning algorithm.

    Reptile uses a simple SGD-based inner loop (non-differentiable) and
    a parameter interpolation outer loop. It is simpler and more scalable
    than MAML while achieving competitive performance.

    **Arguments**

    * **model** (nn.Module) - The base model.
    * **lr** (float, *optional*, default=0.01) - Inner loop learning rate.
    * **meta_lr** (float, *optional*, default=1.0) - Outer loop interpolation weight (alpha).
    * **num_steps** (int, *optional*, default=5) - Number of inner loop SGD steps.
    * **loss_fn** (callable, *optional*) - Loss function.
    * **optimizer_class** (type, *optional*) - Optimizer class for inner loop.
    * **optimizer_kwargs** (dict, *optional*) - Additional optimizer arguments.

    **References**

    1. Nichol et al. 2018. "On First-Order Meta-Learning Algorithms."

    **Example**

    ~~~python
    model = CNN4(ways=5)
    reptile = Reptile(model, lr=0.05, meta_lr=1.0, num_steps=10)
    optimizer = torch.optim.Adam(reptile.parameters(), lr=1e-3)

    for task in dataloader:
        loss, metrics = reptile(task)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    ~~~
    """

    def __init__(self, model, lr=0.01, meta_lr=1.0, num_steps=5,
                 loss_fn=None, optimizer_class=None, optimizer_kwargs=None):
        inner_loop = SGDInnerLoop(
            lr=lr,
            num_steps=num_steps,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
        )
        outer_loop = ReptileOuterLoop(alpha=meta_lr)
        super().__init__(model, inner_loop, outer_loop, loss_fn=loss_fn)
        self.lr = lr
        self.meta_lr = meta_lr
        self.num_steps = num_steps

    def adapt(self, support_data, support_labels, **kwargs):
        adapted = self.inner_loop.adapt(
            self.model, support_data, support_labels, self.loss_fn,
            num_steps=kwargs.get('num_steps', self.num_steps),
        )
        return adapted

    def meta_update(self, query_data, query_labels, adapted_model=None, **kwargs):
        meta_loss = self.outer_loop.meta_update(
            self.model, adapted_model, query_data, query_labels, self.loss_fn,
        )
        return meta_loss
