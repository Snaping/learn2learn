#!/usr/bin/env python3

r"""
ANIL (Almost No Inner Loop) meta-learning algorithm.

Implements the ANIL algorithm (Raghu et al., 2020) which only adapts the
classifier head while keeping the feature extractor frozen during the inner loop.
"""

import torch
from torch import nn

from learn2learn.algorithms.base import MetaLearningAlgorithm
from learn2learn.algorithms.inner_loops import PartialInnerLoop
from learn2learn.algorithms.outer_loops import MAMLOuterLoop


class ANIL(MetaLearningAlgorithm):
    """

    **Description**

    Implementation of the ANIL (Almost No Inner Loop) algorithm.

    ANIL keeps the feature extractor frozen during fast adaptation and
    only updates the classifier head. This reveals that feature reuse
    is the dominant factor in MAML's performance.

    The model is expected to have separate ``features`` and ``classifier``
    submodules (following learn2learn's vision model convention).

    **Arguments**

    * **model** (nn.Module) - Model with ``features`` and ``classifier`` submodules.
    * **lr** (float, *optional*, default=0.01) - Inner loop learning rate.
    * **num_steps** (int, *optional*, default=5) - Number of inner loop steps.
    * **first_order** (bool, *optional*, default=False) - Use first-order approximation.
    * **loss_fn** (callable, *optional*) - Loss function.

    **References**

    1. Raghu et al. 2020. "Rapid Learning or Feature Reuse? Towards Understanding
       the Effectiveness of MAML."

    **Example**

    ~~~python
    model = l2l.vision.models.CNN4(ways=5)
    anil = ANIL(model, lr=0.01, num_steps=5)
    meta_optimizer = torch.optim.Adam(anil.parameters(), lr=1e-3)

    for task in dataloader:
        loss, metrics = anil(task)
        loss.backward()
        meta_optimizer.step()
    ~~~
    """

    def __init__(self, model, lr=0.01, num_steps=5, first_order=False, loss_fn=None):
        inner_loop = PartialInnerLoop(
            lr=lr,
            num_steps=num_steps,
            first_order=first_order,
            freeze_modules=['features'],
        )
        outer_loop = MAMLOuterLoop()
        super().__init__(model, inner_loop, outer_loop, loss_fn=loss_fn)
        self.lr = lr
        self.num_steps = num_steps
        self.first_order = first_order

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
