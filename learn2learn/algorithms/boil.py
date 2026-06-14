#!/usr/bin/env python3

r"""
BOIL (Body Only Inner Loop) meta-learning algorithm.

Implements the BOIL algorithm (Oh et al., 2021) which selectively updates
either the backbone (body) or the classifier head during the inner loop.
"""

import torch
from torch import nn

from learn2learn.algorithms.base import MetaLearningAlgorithm
from learn2learn.algorithms.inner_loops import PartialInnerLoop
from learn2learn.algorithms.outer_loops import MAMLOuterLoop


class BOIL(MetaLearningAlgorithm):
    """

    **Description**

    Implementation of the BOIL algorithm with two variants:

    - **BOIL-Body**: Only updates the backbone (features) during inner loop.
    - **BOIL-Head**: Only updates the classifier head during inner loop (similar to ANIL).

    The key insight of BOIL is that updating different parts of the network
    at different stages can improve meta-learning performance.

    **Arguments**

    * **model** (nn.Module) - Model with ``features`` and ``classifier`` submodules.
    * **lr** (float, *optional*, default=0.01) - Inner loop learning rate.
    * **num_steps** (int, *optional*, default=5) - Number of inner loop steps.
    * **variant** (str, *optional*, default='body') - ``'body'`` or ``'head'``.
    * **first_order** (bool, *optional*, default=False) - Use first-order approximation.
    * **loss_fn** (callable, *optional*) - Loss function.

    **References**

    1. Oh et al. 2021. "Boil: Towards Representation Change for Few-shot Learning."

    **Example**

    ~~~python
    model = l2l.vision.models.CNN4(ways=5)

    # BOIL-Body: only update backbone
    boil_body = BOIL(model, variant='body', lr=0.01, num_steps=5)

    # BOIL-Head: only update classifier head
    boil_head = BOIL(model, variant='head', lr=0.01, num_steps=5)
    ~~~
    """

    def __init__(self, model, lr=0.01, num_steps=5, variant='body',
                 first_order=False, loss_fn=None):
        if variant not in ('body', 'head'):
            raise ValueError(f"variant must be 'body' or 'head', got '{variant}'.")

        if variant == 'body':
            # Freeze classifier, update features (body)
            inner_loop = PartialInnerLoop(
                lr=lr,
                num_steps=num_steps,
                first_order=first_order,
                freeze_modules=['classifier'],
            )
        else:
            # Freeze features, update classifier (head)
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
        self.variant = variant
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
