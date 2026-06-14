#!/usr/bin/env python3

r"""
Abstract base class shared by all meta-learning algorithms.

`MetaLearningAlgorithm` formalizes the two-stage structure common to gradient-based
meta-learning: a fast *adaptation* on a task's support set (the inner loop) followed by a
*meta-update* of the shared parameters from the query set (the outer loop).

The contract is intentionally minimal and backward-compatible: it merely names the methods
that `MAML`, `MetaSGD`, and `GBML` already expose. Existing code keeps working unchanged,
while new algorithms (e.g. `ANIL`, `BOIL`, `LEO`) gain a single, consistent interface and
can be composed with the inner/outer-loop strategies in `learn2learn.algorithms.loops`.
"""

import abc

import torch

from learn2learn.algorithms.base_learner import BaseLearner


class MetaLearningAlgorithm(BaseLearner, abc.ABC):

    r"""

    **Description**

    Abstract base class for meta-learning algorithms.

    Subclasses must implement `adapt`, which performs fast-adaptation on a task's support
    set. A default `meta_update` is provided (back-propagate the query loss and, optionally,
    step an optimizer); override it for algorithms with custom outer-loop logic. Most
    gradient-based subclasses also provide a `clone` returning a differentiable copy whose
    inner-loop updates flow back to the shared parameters.

    **Arguments**

    * **module** (Module, *optional*, default=None) - The wrapped model. Subclasses
        typically assign `self.module` in their own `__init__`.

    **Example**

    ~~~python
    class MyAlgorithm(MetaLearningAlgorithm):
        def adapt(self, support_x, support_y, loss):
            ...
    ~~~
    """

    @abc.abstractmethod
    def adapt(self, *args, **kwargs):
        """
        **Description**

        Fast-adapts the algorithm to a task using its support set (the inner loop).

        `MAML`/`MetaSGD` take a pre-computed `loss` tensor; `ANIL`/`BOIL` deliberately reuse
        the same `adapt(loss)` interface so a single training loop works for every
        algorithm. Implementations should update the (cloned) parameters in a way that
        preserves differentiability w.r.t. the shared parameters when second-order updates
        are requested.
        """
        raise NotImplementedError

    def __getattr__(self, attr):
        # Like BaseLearner, delegate unknown attributes to a wrapped ``module`` when one
        # exists (preserving MAML/MetaSGD ergonomics). Unlike BaseLearner, algorithms such
        # as ANIL/BOIL/LEO do not wrap a single ``module``; there we raise a proper
        # AttributeError instead of the confusing KeyError BaseLearner would produce.
        try:
            return torch.nn.Module.__getattr__(self, attr)
        except AttributeError:
            module = self.__dict__.get('_modules', {}).get('module', None)
            if module is not None:
                return getattr(module, attr)
            raise

    def meta_update(self, loss, optimizer=None, retain_graph=False):
        """
        **Description**

        Performs the outer-loop meta-update from a query-set `loss`.

        The default implementation back-propagates `loss`; if an `optimizer` is given it
        also steps and zeroes it. Algorithms that accumulate gradients across a meta-batch
        can call this per task with `optimizer=None` and step the optimizer themselves.

        **Arguments**

        * **loss** (Tensor) - The (query-set) loss to minimize.
        * **optimizer** (Optimizer, *optional*, default=None) - If provided, `step()` and
            `zero_grad()` are called after back-propagation.
        * **retain_graph** (bool, *optional*, default=False) - Passed to `loss.backward()`.

        **Return**

        * (Tensor) - The `loss` that was back-propagated.
        """
        loss.backward(retain_graph=retain_graph)
        if optimizer is not None:
            optimizer.step()
            optimizer.zero_grad()
        return loss

    def clone(self, *args, **kwargs):
        """
        **Description**

        Returns a differentiable copy of the algorithm for task-specific adaptation.

        The base class does not know how to clone an arbitrary subclass, so this raises
        `NotImplementedError`; gradient-based subclasses override it (see `MAML.clone`).
        """
        raise NotImplementedError(
            'clone() is not implemented for ' + type(self).__name__ + '.'
        )
