#!/usr/bin/env python3

r"""
Inner loop components for meta-learning.

Each inner loop strategy defines how a model adapts to a support set.
These components are composable with outer loop strategies to build
new meta-learning algorithms.
"""

import copy
from abc import ABC, abstractmethod

import torch
from torch import nn
from torch.autograd import grad

from learn2learn.utils import clone_module, update_module


class InnerLoop(ABC):
    """

    **Description**

    Abstract base class for inner loop (adaptation) strategies.

    An inner loop takes a model and a support set, and returns an adapted model.
    """

    @abstractmethod
    def adapt(self, model, support_data, support_labels, loss_fn, num_steps=None, **kwargs):
        """

        **Arguments**

        * **model** (nn.Module) - The model to adapt.
        * **support_data** (Tensor) - Support set inputs.
        * **support_labels** (Tensor) - Support set labels.
        * **loss_fn** (callable) - Loss function for adaptation.
        * **num_steps** (int, *optional*) - Number of adaptation steps.

        **Returns**

        * **adapted_model** (nn.Module) - The adapted model.
        """
        raise NotImplementedError


def _maml_step(model, loss, lr, first_order=False, allow_unused=True, allow_nograd=False):
    """Single differentiable SGD step (MAML-style) applied in-place to a cloned model."""
    second_order = not first_order
    if allow_nograd:
        diff_params = [p for p in model.parameters() if p.requires_grad]
        grad_params = grad(
            loss, diff_params,
            retain_graph=second_order,
            create_graph=second_order,
            allow_unused=allow_unused,
        )
        gradients = []
        grad_counter = 0
        for param in model.parameters():
            if param.requires_grad:
                gradients.append(grad_params[grad_counter])
                grad_counter += 1
            else:
                gradients.append(None)
    else:
        gradients = grad(
            loss, model.parameters(),
            retain_graph=second_order,
            create_graph=second_order,
            allow_unused=allow_unused,
        )

    params = list(model.parameters())
    for p, g in zip(params, gradients):
        if g is not None:
            p.update = -lr * g
        else:
            p.update = None
    return update_module(model)


class GradientInnerLoop(InnerLoop):
    """

    **Description**

    MAML-style inner loop: differentiable gradient descent on the support set.

    Supports both first-order (FOMAML) and second-order MAML.

    **Arguments**

    * **lr** (float, *optional*, default=0.01) - Adaptation learning rate.
    * **num_steps** (int, *optional*, default=1) - Number of gradient steps.
    * **first_order** (bool, *optional*, default=False) - Use first-order approximation.
    * **allow_unused** (bool, *optional*, default=True) - Allow unused parameters.
    * **allow_nograd** (bool, *optional*, default=False) - Allow frozen parameters.

    **Example**

    ~~~python
    inner = GradientInnerLoop(lr=0.01, num_steps=5, first_order=False)
    adapted = inner.adapt(model, support_x, support_y, loss_fn=cross_entropy)
    ~~~
    """

    def __init__(self, lr=0.01, num_steps=1, first_order=False,
                 allow_unused=True, allow_nograd=False):
        self.lr = lr
        self.num_steps = num_steps
        self.first_order = first_order
        self.allow_unused = allow_unused
        self.allow_nograd = allow_nograd

    def adapt(self, model, support_data, support_labels, loss_fn, num_steps=None, **kwargs):
        if num_steps is None:
            num_steps = self.num_steps
        # Clone model to preserve computation graph
        learner = clone_module(model)
        for _ in range(num_steps):
            preds = learner(support_data)
            loss = loss_fn(preds, support_labels)
            learner = _maml_step(
                learner, loss, self.lr,
                first_order=kwargs.get('first_order', self.first_order),
                allow_unused=kwargs.get('allow_unused', self.allow_unused),
                allow_nograd=kwargs.get('allow_nograd', self.allow_nograd),
            )
        return learner


class SGDInnerLoop(InnerLoop):
    """

    **Description**

    Reptile-style inner loop: standard SGD optimizer (non-differentiable).

    Uses ``copy.deepcopy`` for model cloning and ``torch.optim`` for updates.
    Gradients do not flow back to the original model through the inner loop.

    **Arguments**

    * **lr** (float, *optional*, default=0.01) - Adaptation learning rate.
    * **num_steps** (int, *optional*, default=5) - Number of SGD steps.
    * **optimizer_class** (type, *optional*, default=torch.optim.SGD) - Optimizer class.
    * **optimizer_kwargs** (dict, *optional*) - Additional optimizer arguments.

    **Example**

    ~~~python
    inner = SGDInnerLoop(lr=0.05, num_steps=10)
    adapted = inner.adapt(model, support_x, support_y, loss_fn=cross_entropy)
    ~~~
    """

    def __init__(self, lr=0.01, num_steps=5, optimizer_class=None, optimizer_kwargs=None):
        self.lr = lr
        self.num_steps = num_steps
        self.optimizer_class = optimizer_class or torch.optim.SGD
        self.optimizer_kwargs = optimizer_kwargs or {}

    def adapt(self, model, support_data, support_labels, loss_fn, num_steps=None, **kwargs):
        if num_steps is None:
            num_steps = self.num_steps
        learner = copy.deepcopy(model)
        optimizer = self.optimizer_class(
            learner.parameters(), lr=self.lr, **self.optimizer_kwargs
        )
        for _ in range(num_steps):
            optimizer.zero_grad()
            preds = learner(support_data)
            loss = loss_fn(preds, support_labels)
            loss.backward()
            optimizer.step()
        return learner


class NoInnerLoop(InnerLoop):
    """

    **Description**

    No adaptation inner loop: returns the model unchanged.

    Useful for non-parametric methods like Prototypical Networks, or when
    only the outer loop performs updates.

    **Example**

    ~~~python
    inner = NoInnerLoop()
    adapted = inner.adapt(model, support_x, support_y, loss_fn=cross_entropy)
    # adapted is model itself
    ~~~
    """

    def adapt(self, model, support_data, support_labels, loss_fn, num_steps=None, **kwargs):
        return model


class PartialInnerLoop(InnerLoop):
    """

    **Description**

    Partial inner loop: only adapts a subset of model parameters.

    This enables algorithms like ANIL (freeze backbone) and BOIL (freeze head or body).

    **Arguments**

    * **lr** (float, *optional*, default=0.01) - Adaptation learning rate.
    * **num_steps** (int, *optional*, default=1) - Number of gradient steps.
    * **first_order** (bool, *optional*, default=False) - Use first-order approximation.
    * **freeze_modules** (list of str, *optional*) - Names of submodules to freeze during
        adaptation. Their parameters will not receive gradient updates.
    * **update_modules** (list of str, *optional*) - Names of submodules to update.
        If specified, only these modules' parameters are adapted. Mutually exclusive
        with ``freeze_modules``.
    * **allow_nograd** (bool, *optional*, default=False) - Allow frozen parameters.

    **Example**

    ~~~python
    # ANIL: freeze features, only adapt classifier
    inner = PartialInnerLoop(lr=0.01, num_steps=5, freeze_modules=['features'])
    adapted = inner.adapt(model, support_x, support_y, loss_fn=cross_entropy)
    ~~~
    """

    def __init__(self, lr=0.01, num_steps=1, first_order=False,
                 freeze_modules=None, update_modules=None, allow_nograd=False):
        if freeze_modules is not None and update_modules is not None:
            raise ValueError(
                'freeze_modules and update_modules are mutually exclusive. '
                'Specify only one.'
            )
        self.lr = lr
        self.num_steps = num_steps
        self.first_order = first_order
        self.freeze_modules = set(freeze_modules or [])
        self.update_modules = set(update_modules or [])
        self.allow_nograd = allow_nograd

    def _should_update_param(self, param, model, name_map):
        """Check if a parameter belongs to a module that should be updated."""
        param_name = name_map.get(id(param), '')
        if self.update_modules:
            return any(param_name.startswith(m) for m in self.update_modules)
        if self.freeze_modules:
            return not any(param_name.startswith(m) for m in self.freeze_modules)
        return True

    def adapt(self, model, support_data, support_labels, loss_fn, num_steps=None, **kwargs):
        if num_steps is None:
            num_steps = self.num_steps
        learner = clone_module(model)

        # Build param id -> name map
        name_map = {}
        for name, param in learner.named_parameters():
            name_map[id(param)] = name

        for _ in range(num_steps):
            preds = learner(support_data)
            loss = loss_fn(preds, support_labels)
            second_order = not self.first_order

            # Compute gradients
            gradients = grad(
                loss, learner.parameters(),
                retain_graph=second_order,
                create_graph=second_order,
                allow_unused=True,
            )

            params = list(learner.parameters())
            for p, g in zip(params, gradients):
                if g is not None and self._should_update_param(p, learner, name_map):
                    p.update = -self.lr * g
                else:
                    p.update = None
            learner = update_module(learner)

        return learner
