#!/usr/bin/env python3

r"""
Composable inner-loop (adaptation) and outer-loop (meta-optimization) strategies.

Gradient-based meta-learning repeats the same skeleton: clone the shared model, take a few
adaptation steps on a task's support set, evaluate on its query set, and meta-optimize the
shared parameters from the query losses. This module factors that skeleton into reusable
pieces so new algorithms can be assembled by combining strategies rather than re-deriving
the loop:

* `InnerLoop` / `GradientInnerLoop` - how a (cloned) learner adapts to a task.
* `OuterLoop` / `GradientOuterLoop` - how the shared parameters are meta-updated over a
  meta-batch of tasks.
* `fast_adapt` - the support/query split + inner loop + query evaluation, generalized from
  `examples/vision/maml_omniglot.py` and `lightning_anil.py`.

All of these rely only on the common algorithm interface (`clone`, `adapt(loss)`,
`forward`), so they work uniformly with `MAML`, `MetaSGD`, `GBML`, `ANIL`, `BOIL`, and
`LEO`.
"""

import abc

import numpy as np
import torch

from learn2learn.utils import accuracy


def _support_query_split(num_samples, ways, shots, queries):
    r"""Boolean support/query masks for contiguous per-class blocks.

    Assumes the batch is laid out as `ways` consecutive blocks of `shots + queries`
    samples each (the layout produced by `ConsecutiveLabels`). The first `shots` samples of
    every block form the support set, the remaining `queries` the query set.
    """
    if queries is None:
        per_class = num_samples // ways
        queries = per_class - shots
    support_indices = np.zeros(num_samples, dtype=bool)
    block_starts = np.arange(ways) * (shots + queries)
    for offset in range(shots):
        support_indices[block_starts + offset] = True
    query_indices = torch.from_numpy(~support_indices)
    support_indices = torch.from_numpy(support_indices)
    return support_indices, query_indices


class InnerLoop(abc.ABC):

    r"""

    **Description**

    Abstract inner-loop (fast-adaptation) strategy.

    An inner loop adapts a (typically cloned) learner to a single task given its support
    set, and returns the adapted learner.
    """

    @abc.abstractmethod
    def __call__(self, learner, support_x, support_y, loss):
        """Adapts `learner` to (`support_x`, `support_y`) and returns it."""
        raise NotImplementedError


class GradientInnerLoop(InnerLoop):

    r"""

    **Description**

    Standard gradient-based inner loop: take `adaptation_steps` adaptation steps, recomputing
    the support loss before each step (as required for multi-step second-order MAML).

    Because adaptation is delegated to `learner.adapt(loss)`, the *same* inner loop drives
    full-model adaptation (MAML/MetaSGD) and partial adaptation (ANIL adapts only the head,
    BOIL only the body) without any special-casing here.

    **Arguments**

    * **adaptation_steps** (int, *optional*, default=1) - Number of adaptation steps.
    * **clone** (bool, *optional*, default=False) - If True, adapt a clone of `learner`
        (leaving the input untouched). Off by default to match the canonical pattern where
        the caller clones once via `algorithm.clone()`.
    """

    def __init__(self, adaptation_steps=1, clone=False):
        self.adaptation_steps = adaptation_steps
        self.clone = clone

    def __call__(self, learner, support_x, support_y, loss):
        if self.clone:
            learner = learner.clone()
        for _ in range(self.adaptation_steps):
            support_error = loss(learner(support_x), support_y)
            learner.adapt(support_error)
        return learner


def fast_adapt(
        batch,
        learner,
        loss,
        adaptation_steps,
        shots,
        ways,
        device=None,
        queries=None,
        inner_loop=None,
):
    r"""

    **Description**

    Splits a task into support/query sets, adapts `learner` on the support set, and returns
    the query-set error and accuracy.

    This generalizes `examples/vision/maml_omniglot.py:fast_adapt`. As there, `learner` is
    expected to be an *already-cloned* algorithm (e.g. `maml.clone()`); the adaptation
    happens in place on that clone, so query gradients flow back to the shared parameters.

    **Arguments**

    * **batch** (tuple) - A `(data, labels)` task batch, laid out as contiguous per-class
        blocks of `shots + queries` samples.
    * **learner** (MetaLearningAlgorithm) - A cloned algorithm exposing `adapt`/`forward`.
    * **loss** (callable) - Loss function `loss(predictions, targets)`.
    * **adaptation_steps** (int) - Number of inner-loop steps.
    * **shots** (int) - Support samples per class.
    * **ways** (int) - Number of classes per task.
    * **device** (torch.device, *optional*, default=None) - If given, data is moved to it.
    * **queries** (int, *optional*, default=None) - Query samples per class; inferred from
        the batch size when None.
    * **inner_loop** (InnerLoop, *optional*, default=None) - Adaptation strategy; defaults
        to `GradientInnerLoop(adaptation_steps)`.

    **Return**

    * (tuple) - `(query_error, query_accuracy)`.
    """
    data, labels = batch
    if device is not None:
        data, labels = data.to(device), labels.to(device)

    support_indices, query_indices = _support_query_split(
        data.size(0), ways, shots, queries,
    )
    support_x, support_y = data[support_indices], labels[support_indices]
    query_x, query_y = data[query_indices], labels[query_indices]

    if inner_loop is None:
        inner_loop = GradientInnerLoop(adaptation_steps=adaptation_steps)
    learner = inner_loop(learner, support_x, support_y, loss)

    predictions = learner(query_x)
    query_error = loss(predictions, query_y)
    query_accuracy = accuracy(predictions, query_y)
    return query_error, query_accuracy


class OuterLoop(abc.ABC):

    r"""

    **Description**

    Abstract outer-loop (meta-optimization) strategy.

    An outer loop consumes a meta-batch of tasks and updates the shared parameters of an
    algorithm, returning aggregate metrics for logging.
    """

    @abc.abstractmethod
    def __call__(self, algorithm, optimizer, tasks, loss):
        """Meta-updates `algorithm` over `tasks` and returns `(error, accuracy)`."""
        raise NotImplementedError


class GradientOuterLoop(OuterLoop):

    r"""

    **Description**

    Standard gradient-based outer loop, generalizing the meta-batch loop of
    `examples/vision/maml_omniglot.py`: for each task, clone the algorithm, adapt on the
    support set, back-propagate the query loss; then average the accumulated gradients over
    the meta-batch and step the optimizer.

    **Arguments**

    * **shots** (int, *optional*, default=1) - Support samples per class.
    * **ways** (int, *optional*, default=5) - Classes per task.
    * **adaptation_steps** (int, *optional*, default=1) - Inner-loop steps.
    * **queries** (int, *optional*, default=None) - Query samples per class (inferred when
        None).
    * **device** (torch.device, *optional*, default=None) - Compute device.
    * **inner_loop** (InnerLoop, *optional*, default=None) - Adaptation strategy.

    **Example**
    ~~~python
    outer = GradientOuterLoop(ways=5, shots=1, adaptation_steps=1)
    for iteration in range(num_iterations):
        tasks = [taskset.sample() for _ in range(meta_batch_size)]
        error, acc = outer(maml, optimizer, tasks, loss)
    ~~~
    """

    def __init__(
            self,
            shots=1,
            ways=5,
            adaptation_steps=1,
            queries=None,
            device=None,
            inner_loop=None,
    ):
        self.shots = shots
        self.ways = ways
        self.adaptation_steps = adaptation_steps
        self.queries = queries
        self.device = device
        self.inner_loop = inner_loop

    def __call__(self, algorithm, optimizer, tasks, loss):
        optimizer.zero_grad()
        meta_error = 0.0
        meta_accuracy = 0.0
        num_tasks = 0
        for batch in tasks:
            learner = algorithm.clone()
            query_error, query_accuracy = fast_adapt(
                batch,
                learner,
                loss,
                self.adaptation_steps,
                self.shots,
                self.ways,
                device=self.device,
                queries=self.queries,
                inner_loop=self.inner_loop,
            )
            query_error.backward()
            meta_error += query_error.item()
            meta_accuracy += query_accuracy.item()
            num_tasks += 1

        # Average the accumulated gradients over the meta-batch before stepping.
        for p in algorithm.parameters():
            if p.grad is not None:
                p.grad.data.mul_(1.0 / num_tasks)
        optimizer.step()
        return meta_error / num_tasks, meta_accuracy / num_tasks
