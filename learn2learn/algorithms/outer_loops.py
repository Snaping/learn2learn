#!/usr/bin/env python3

r"""
Outer loop components for meta-learning.

Each outer loop strategy defines how meta-parameters are updated based on
the performance of adapted models on query sets.
"""

from abc import ABC, abstractmethod

import torch
from torch import nn


class OuterLoop(ABC):
    """

    **Description**

    Abstract base class for outer loop (meta-update) strategies.

    An outer loop takes the original model, adapted models, and query set results,
    and computes a meta-loss or applies meta-parameter updates.
    """

    @abstractmethod
    def meta_update(self, original_model, adapted_model, query_data, query_labels,
                    loss_fn, **kwargs):
        """

        **Arguments**

        * **original_model** (nn.Module) - The original (meta) model.
        * **adapted_model** (nn.Module) - The adapted model from the inner loop.
        * **query_data** (Tensor) - Query set inputs.
        * **query_labels** (Tensor) - Query set labels.
        * **loss_fn** (callable) - Loss function.

        **Returns**

        * **meta_loss** (Tensor) - The meta-loss for back-propagation.
        """
        raise NotImplementedError


class MAMLOuterLoop(OuterLoop):
    """

    **Description**

    Standard MAML outer loop: computes meta-loss on query set using the adapted model.

    Gradients flow through the adapted model's computation graph back to the
    original meta-parameters (second-order MAML) or use the first-order approximation.

    **Example**

    ~~~python
    outer = MAMLOuterLoop()
    meta_loss = outer.meta_update(model, adapted, query_x, query_y, loss_fn=cross_entropy)
    meta_loss.backward()
    meta_optimizer.step()
    ~~~
    """

    def meta_update(self, original_model, adapted_model, query_data, query_labels,
                    loss_fn, **kwargs):
        query_preds = adapted_model(query_data)
        meta_loss = loss_fn(query_preds, query_labels)
        return meta_loss


class ReptileOuterLoop(OuterLoop):
    """

    **Description**

    Reptile outer loop: parameter interpolation.

    Computes the meta-update as:
        theta <- theta + alpha * (theta' - theta)

    where theta' are the adapted parameters. Since the inner loop is non-differentiable
    (SGD + deepcopy), this outer loop manually computes parameter differences and
    applies them as gradients.

    **Arguments**

    * **alpha** (float, *optional*, default=1.0) - Meta learning rate (interpolation weight).

    **Example**

    ~~~python
    outer = ReptileOuterLoop(alpha=1.0)
    meta_loss = outer.meta_update(model, adapted, query_x, query_y, loss_fn=cross_entropy)
    ~~~
    """

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def meta_update(self, original_model, adapted_model, query_data, query_labels,
                    loss_fn, **kwargs):
        # Reptile uses parameter interpolation, not gradient-based meta-loss.
        # We compute the difference and set it as .grad on original parameters
        # so that an optimizer can apply the update.
        original_params = list(original_model.parameters())
        adapted_params = list(adapted_model.parameters())

        meta_loss = torch.tensor(0.0, device=query_data.device)
        for orig_p, adapted_p in zip(original_params, adapted_params):
            diff = self.alpha * (adapted_p.data - orig_p.data)
            # Set as negative gradient (optimizer will subtract)
            if orig_p.grad is None:
                orig_p.grad = torch.zeros_like(orig_p)
            orig_p.grad.data.add_(-diff)

        # Optionally compute query loss for logging
        with torch.no_grad():
            query_preds = adapted_model(query_data)
            query_loss = loss_fn(query_preds, query_labels)
            meta_loss = query_loss

        return meta_loss


class PrototypeOuterLoop(OuterLoop):
    """

    **Description**

    Prototypical Networks outer loop: no meta-parameter update.

    Computes prototypes from the support set and classifies query points
    by distance to prototypes. The loss is computed on the query set
    using prototype-based classification.

    **Arguments**

    * **distance** (str, *optional*, default='euclidean') - Distance metric.
    * **normalize** (bool, *optional*, default=False) - Whether to normalize embeddings.

    **Example**

    ~~~python
    outer = PrototypeOuterLoop(distance='euclidean')
    meta_loss = outer.meta_update(features, adapted, query_x, query_y, loss_fn=cross_entropy)
    ~~~
    """

    def __init__(self, distance='euclidean', normalize=False):
        self.distance = distance
        self.normalize = normalize

    def _compute_prototypes(self, embeddings, labels):
        unique_labels = labels.unique()
        prototypes = []
        for label in unique_labels:
            mask = labels == label
            prototype = embeddings[mask].mean(dim=0)
            prototypes.append(prototype)
        return torch.stack(prototypes)

    def _compute_distances(self, embeddings, prototypes):
        if self.normalize:
            embeddings = nn.functional.normalize(embeddings, dim=-1)
            prototypes = nn.functional.normalize(prototypes, dim=-1)
        if self.distance == 'euclidean':
            # (n, 1, d) - (1, k, d) -> (n, k)
            dists = torch.cdist(embeddings.unsqueeze(0), prototypes.unsqueeze(0)).squeeze(0)
            return dists
        elif self.distance == 'cosine':
            sims = torch.mm(embeddings, prototypes.t())
            return 1.0 - sims
        else:
            raise ValueError(f'Unknown distance metric: {self.distance}')

    def meta_update(self, original_model, adapted_model, query_data, query_labels,
                    loss_fn, support_data=None, support_labels=None, **kwargs):
        if support_data is None or support_labels is None:
            raise ValueError(
                'PrototypeOuterLoop requires support_data and support_labels.'
            )
        # Compute embeddings
        support_embeddings = original_model(support_data)
        query_embeddings = original_model(query_data)

        # Compute prototypes from support set
        prototypes = self._compute_prototypes(support_embeddings, support_labels)

        # Classify query points
        distances = self._compute_distances(query_embeddings, prototypes)
        # Convert distances to logits (negate for cross-entropy)
        logits = -distances

        meta_loss = loss_fn(logits, query_labels)
        return meta_loss


class LearnedOuterLoop(OuterLoop):
    """

    **Description**

    Learned outer loop: wraps a learnable transform for meta-updates.

    Suitable for MetaSGD, GBML-style algorithms where the update rule
    itself is parameterized and learned during meta-training.

    **Arguments**

    * **transform** (nn.Module, *optional*) - A learnable transform applied to gradients
        or parameter updates.

    **Example**

    ~~~python
    outer = LearnedOuterLoop(transform=my_transform_module)
    meta_loss = outer.meta_update(model, adapted, query_x, query_y, loss_fn)
    ~~~
    """

    def __init__(self, transform=None):
        self.transform = transform

    def meta_update(self, original_model, adapted_model, query_data, query_labels,
                    loss_fn, **kwargs):
        query_preds = adapted_model(query_data)
        meta_loss = loss_fn(query_preds, query_labels)

        if self.transform is not None:
            # Apply transform to gradients
            grads = torch.autograd.grad(
                meta_loss, original_model.parameters(),
                create_graph=True, retain_graph=True,
            )
            transformed = self.transform(grads)
            # Re-wrap as a differentiable loss
            dummy = sum((g * t).sum() for g, t in zip(grads, transformed))
            return dummy

        return meta_loss
