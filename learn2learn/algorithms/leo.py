#!/usr/bin/env python3

r"""
LEO: Latent Embedding Optimization.

Rusu et al. (2019) perform the inner-loop adaptation in a low-dimensional *latent* space
rather than directly in weight space. A support set is encoded into a per-class latent
Gaussian; a sample from it is decoded into the weights of a linear classifier; the inner
loop then takes gradient steps **on the latent codes** (re-decoding weights each step); and
the encoder/relation/decoder are meta-trained in the outer loop with a query-set loss plus
KL and orthogonality regularizers.

Faithful-reference scope (documented simplifications for a small, CPU-runnable
implementation):
- The decoder is deterministic (`z -> w`); the variational/KL term is on the latent `z`.
- LEO's optional second weight-space fine-tuning phase is exposed via `finetuning_steps`
  but defaults to 0.
- LEO operates on feature vectors: pass pre-extracted features, or supply a `features`
  module that maps inputs to feature vectors.

Because LEO's inner loop optimizes latent codes (not weights), it does not share MAML's
`adapt(loss)` signature; use `adapt(support_x, support_y)` and the provided `leo_fast_adapt`
helper, which returns `(error, accuracy)` like `learn2learn.algorithms.fast_adapt`.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learn2learn.algorithms.meta_algorithm import MetaLearningAlgorithm
from learn2learn.utils import clone_module, accuracy


def _kl_divergence_to_standard_normal(mean, log_var):
    r"""KL( N(mean, exp(log_var)) || N(0, I) ), summed over latent dims and averaged over
    the leading (class) dimension."""
    kl = -0.5 * torch.sum(1.0 + log_var - mean.pow(2) - log_var.exp(), dim=-1)
    return kl.mean()


def _orthogonality_penalty(weight):
    r"""Encourages the columns of `weight` (the latent->weight mapping) to be decorrelated.

    Computes the correlation matrix over the latent dimension and penalizes its deviation
    from the identity. `weight` has shape (out_features, latent_size); the penalty operates
    on the small (latent_size x latent_size) Gram matrix.
    """
    w = weight - weight.mean(dim=0, keepdim=True)
    norm = w.norm(dim=0, keepdim=True).clamp_min(1e-12)
    w = w / norm
    corr = w.t().mm(w)
    identity = torch.eye(corr.size(0), device=corr.device, dtype=corr.dtype)
    return (corr - identity).pow(2).mean()


class LEO(MetaLearningAlgorithm):

    r"""
    [[Source]](https://github.com/learnables/learn2learn/blob/master/learn2learn/algorithms/leo.py)

    **Description**

    High-level implementation of *Latent Embedding Optimization*.

    The inner loop adapts per-class latent codes; a deterministic decoder maps the adapted
    codes to linear-classifier weights. Use `adapt(support_x, support_y)` to fast-adapt to a
    task and `forward(x)` to classify; meta-optimize the returned `meta_loss`.

    **Arguments**

    * **input_size** (int) - Dimensionality of the (feature) inputs.
    * **ways** (int) - Number of classes per task.
    * **hidden_size** (int, *optional*, default=64) - Encoder embedding size.
    * **latent_size** (int, *optional*, default=64) - Latent code size.
    * **inner_lr** (float, *optional*, default=0.1) - Latent-space inner-loop step size.
    * **finetuning_lr** (float, *optional*, default=0.001) - Weight-space fine-tuning step
        size (used only if `finetuning_steps > 0`).
    * **adaptation_steps** (int, *optional*, default=5) - Latent-space inner-loop steps.
    * **finetuning_steps** (int, *optional*, default=0) - Optional weight-space steps.
    * **kl_weight** (float, *optional*, default=1e-3) - KL regularizer weight.
    * **encoder_penalty_weight** (float, *optional*, default=1e-9) - Weight of the
        latent-deviation penalty ||z_adapted - stopgrad(z_init)||^2.
    * **orthogonality_weight** (float, *optional*, default=1e-3) - Decoder orthogonality
        regularizer weight.
    * **first_order** (bool, *optional*, default=False) - First-order approximation of the
        latent inner loop.
    * **features** (Module, *optional*, default=None) - Optional feature extractor applied
        to inputs before LEO. If None, inputs are assumed to already be feature vectors.

    **References**

    1. Rusu et al. 2019. "Meta-Learning with Latent Embedding Optimization." ICLR.

    **Example**

    ~~~python
    leo = l2l.algorithms.LEO(input_size=640, ways=5, adaptation_steps=5)
    opt = torch.optim.Adam(leo.parameters(), lr=1e-4)

    learner = leo.clone()
    learner.adapt(support_x, support_y)         # latent-space inner loop
    error, acc = learner.meta_loss(query_x, query_y, F.cross_entropy)
    error.backward()
    opt.step()
    ~~~
    """

    def __init__(
            self,
            input_size,
            ways,
            hidden_size=64,
            latent_size=64,
            inner_lr=0.1,
            finetuning_lr=0.001,
            adaptation_steps=5,
            finetuning_steps=0,
            kl_weight=1e-3,
            encoder_penalty_weight=1e-9,
            orthogonality_weight=1e-3,
            first_order=False,
            features=None,
    ):
        super(LEO, self).__init__()
        self.input_size = input_size
        self.ways = ways
        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.inner_lr = inner_lr
        self.finetuning_lr = finetuning_lr
        self.adaptation_steps = adaptation_steps
        self.finetuning_steps = finetuning_steps
        self.kl_weight = kl_weight
        self.encoder_penalty_weight = encoder_penalty_weight
        self.orthogonality_weight = orthogonality_weight
        self.first_order = first_order
        self.features = features

        self.encoder = nn.Linear(input_size, hidden_size)
        self.relation_net = nn.Sequential(
            nn.Linear(2 * hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 2 * latent_size),
        )
        self.decoder = nn.Linear(latent_size, input_size)

        # Task-specific state, populated by `adapt`.
        self._classifier_weights = None
        self._kl = None
        self._encoder_penalty = None

    # -- helpers ---------------------------------------------------------------

    def _extract(self, x):
        return x if self.features is None else self.features(x)

    def encode(self, support_features):
        r"""Encode the support set into a per-class latent Gaussian `(mean, log_var)`.

        `support_features` has shape `(ways * shots, input_size)` with classes in
        contiguous blocks of `shots`.
        """
        shots = support_features.size(0) // self.ways
        embeddings = self.encoder(support_features)              # (W*K, H)
        embeddings = embeddings.view(self.ways, shots, self.hidden_size)

        # Permutation-invariant relation over all within-class pairs.
        left = embeddings.unsqueeze(2).expand(self.ways, shots, shots, self.hidden_size)
        right = embeddings.unsqueeze(1).expand(self.ways, shots, shots, self.hidden_size)
        pairs = torch.cat([left, right], dim=-1)                 # (W, K, K, 2H)
        relations = self.relation_net(pairs)                    # (W, K, K, 2L)
        pooled = relations.mean(dim=(1, 2))                     # (W, 2L)
        mean, log_var = pooled.chunk(2, dim=-1)                 # (W, L), (W, L)
        return mean, log_var

    @staticmethod
    def _sample(mean, log_var):
        std = torch.exp(0.5 * log_var)
        return mean + std * torch.randn_like(std)

    def decode(self, latent):
        r"""Decode latent codes `(ways, latent_size)` into classifier weights
        `(ways, input_size)`."""
        return self.decoder(latent)

    def _classify(self, features, weights):
        return features.matmul(weights.t())

    # -- inner loop ------------------------------------------------------------

    def adapt(self, support_x, support_y, first_order=None):
        r"""Latent-space fast-adaptation on a task's support set.

        Encodes the support set, samples latent codes, then takes `adaptation_steps`
        gradient steps on the latent codes (re-decoding the classifier weights each step).
        Stores the adapted weights and the KL / latent-deviation penalties for `meta_loss`.
        """
        if first_order is None:
            first_order = self.first_order
        create_graph = not first_order

        support_features = self._extract(support_x)
        mean, log_var = self.encode(support_features)
        self._kl = _kl_divergence_to_standard_normal(mean, log_var)

        latent_init = self._sample(mean, log_var)
        latent = latent_init
        for _ in range(self.adaptation_steps):
            weights = self.decode(latent)
            logits = self._classify(support_features, weights)
            inner_loss = F.cross_entropy(logits, support_y)
            grad = torch.autograd.grad(
                inner_loss,
                latent,
                create_graph=create_graph,
                retain_graph=True,
            )[0]
            latent = latent - self.inner_lr * grad

        self._encoder_penalty = (latent - latent_init.detach()).pow(2).mean()
        weights = self.decode(latent)

        # Optional weight-space fine-tuning (off by default).
        for _ in range(self.finetuning_steps):
            logits = self._classify(support_features, weights)
            inner_loss = F.cross_entropy(logits, support_y)
            grad = torch.autograd.grad(
                inner_loss,
                weights,
                create_graph=create_graph,
                retain_graph=True,
            )[0]
            weights = weights - self.finetuning_lr * grad

        self._classifier_weights = weights

    # -- forward / outer loop --------------------------------------------------

    def forward(self, x):
        if self._classifier_weights is None:
            raise RuntimeError('LEO.forward called before adapt(); no task weights yet.')
        return self._classify(self._extract(x), self._classifier_weights)

    def meta_loss(self, query_x, query_y, loss=F.cross_entropy):
        r"""Query-set loss plus LEO regularizers; returns `(total_loss, accuracy)`."""
        logits = self.forward(query_x)
        task_loss = loss(logits, query_y)
        orthogonality = _orthogonality_penalty(self.decoder.weight)
        total = (
            task_loss
            + self.kl_weight * self._kl
            + self.encoder_penalty_weight * self._encoder_penalty
            + self.orthogonality_weight * orthogonality
        )
        return total, accuracy(logits, query_y)

    def clone(self, first_order=None):
        r"""Returns a differentiable LEO clone (encoder/relation/decoder cloned with the
        graph attached; any feature extractor is shared)."""
        clone = LEO(
            input_size=self.input_size,
            ways=self.ways,
            hidden_size=self.hidden_size,
            latent_size=self.latent_size,
            inner_lr=self.inner_lr,
            finetuning_lr=self.finetuning_lr,
            adaptation_steps=self.adaptation_steps,
            finetuning_steps=self.finetuning_steps,
            kl_weight=self.kl_weight,
            encoder_penalty_weight=self.encoder_penalty_weight,
            orthogonality_weight=self.orthogonality_weight,
            first_order=self.first_order if first_order is None else first_order,
            features=self.features,
        )
        clone.encoder = clone_module(self.encoder)
        clone.relation_net = clone_module(self.relation_net)
        clone.decoder = clone_module(self.decoder)
        return clone


def leo_fast_adapt(
        batch,
        learner,
        loss=F.cross_entropy,
        adaptation_steps=None,
        shots=1,
        ways=5,
        device=None,
        queries=None,
):
    r"""LEO counterpart of `learn2learn.algorithms.fast_adapt`.

    Splits a task into support/query (contiguous per-class blocks of `shots + queries`),
    runs LEO's latent inner loop on the support set, and returns the regularized query
    `(error, accuracy)` so LEO drops into the same meta-batch outer loop as the other
    algorithms. `learner` should be a cloned `LEO`.
    """
    data, labels = batch
    if device is not None:
        data, labels = data.to(device), labels.to(device)

    if queries is None:
        queries = data.size(0) // ways - shots
    support_mask = np.zeros(data.size(0), dtype=bool)
    block_starts = np.arange(ways) * (shots + queries)
    for offset in range(shots):
        support_mask[block_starts + offset] = True
    query_mask = torch.from_numpy(~support_mask)
    support_mask = torch.from_numpy(support_mask)

    learner.adapt(data[support_mask], labels[support_mask])
    return learner.meta_loss(data[query_mask], labels[query_mask], loss)
