#!/usr/bin/env python3

r"""
LEO (Latent Embedding Optimization) meta-learning algorithm.

Implements the LEO algorithm (Rusu et al., 2019) which performs meta-learning
in a low-dimensional latent space rather than the full parameter space.
"""

import torch
from torch import nn
from torch.nn import functional as F

from learn2learn.algorithms.base import MetaLearningAlgorithm
from learn2learn.algorithms.inner_loops import InnerLoop
from learn2learn.algorithms.outer_loops import OuterLoop


class LEOEncoder(nn.Module):
    """

    **Description**

    Encoder network for LEO: maps task data to a low-dimensional latent embedding.

    **Arguments**

    * **input_dim** (int) - Dimension of the input features.
    * **latent_dim** (int) - Dimension of the latent embedding.
    * **hidden_dim** (int, *optional*, default=256) - Hidden layer dimension.
    """

    def __init__(self, input_dim, latent_dim, hidden_dim=256):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim * 2),  # mean + log_var
        )
        self.latent_dim = latent_dim

    def forward(self, x):
        out = self.network(x)
        mean = out[..., :self.latent_dim]
        log_var = out[..., self.latent_dim:]
        return mean, log_var

    def sample(self, mean, log_var):
        """Reparameterization trick for sampling from the latent distribution."""
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mean + eps * std


class LEODecoder(nn.Module):
    """

    **Description**

    Decoder network for LEO: maps latent embeddings to model parameters.

    **Arguments**

    * **latent_dim** (int) - Dimension of the latent embedding.
    * **output_dim** (int) - Dimension of the output (number of model parameters).
    * **hidden_dim** (int, *optional*, default=256) - Hidden layer dimension.
    """

    def __init__(self, latent_dim, output_dim, hidden_dim=256):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z):
        return self.network(z)


class LEOInnerLoop(InnerLoop):
    """

    **Description**

    LEO inner loop: performs gradient descent in the latent space.

    **Arguments**

    * **lr** (float, *optional*, default=0.01) - Learning rate for latent updates.
    * **num_steps** (int, *optional*, default=5) - Number of inner loop steps.
    """

    def __init__(self, lr=0.01, num_steps=5):
        self.lr = lr
        self.num_steps = num_steps

    def adapt(self, model, support_data, support_labels, loss_fn,
              encoder=None, decoder=None, num_steps=None, **kwargs):
        if encoder is None or decoder is None:
            raise ValueError('LEOInnerLoop requires encoder and decoder.')
        if num_steps is None:
            num_steps = self.num_steps

        # Encode support data to latent space
        features = support_data
        if features.dim() > 2:
            features = features.view(features.size(0), -1)

        mean, log_var = encoder(features.mean(dim=0, keepdim=True))
        z = encoder.sample(mean, log_var)
        z = z.clone().detach().requires_grad_(True)

        for _ in range(num_steps):
            # Decode latent to model parameters
            params = decoder(z)
            # Apply parameters to model and compute loss
            _set_model_params(model, params)
            preds = model(support_data)
            loss = loss_fn(preds, support_labels)
            # Gradient step in latent space
            grads = torch.autograd.grad(loss, z, create_graph=True)
            z = z - self.lr * grads[0]

        return z, mean, log_var


def _set_model_params(model, flat_params):
    """Set model parameters from a flat parameter vector."""
    offset = 0
    for param in model.parameters():
        size = param.numel()
        param.data.copy_(flat_params[offset:offset + size].view_as(param.shape))
        offset += size


def _get_flat_params(model):
    """Get model parameters as a flat vector."""
    return torch.cat([p.data.view(-1) for p in model.parameters()])


def _count_parameters(model):
    """Count total number of parameters in a model."""
    return sum(p.numel() for p in model.parameters())


class LEOOuterLoop(OuterLoop):
    """

    **Description**

    LEO outer loop: updates encoder and decoder based on query set performance.
    Includes KL divergence regularization for the latent space.

    **Arguments**

    * **kl_weight** (float, *optional*, default=1e-3) - Weight for KL divergence term.
    * **ortho_weight** (float, *optional*, default=1e-3) - Weight for orthogonality penalty.
    """

    def __init__(self, kl_weight=1e-3, ortho_weight=1e-3):
        self.kl_weight = kl_weight
        self.ortho_weight = ortho_weight

    def meta_update(self, original_model, adapted_model, query_data, query_labels,
                    loss_fn, z=None, mean=None, log_var=None, decoder=None, **kwargs):
        # Decode latent to final parameters and apply to model
        if z is not None and decoder is not None:
            params = decoder(z)
            _set_model_params(original_model, params)

        # Compute query loss
        preds = original_model(query_data)
        query_loss = loss_fn(preds, query_labels)

        # KL divergence regularization
        kl_loss = torch.tensor(0.0, device=query_data.device)
        if mean is not None and log_var is not None:
            kl_loss = -0.5 * torch.sum(
                1 + log_var - mean.pow(2) - log_var.exp()
            )
            kl_loss = kl_loss * self.kl_weight

        return query_loss + kl_loss


class LEO(MetaLearningAlgorithm):
    """

    **Description**

    Implementation of the LEO (Latent Embedding Optimization) algorithm.

    LEO performs meta-learning in a low-dimensional latent space:
    - An encoder maps task data to latent embeddings.
    - An inner loop adapts the latent embeddings on the support set.
    - A decoder maps adapted embeddings to model parameters.
    - The outer loop updates the encoder and decoder.

    **Arguments**

    * **model** (nn.Module) - The base model whose parameters are generated by LEO.
    * **latent_dim** (int, *optional*, default=64) - Dimension of the latent space.
    * **encoder_hidden_dim** (int, *optional*, default=256) - Encoder hidden dimension.
    * **decoder_hidden_dim** (int, *optional*, default=256) - Decoder hidden dimension.
    * **inner_lr** (float, *optional*, default=0.01) - Inner loop learning rate.
    * **num_inner_steps** (int, *optional*, default=5) - Number of inner loop steps.
    * **kl_weight** (float, *optional*, default=1e-3) - KL divergence regularization weight.
    * **loss_fn** (callable, *optional*) - Loss function.

    **References**

    1. Rusu et al. 2019. "Meta-Learning with Latent Embedding Optimization."

    **Example**

    ~~~python
    model = l2l.vision.models.CNN4(ways=5)
    leo = LEO(model, latent_dim=64, inner_lr=0.01, num_inner_steps=5)
    meta_optimizer = torch.optim.Adam(leo.parameters(), lr=1e-3)

    for task in dataloader:
        loss, metrics = leo(task)
        loss.backward()
        meta_optimizer.step()
    ~~~
    """

    def __init__(self, model, latent_dim=64, encoder_hidden_dim=256,
                 decoder_hidden_dim=256, inner_lr=0.01, num_inner_steps=5,
                 kl_weight=1e-3, loss_fn=None):
        inner_loop = LEOInnerLoop(lr=inner_lr, num_steps=num_inner_steps)
        outer_loop = LEOOuterLoop(kl_weight=kl_weight)

        super().__init__(model, inner_loop, outer_loop, loss_fn=loss_fn)

        self.latent_dim = latent_dim
        self.inner_lr = inner_lr
        self.num_inner_steps = num_inner_steps

        # Determine dimensions
        # Compute input dim from model's first layer or a dummy forward pass
        input_dim = self._infer_input_dim(model)
        num_params = _count_parameters(model)

        # Create encoder and decoder as learnable modules
        self.encoder = LEOEncoder(input_dim, latent_dim, encoder_hidden_dim)
        self.decoder = LEODecoder(latent_dim, num_params, decoder_hidden_dim)

        # Register as submodules so their params are included in self.parameters()
        self._encoder = self.encoder
        self._decoder = self.decoder

    def _infer_input_dim(self, model):
        """Try to infer the input dimension from the model's first layer."""
        for module in model.modules():
            if isinstance(module, nn.Linear):
                return module.in_features
            elif isinstance(module, nn.Conv2d):
                return module.in_channels * module.kernel_size[0] * module.kernel_size[1]
        return 256  # Fallback

    def adapt(self, support_data, support_labels, **kwargs):
        z, mean, log_var = self.inner_loop.adapt(
            self.model, support_data, support_labels, self.loss_fn,
            encoder=self.encoder,
            decoder=self.decoder,
            num_steps=kwargs.get('num_steps', self.num_inner_steps),
        )
        # Store for outer loop
        self._last_z = z
        self._last_mean = mean
        self._last_log_var = log_var
        return z

    def meta_update(self, query_data, query_labels, adapted_model=None, **kwargs):
        meta_loss = self.outer_loop.meta_update(
            self.model, adapted_model, query_data, query_labels, self.loss_fn,
            z=getattr(self, '_last_z', None),
            mean=getattr(self, '_last_mean', None),
            log_var=getattr(self, '_last_log_var', None),
            decoder=self.decoder,
        )
        return meta_loss

    def parameters(self, recurse=True):
        """Return all learnable parameters including encoder and decoder."""
        yield from super().parameters(recurse)
        yield from self.encoder.parameters(recurse)
        yield from self.decoder.parameters(recurse)
