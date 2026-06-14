#!/usr/bin/env python3

r"""
BOIL: Body Only Inner Loop.

BOIL (Oh et al. 2021) is the complement of ANIL. Where ANIL freezes the body and adapts
only the head, BOIL freezes the head and adapts only the body (the feature extractor)
during the inner loop. The authors argue this forces *representation change* during
adaptation, which improves cross-domain few-shot transfer. The head is still meta-trained
in the outer loop; it is simply held fixed during the inner loop. (A frozen / cosine head
is also common in the BOIL literature; here the head is a standard module, meta-trained but
not inner-loop adapted.)

Like `ANIL`, this mirrors `MAML`'s interface (`clone()`, `adapt(loss)`, `forward()`) so the
shared training loop (`learn2learn.algorithms.fast_adapt`) works unchanged. Internally the
body is a `MAML`; the head is an ordinary module shared across task-clones (not adapted, so
no per-task cloning is needed).

Note: in the standard literature BOIL adapts the *body*, not the head -- it is intentionally
the opposite of ANIL. Implementing it as head-only would merely duplicate ANIL.
"""

from learn2learn.algorithms.maml import MAML
from learn2learn.algorithms.meta_algorithm import MetaLearningAlgorithm


class BOIL(MetaLearningAlgorithm):

    r"""
    [[Source]](https://github.com/learnables/learn2learn/blob/master/learn2learn/algorithms/boil.py)

    **Description**

    High-level implementation of *BOIL* (Body Only Inner Loop).

    Only the `features` (body) are adapted on the support set; the `classifier` (head) is
    held fixed during the inner loop but is still meta-optimized in the outer loop.

    **Arguments**

    * **features** (Module) - Feature extractor; adapted on each task's support set. May
        also be a pre-wrapped `MAML` (used internally by `clone`).
    * **classifier** (Module) - Classification head; meta-trained but not inner-loop adapted.
    * **lr** (float, *optional*, default=0.1) - Fast-adaptation learning rate for the body.
    * **first_order** (bool, *optional*, default=False) - First-order approximation.
    * **allow_unused** (bool, *optional*, default=None) - Forwarded to the body `MAML`.
    * **allow_nograd** (bool, *optional*, default=False) - Forwarded to the body `MAML`.

    **References**

    1. Oh et al. 2021. "BOIL: Towards Representation Change for Few-shot Learning." ICLR.

    **Example**

    ~~~python
    model = l2l.vision.models.OmniglotFC(28 ** 2, ways)
    boil = l2l.algorithms.BOIL(model.features, model.classifier, lr=0.1)
    opt = torch.optim.Adam(boil.parameters(), lr=0.003)

    learner = boil.clone()
    error = loss(learner(support_x), support_y)
    learner.adapt(error)            # adapts the body only
    valid_error = loss(learner(query_x), query_y)
    valid_error.backward()          # meta-grads reach both body and head
    ~~~
    """

    def __init__(
            self,
            features,
            classifier,
            lr=0.1,
            first_order=False,
            allow_unused=None,
            allow_nograd=False,
    ):
        super(BOIL, self).__init__()
        self.lr = lr
        self.first_order = first_order
        self.allow_unused = allow_unused
        self.allow_nograd = allow_nograd
        if isinstance(features, MAML):
            self.features = features
        else:
            self.features = MAML(
                features,
                lr=lr,
                first_order=first_order,
                allow_unused=allow_unused,
                allow_nograd=allow_nograd,
            )
        self.classifier = classifier

    def forward(self, x):
        return self.classifier(self.features(x))

    def adapt(self, loss, first_order=None, allow_unused=None, allow_nograd=None):
        """Adapts the body on the support-set `loss` (classification head stays fixed)."""
        self.features.adapt(
            loss,
            first_order=first_order,
            allow_unused=allow_unused,
            allow_nograd=allow_nograd,
        )

    def clone(self, first_order=None, allow_unused=None, allow_nograd=None):
        """Returns a BOIL clone: a fresh differentiable body and the shared head."""
        return BOIL(
            self.features.clone(
                first_order=first_order,
                allow_unused=allow_unused,
                allow_nograd=allow_nograd,
            ),
            self.classifier,  # shared: the head is not adapted in the inner loop
            lr=self.lr,
            first_order=self.first_order,
            allow_unused=self.allow_unused,
            allow_nograd=self.allow_nograd,
        )
