#!/usr/bin/env python3

r"""
ANIL: Almost No Inner Loop.

Raghu et al. (2020) showed that most of MAML's benefit comes from *feature reuse* rather
than rapid adaptation: freezing the feature extractor during fast-adaptation and adapting
only the classification head ("almost no inner loop") matches full MAML on standard
few-shot benchmarks. The feature extractor is still meta-trained in the outer loop; it is
simply held fixed during the inner loop.

This implementation deliberately mirrors `MAML`'s interface (`clone()`, `adapt(loss)`,
`forward()`) so the same training loop (`learn2learn.algorithms.fast_adapt`) drives ANIL
and MAML interchangeably. Internally the head is a `MAML`; the body is an ordinary module
shared across task-clones (it is not adapted, so there is no need to clone it per task).
"""

from learn2learn.algorithms.maml import MAML
from learn2learn.algorithms.meta_algorithm import MetaLearningAlgorithm


class ANIL(MetaLearningAlgorithm):

    r"""
    [[Source]](https://github.com/learnables/learn2learn/blob/master/learn2learn/algorithms/anil.py)

    **Description**

    High-level implementation of *ANIL* (Almost No Inner Loop).

    Only the `classifier` (head) is adapted on the support set; the `features` (body) are
    used as a fixed feature extractor during the inner loop but are still meta-optimized in
    the outer loop.

    **Arguments**

    * **features** (Module) - Feature extractor; meta-trained but not inner-loop adapted.
    * **classifier** (Module) - Classification head; adapted on each task's support set.
        May also be a pre-wrapped `MAML` (used internally by `clone`).
    * **lr** (float, *optional*, default=0.1) - Fast-adaptation learning rate for the head.
    * **first_order** (bool, *optional*, default=False) - First-order approximation.
    * **allow_unused** (bool, *optional*, default=None) - Forwarded to the head `MAML`.
    * **allow_nograd** (bool, *optional*, default=False) - Forwarded to the head `MAML`.

    **References**

    1. Raghu et al. 2020. "Rapid Learning or Feature Reuse? Towards Understanding the
       Effectiveness of MAML." ICLR.

    **Example**

    ~~~python
    model = l2l.vision.models.OmniglotFC(28 ** 2, ways)
    anil = l2l.algorithms.ANIL(model.features, model.classifier, lr=0.1)
    opt = torch.optim.Adam(anil.parameters(), lr=0.003)

    learner = anil.clone()
    error = loss(learner(support_x), support_y)
    learner.adapt(error)            # adapts the head only
    valid_error = loss(learner(query_x), query_y)
    valid_error.backward()          # meta-grads reach both head and features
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
        super(ANIL, self).__init__()
        self.lr = lr
        self.first_order = first_order
        self.allow_unused = allow_unused
        self.allow_nograd = allow_nograd
        self.features = features
        if isinstance(classifier, MAML):
            self.classifier = classifier
        else:
            self.classifier = MAML(
                classifier,
                lr=lr,
                first_order=first_order,
                allow_unused=allow_unused,
                allow_nograd=allow_nograd,
            )

    def forward(self, x):
        return self.classifier(self.features(x))

    def adapt(self, loss, first_order=None, allow_unused=None, allow_nograd=None):
        """Adapts the classification head on the support-set `loss` (body stays fixed)."""
        self.classifier.adapt(
            loss,
            first_order=first_order,
            allow_unused=allow_unused,
            allow_nograd=allow_nograd,
        )

    def clone(self, first_order=None, allow_unused=None, allow_nograd=None):
        """Returns an ANIL clone: a fresh differentiable head and the shared body."""
        return ANIL(
            self.features,  # shared: the body is not adapted in the inner loop
            self.classifier.clone(
                first_order=first_order,
                allow_unused=allow_unused,
                allow_nograd=allow_nograd,
            ),
            lr=self.lr,
            first_order=self.first_order,
            allow_unused=self.allow_unused,
            allow_nograd=self.allow_nograd,
        )
