#!/usr/bin/env python3

r"""
Sampling strategies for few-shot task construction.

Provides various strategies for selecting classes in few-shot episodes,
from uniform random to difficulty-aware sampling.
"""

import random
from abc import ABC, abstractmethod

import numpy as np


class SamplingStrategy(ABC):
    """

    **Description**

    Abstract base class for class sampling strategies in few-shot learning.
    """

    @abstractmethod
    def sample_classes(self, labels, num_ways):
        """

        **Arguments**

        * **labels** (list) - All available class labels.
        * **num_ways** (int) - Number of classes to sample.

        **Returns**

        * **selected_labels** (list) - The sampled class labels.
        """
        raise NotImplementedError

    def __call__(self, labels, num_ways):
        return self.sample_classes(labels, num_ways)


class UniformSampling(SamplingStrategy):
    """

    **Description**

    Uniformly random class sampling (default behavior).

    Each class has equal probability of being selected.

    **Example**

    ~~~python
    strategy = UniformSampling()
    selected = strategy.sample_classes(labels=[0, 1, 2, 3, 4, 5], num_ways=3)
    ~~~
    """

    def sample_classes(self, labels, num_ways):
        if num_ways > len(labels):
            raise ValueError(
                f'Cannot sample {num_ways} classes from {len(labels)} available.'
            )
        return random.sample(list(labels), num_ways)


class BalancedSampling(SamplingStrategy):
    """

    **Description**

    Balanced class sampling that accounts for varying class sizes.

    Classes with fewer samples have higher selection probability,
    preventing bias toward classes with many samples.

    **Arguments**

    * **labels_to_indices** (dict) - Mapping from class label to list of sample indices.

    **Example**

    ~~~python
    strategy = BalancedSampling(labels_to_indices=meta_dataset.labels_to_indices)
    selected = strategy.sample_classes(labels=[0, 1, 2], num_ways=2)
    ~~~
    """

    def __init__(self, labels_to_indices=None):
        self.labels_to_indices = labels_to_indices or {}

    def sample_classes(self, labels, num_ways):
        if num_ways > len(labels):
            raise ValueError(
                f'Cannot sample {num_ways} classes from {len(labels)} available.'
            )
        if not self.labels_to_indices:
            return random.sample(list(labels), num_ways)

        # Compute inverse-frequency weights
        weights = []
        label_list = list(labels)
        for label in label_list:
            count = len(self.labels_to_indices.get(label, []))
            weights.append(1.0 / max(count, 1))
        weights = np.array(weights)
        weights /= weights.sum()

        selected_indices = np.random.choice(
            len(label_list), size=num_ways, replace=False, p=weights
        )
        return [label_list[i] for i in selected_indices]


class HardExampleSampling(SamplingStrategy):
    """

    **Description**

    Hard example sampling: selects classes that the model finds most difficult.

    Requires a scoring function that returns difficulty scores for each class.
    Classes with higher difficulty scores are sampled with higher probability.

    **Arguments**

    * **scoring_fn** (callable, *optional*) - A function that takes a class label and
        returns a difficulty score (higher = harder). If None, falls back to uniform.
    * **temperature** (float, *optional*, default=1.0) - Temperature for softmax
        over difficulty scores. Lower values concentrate sampling on harder classes.

    **Example**

    ~~~python
    def score(label):
        # Higher score = harder class
        return model_confidence_scores.get(label, 0.5)
    strategy = HardExampleSampling(scoring_fn=score, temperature=0.5)
    ~~~
    """

    def __init__(self, scoring_fn=None, temperature=1.0):
        self.scoring_fn = scoring_fn
        self.temperature = temperature

    def sample_classes(self, labels, num_ways):
        if num_ways > len(labels):
            raise ValueError(
                f'Cannot sample {num_ways} classes from {len(labels)} available.'
            )
        if self.scoring_fn is None:
            return random.sample(list(labels), num_ways)

        label_list = list(labels)
        scores = np.array([self.scoring_fn(l) for l in label_list])

        # Softmax with temperature
        scores = scores / max(self.temperature, 1e-8)
        scores = scores - scores.max()  # numerical stability
        exp_scores = np.exp(scores)
        probs = exp_scores / exp_scores.sum()

        selected_indices = np.random.choice(
            len(label_list), size=num_ways, replace=False, p=probs
        )
        return [label_list[i] for i in selected_indices]

    def update_scores(self, scoring_fn):
        """Update the scoring function (e.g., after model evaluation)."""
        self.scoring_fn = scoring_fn


class ProgressiveDifficultySampling(SamplingStrategy):
    """

    **Description**

    Progressive difficulty sampling: starts with easy classes and gradually
    increases task difficulty during training.

    Uses a schedule to interpolate between easy and hard sampling.

    **Arguments**

    * **scoring_fn** (callable, *optional*) - Difficulty scoring function.
    * **difficulty_schedule** (str, *optional*, default='linear') - How difficulty
        progresses: ``'linear'``, ``'exponential'``, or ``'step'``.
    * **total_steps** (int, *optional*, default=1000) - Total training steps for
        the schedule.
    * **min_temperature** (float, *optional*, default=0.1) - Minimum temperature
        (maximum difficulty concentration) at the end of training.
    * **max_temperature** (float, *optional*, default=5.0) - Maximum temperature
        (near-uniform sampling) at the start of training.

    **Example**

    ~~~python
    strategy = ProgressiveDifficultySampling(
        scoring_fn=model_score_fn,
        difficulty_schedule='linear',
        total_steps=5000,
    )
    # Call at each training step
    selected = strategy.sample_classes(labels, num_ways=5)
    strategy.step()
    ~~~
    """

    def __init__(self, scoring_fn=None, difficulty_schedule='linear',
                 total_steps=1000, min_temperature=0.1, max_temperature=5.0):
        self.scoring_fn = scoring_fn
        self.difficulty_schedule = difficulty_schedule
        self.total_steps = total_steps
        self.min_temperature = min_temperature
        self.max_temperature = max_temperature
        self.current_step = 0

    def _get_temperature(self):
        progress = min(self.current_step / max(self.total_steps, 1), 1.0)
        if self.difficulty_schedule == 'linear':
            return self.max_temperature - progress * (self.max_temperature - self.min_temperature)
        elif self.difficulty_schedule == 'exponential':
            return self.max_temperature * (self.min_temperature / self.max_temperature) ** progress
        elif self.difficulty_schedule == 'step':
            if progress < 0.33:
                return self.max_temperature
            elif progress < 0.66:
                return (self.max_temperature + self.min_temperature) / 2
            else:
                return self.min_temperature
        else:
            raise ValueError(f'Unknown schedule: {self.difficulty_schedule}')

    def sample_classes(self, labels, num_ways):
        if num_ways > len(labels):
            raise ValueError(
                f'Cannot sample {num_ways} classes from {len(labels)} available.'
            )
        if self.scoring_fn is None:
            return random.sample(list(labels), num_ways)

        label_list = list(labels)
        temperature = self._get_temperature()

        scores = np.array([self.scoring_fn(l) for l in label_list])
        scores = scores / max(temperature, 1e-8)
        scores = scores - scores.max()
        exp_scores = np.exp(scores)
        probs = exp_scores / exp_scores.sum()

        selected_indices = np.random.choice(
            len(label_list), size=num_ways, replace=False, p=probs
        )
        return [label_list[i] for i in selected_indices]

    def step(self):
        """Advance the difficulty schedule by one step."""
        self.current_step += 1

    def reset(self):
        """Reset the schedule to the beginning."""
        self.current_step = 0
