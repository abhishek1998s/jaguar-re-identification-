"""Class-balanced sampler with inverse-frequency weights."""

import numpy as np
from torch.utils.data import WeightedRandomSampler
from collections import Counter


def get_balanced_sampler(labels):
    """Create a WeightedRandomSampler with inverse-frequency weights."""
    counter = Counter(labels)
    num_samples = len(labels)

    # Inverse frequency weight per class
    class_weights = {cls: num_samples / count for cls, count in counter.items()}

    # Weight for each sample
    sample_weights = np.array([class_weights[label] for label in labels])
    sample_weights = sample_weights / sample_weights.sum() * num_samples

    sampler = WeightedRandomSampler(
        weights=sample_weights.tolist(),
        num_samples=num_samples,
        replacement=True,
    )
    return sampler
