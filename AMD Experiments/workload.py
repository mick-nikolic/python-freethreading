"""
CPU-bound pure computation kernels shared across all experiments.

All functions are pure: given the same inputs they always return the
same outputs, read no external state, and write to nothing. This purity
guarantees they are safe to call from any number of concurrent threads
simultaneously without synchronisation.

compute_item: scalar kernel used by experiments 1 and 2.
monte_carlo_pi_chunk: realistic numerical workload used by experiment 2.
compute_chunk_stats: structured kernel used by experiment 3.
"""

import math
import random


def compute_item(i: int) -> float:
    """
    Pure CPU-bound computation: sqrt(i * log(i + 1)).

    Args:
        i: Non-negative integer index.

    Returns:
        sqrt(i * log(i + 1.0)) as a float. Returns 0.0 for i == 0.
    """
    return math.sqrt(i * math.log(i + 1.0))


def monte_carlo_pi_chunk(n_samples: int, seed: int) -> float:
    """
    Estimate pi via Monte Carlo sampling over the unit square.

    Pure: deterministic for a given (n_samples, seed) pair.
    CPU-bound with no shared state.

    Args:
        n_samples: Number of random (x, y) points to sample.
        seed:      RNG seed; fixes output for reproducibility.

    Returns:
        pi estimate: 4 * (points inside unit circle) / n_samples.
    """
    rng = random.Random(seed)
    inside = sum(
        1 for _ in range(n_samples)
        if rng.random() ** 2 + rng.random() ** 2 <= 1.0
    )
    return 4.0 * inside / n_samples


def compute_chunk_stats(start: int, end: int) -> dict:
    """
    Compute summary statistics over compute_item(i) for i in [start, end).

    Pure — no side effects, no shared state accessed or modified.

    Args:
        start: Inclusive start of the integer range (>= 0).
        end:   Exclusive end of the integer range.

    Returns:
        dict with keys: sum, min, max, count, mean.
        All values are 0.0 / 0 if end <= start.
    """
    if end <= start:
        return {'sum': 0.0, 'min': 0.0, 'max': 0.0, 'count': 0, 'mean': 0.0}
    values = [compute_item(i) for i in range(start, end)]
    total = sum(values)
    return {
        'sum':   total,
        'min':   min(values),
        'max':   max(values),
        'count': len(values),
        'mean':  total / len(values),
    }
