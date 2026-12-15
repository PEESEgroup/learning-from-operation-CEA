"""Reusable statistics helpers for temporally correlated validation data."""

from __future__ import annotations

import numpy as np


def sample_task_blocks(offsets, block_length, rng):
    """Sample moving blocks without ever crossing a task boundary."""

    indices = []
    for first, last in zip(offsets[:-1], offsets[1:]):
        length = int(last - first)
        needed = int(np.ceil(length / block_length))
        starts = rng.integers(0, max(1, length - block_length + 1), size=needed)
        task = np.concatenate(
            [np.arange(start, min(start + block_length, length)) for start in starts]
        )[:length]
        indices.append(task + first)
    return np.concatenate(indices)


__all__ = ["sample_task_blocks"]
