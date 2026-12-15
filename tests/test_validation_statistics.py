import numpy as np

from algorithm.validation_statistics import sample_task_blocks


def test_moving_blocks_never_cross_task_boundaries():
    offsets = np.array([0, 11, 28])
    indices = sample_task_blocks(offsets, block_length=4, rng=np.random.default_rng(3))

    assert len(indices) == 28
    assert np.all((indices[:11] >= 0) & (indices[:11] < 11))
    assert np.all((indices[11:] >= 11) & (indices[11:] < 28))


def test_moving_blocks_are_locally_consecutive():
    offsets = np.array([0, 16])
    indices = sample_task_blocks(offsets, block_length=4, rng=np.random.default_rng(5))
    blocks = indices.reshape(-1, 4)

    assert np.all(np.diff(blocks, axis=1) == 1)
