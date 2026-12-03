
import numpy as np


SECOND_US = 1_000_000


def expanding_splits(grid, horizon, n_folds=3):

    grid = np.asarray(grid)

    if grid.ndim != 1:
        raise ValueError("Expected one-dimensional grid")

    if np.any(np.diff(grid) != SECOND_US):
        raise ValueError("Grid must have one-second spacing")

    if horizon not in (5, 30):
        raise ValueError("Invalid horizon")

    if n_folds <= 0:
        raise ValueError("Invalid number of folds")

    n = len(grid)

    initial_train = n // 2

    boundaries = np.linspace(
        initial_train,
        n,
        n_folds + 1,
        dtype=np.int64,
    )

    for fold in range(n_folds):

        left = int(boundaries[fold])
        right = int(boundaries[fold + 1])

        if left <= horizon or right - left <= horizon:
            raise ValueError("Insufficient data for fold")

        # Purge training labels crossing validation start

        train_idx = np.arange(
            0,
            left - horizon,
        )

        # Exclude validation labels crossing fold end

        val_idx = np.arange(
            left,
            right - horizon,
        )

        yield fold + 1, train_idx, val_idx

