
import numpy as np


SECOND_US = 1_000_000
HORIZONS = (5, 30)


def make_targets(grid, mid, invalid):

    grid = np.asarray(grid)
    mid = np.asarray(mid, dtype=float)
    invalid = np.asarray(invalid, dtype=bool)

    if grid.ndim != 1 or mid.ndim != 1 or invalid.ndim != 1:
        raise ValueError("Inputs must be one-dimensional")

    if not (len(grid) == len(mid) == len(invalid)):
        raise ValueError("Input lengths must match")

    if np.any(np.diff(grid) != SECOND_US):
        raise ValueError("Grid must have one-second spacing")

    # Identify unusable observations

    bad = (
        invalid
        | ~np.isfinite(mid)
        | (mid <= 0)
    )

    # Calculate logarithmic prices

    log_mid = np.full(len(mid), np.nan)

    np.log(
        mid,
        out=log_mid,
        where=~bad,
    )

    # Cumulative number of invalid observations

    prefix = np.r_[
        0,
        np.cumsum(bad, dtype=np.int64)
    ]

    targets = {}

    for horizon in HORIZONS:

        y = np.full(len(mid), np.nan)

        if len(mid) > horizon:

            invalid_count = (
                prefix[horizon + 1:]
                - prefix[:-(horizon + 1)]
            )

            valid_window = invalid_count == 0

            returns = 10_000 * (
                log_mid[horizon:]
                - log_mid[:-horizon]
            )

            y[:-horizon] = np.where(
                valid_window,
                returns,
                np.nan,
            )

        targets[f"y{horizon}"] = y

    return targets

