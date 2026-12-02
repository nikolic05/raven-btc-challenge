import numpy as np


Z_THRESHOLD = 2.0


def trailing_return_bps(mid, invalid, window):

    mid = np.asarray(mid, dtype=float)
    invalid = np.asarray(invalid, dtype=bool)

    if mid.ndim != 1 or invalid.shape != mid.shape:
        raise ValueError("Invalid input shapes")

    if window <= 0:
        raise ValueError("Invalid window")

    bad = (
        invalid
        | ~np.isfinite(mid)
        | (mid <= 0)
    )

    log_mid = np.full(len(mid), np.nan)

    np.log(
        mid,
        out=log_mid,
        where=~bad,
    )

    prefix = np.r_[
        0,
        np.cumsum(bad, dtype=np.int64)
    ]

    result = np.full(len(mid), np.nan)

    if len(mid) > window:

        invalid_count = (
            prefix[window + 1:]
            - prefix[:-(window + 1)]
        )

        returns = 10_000 * (
            log_mid[window:]
            - log_mid[:-window]
        )

        result[window:] = np.where(
            invalid_count == 0,
            returns,
            np.nan,
        )

    return result


def build_divergence_features(
    mid,
    invalid,
    delta,
    zscore,
    window,
    threshold=Z_THRESHOLD,
):

    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Invalid Z-score threshold")

    momentum = trailing_return_bps(
        mid, invalid, window
    )

    delta = np.asarray(delta, dtype=float)
    zscore = np.asarray(zscore, dtype=float)

    if not (
        delta.shape == zscore.shape == momentum.shape
    ):
        raise ValueError("Input shapes must match")

    valid = (
        np.isfinite(momentum)
        & np.isfinite(delta)
        & np.isfinite(zscore)
    )

    # Abnormal buying with falling price

    trapped_buyers = (
        valid
        & (delta > 0)
        & (zscore >= threshold)
        & (momentum < 0)
    )

    # Abnormal selling with rising price

    trapped_sellers = (
        valid
        & (delta < 0)
        & (zscore <= -threshold)
        & (momentum > 0)
    )

    # Signed divergence intensity

    score = np.full(len(delta), np.nan)

    score[valid] = 0.0

    active = trapped_buyers | trapped_sellers

    score[active] = -zscore[active]

    return {
        "past_return_bps": momentum,
        "trapped_buyers": trapped_buyers,
        "trapped_sellers": trapped_sellers,
        "divergence_score": score,
        "valid": valid,
    }

