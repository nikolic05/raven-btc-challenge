
import numpy as np
import pandas as pd


WINDOWS = (5, 30)
HISTORY_LENGTH = 1000


def build_delta_features(
    delta_1s,
    volume_1s,
    window,
    history=HISTORY_LENGTH,
):

    if window <= 0 or history <= 1:
        raise ValueError("Invalid window or history")

    delta_1s = np.asarray(delta_1s, dtype=float)
    volume_1s = np.asarray(volume_1s, dtype=float)

    if delta_1s.ndim != 1 or volume_1s.ndim != 1:
        raise ValueError("Inputs must be one-dimensional")

    if len(delta_1s) != len(volume_1s):
        raise ValueError("Input lengths must match")

    # 1. Identify unusable observations

    valid = (
        np.isfinite(delta_1s)
        & np.isfinite(volume_1s)
        & (volume_1s >= 0)
    )

    delta = pd.Series(
        np.where(valid, delta_1s, np.nan)
    )

    volume = pd.Series(
        np.where(valid, volume_1s, np.nan)
    )

    # 2. Aggregate trailing delta and volume

    rolling_delta = delta.rolling(
        window=window,
        min_periods=window,
    ).sum()

    rolling_volume = volume.rolling(
        window=window,
        min_periods=window,
    ).sum()

    # 3. Historical reference without overlap
    # with the current observation window

    reference = rolling_delta.shift(window).rolling(
        window=history,
        min_periods=history,
    )

    historical_mean = reference.mean().to_numpy()

    historical_median = reference.median().to_numpy()

    historical_std = reference.std(ddof=0).to_numpy()

    # 4. Convert rolling statistics to arrays

    current_delta = rolling_delta.to_numpy()
    current_volume = rolling_volume.to_numpy()

    # 5. Calculate relative delta

    relative_delta = np.full(
        len(delta), np.nan
    )

    np.divide(
        current_delta,
        current_volume,
        out=relative_delta,
        where=(
            np.isfinite(current_volume)
            & (current_volume > 0)
        ),
    )

    relative_delta[
        (current_volume == 0)
        & np.isfinite(current_delta)
    ] = 0.0

    # 6. Calculate historical delta Z-score

    zscore = np.full(
        len(delta), np.nan
    )

    valid_reference = (
        np.isfinite(current_delta)
        & np.isfinite(historical_mean)
        & np.isfinite(historical_std)
        & (historical_std > 0)
    )

    np.divide(
        current_delta - historical_mean,
        historical_std,
        out=zscore,
        where=valid_reference,
    )

    return {
        "delta": current_delta,
        "volume": current_volume,
        "relative_delta": relative_delta,
        "historical_mean": historical_mean,
        "historical_median": historical_median,
        "historical_std": historical_std,
        "delta_zscore": zscore,
    }

