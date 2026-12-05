import numpy as np


MAX_CLOCK_CORRECTION_US = 100_000


def repair_receive_times(
    timestamps,
    previous_ts=None,
):

    raw = np.asarray(timestamps, dtype=np.int64)

    if raw.ndim != 1:
        raise ValueError("Expected one-dimensional timestamps")

    if len(raw) == 0:
        return raw.copy()

    corrected = np.maximum.accumulate(raw)

    if previous_ts is not None:
        corrected = np.maximum(
            corrected, previous_ts
        )

    correction = corrected - raw

    max_correction = int(correction.max())

    if max_correction > MAX_CLOCK_CORRECTION_US:
        raise ValueError(
            f"Clock regression too large: "
            f"{max_correction} microseconds"
        )

    return corrected
