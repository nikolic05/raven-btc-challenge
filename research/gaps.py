
import numpy as np
from research.clock import repair_receive_times

from research.data_access import (
    START_US,
    iter_development_tables,
)


SECOND_US = 1_000_000

GAP_THRESHOLDS = {
    "bookTicker": 5,
    "aggTrade": 15,
}


def detect_gaps(
    timestamp_batches,
    start_us,
    end_us,
    threshold_us,
):

    gaps = []
    previous = start_us
    count = 0

    for timestamps in timestamp_batches:

        if len(timestamps) == 0:
            continue

        raw = np.asarray(timestamps, dtype=np.int64)
        timestamps = repair_receive_times(raw, previous)

        for i in np.flatnonzero(timestamps > raw):
            gaps.append((
                int(raw[i]),
                int(timestamps[i]),
            ))

        combined = np.r_[previous, timestamps]

        differences = np.diff(combined)

        if np.any(differences < 0):
            raise ValueError(
                "Timestamps are not ordered"
            )

        indices = np.flatnonzero(
            differences > threshold_us
        )

        for i in indices:

            gaps.append((
                int(combined[i]),
                int(combined[i + 1]),
            ))

        previous = int(timestamps[-1])
        count += len(timestamps)

    # Handle missing observations at the end

    if count == 0 or end_us - previous > threshold_us:

        gaps.append((previous, end_us))

    return sorted(gaps)


from research.data_access import HOLDOUT_US, END_US

def find_stream_gaps(venue, stream, end_us, *, start_us=START_US, reader=None):
    if reader is None:
        if start_us != START_US or end_us > HOLDOUT_US:
            raise ValueError("Outside development boundaries")
        reader = iter_development_tables

    if not START_US <= start_us < end_us <= END_US:
        raise ValueError("Invalid collection interval")


    tables = reader(
        venue,
        stream,
        columns=["ts_local"],
        end_us=end_us,
    )

    timestamps = (
        table["ts_local"].to_numpy()
        for table in tables
    )

    return detect_gaps(
        timestamps,
        start_us,
        end_us,
        GAP_THRESHOLDS[stream] * SECOND_US,
    )


def gap_mask(grid, gaps):

    invalid = np.zeros(
        len(grid),
        dtype=bool,
    )

    for start, end in gaps:

        first = np.searchsorted(
            grid, start, side="left"
        )

        stop = np.searchsorted(
            grid,
            end + SECOND_US,
            side="left",
        )

        invalid[first:stop] = True

    return invalid

