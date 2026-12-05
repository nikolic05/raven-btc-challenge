
import numpy as np
from research.clock import repair_receive_times

from research.data_access import (
    START_US,
    HOLDOUT_US,
    iter_development_tables,
)


SECOND_US = 1_000_000
MAX_QUOTE_AGE_SECONDS = 5

BOOK_COLUMNS = [
    "bid_px",
    "ask_px",
    "bid_qty",
    "ask_qty",
]


from research.data_access import END_US

def build_book_grid(venue, end_us, *, start_us=START_US, reader=None):
    if reader is None:
        if start_us != START_US or end_us > HOLDOUT_US:
            raise ValueError("Outside development boundaries")
        reader = iter_development_tables


    if not START_US <= start_us < end_us <= END_US:
        raise ValueError("Invalid development interval")

    if start_us % SECOND_US or end_us % SECOND_US:
        raise ValueError("End must align with second grid")

    # 1. Create the one-second time grid

    grid = np.arange(
        start_us,
        end_us,
        SECOND_US,
        dtype=np.int64,
    )

    n = len(grid)

    quote_ts = np.full(n, -1, dtype=np.int64)

    values = {
        column: np.full(n, np.nan)
        for column in BOOK_COLUMNS
    }

    previous_ts = None

    # 2. Process raw BBO data in batches

    for table in reader(
        venue,
        "bookTicker",
        columns=["ts_local"] + BOOK_COLUMNS,
        end_us=end_us,
    ):

        ts = repair_receive_times(
            table["ts_local"].to_numpy(),
            previous_ts,
        )

        if np.any(np.diff(ts) < 0):
            raise ValueError(
                "Receive timestamps are not ordered"
            )

        if previous_ts is not None:
            if ts[0] < previous_ts:
                raise ValueError(
                    "Timestamps moved backwards across files"
                )

        previous_ts = ts[-1]

        # 3. Assign events to the first eligible grid point

        bins = (
            ts - start_us + SECOND_US - 1
        ) // SECOND_US

        # Select the final event assigned to each second

        last = np.flatnonzero(
            np.r_[bins[1:] != bins[:-1], True]
        )

        last = last[bins[last] < n]
        target_bins = bins[last]

        quote_ts[target_bins] = ts[last]

        for column in BOOK_COLUMNS:

            raw = table[column].to_numpy()

            values[column][target_bins] = raw[last]

    # 4. Forward-fill the last known observation

    source = np.maximum.accumulate(
        np.where(
            quote_ts >= 0,
            np.arange(n),
            -1,
        )
    )

    has_quote = source >= 0
    safe_source = np.maximum(source, 0)

    quote_ts = np.where(
        has_quote,
        quote_ts[safe_source],
        -1,
    )

    for column in BOOK_COLUMNS:

        values[column] = np.where(
            has_quote,
            values[column][safe_source],
            np.nan,
        )

    # 5. Validate quote freshness and prices

    age = np.where(
        has_quote,
        (grid - quote_ts) / SECOND_US,
        np.nan,
    )

    bid = values["bid_px"]
    ask = values["ask_px"]

    valid = (
        has_quote
        & (age >= 0)
        & (age <= MAX_QUOTE_AGE_SECONDS)
        & np.isfinite(bid)
        & np.isfinite(ask)
        & (bid > 0)
        & (ask > bid)
        & np.isfinite(values["bid_qty"])
        & np.isfinite(values["ask_qty"])
        & (values["bid_qty"] > 0)
        & (values["ask_qty"] > 0)
    )

    # 6. Calculate the simple mid-price

    mid = np.where(
        valid,
        (bid + ask) / 2,
        np.nan,
    )

    return {
        "ts_local": grid,
        "quote_ts": quote_ts,
        "quote_age_seconds": age,
        "valid": valid,
        "mid": mid,
        **values,
    }

