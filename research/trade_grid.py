
import numpy as np
from research.clock import repair_receive_times

from research.data_access import (
    START_US,
    HOLDOUT_US,
    iter_development_tables,
)

from research.gaps import (
    find_stream_gaps,
    gap_mask,
)


SECOND_US = 1_000_000

TRADE_COLUMNS = [
    "ts_local",
    "agg_id",
    "qty",
    "is_buyer_maker",
]


from research.data_access import END_US

def build_trade_grid(venue, end_us, *, start_us=START_US, reader=None):
    if reader is None:
        if start_us != START_US or end_us > HOLDOUT_US:
            raise ValueError("Outside development boundaries")
        reader = iter_development_tables


    if not START_US <= start_us < end_us <= END_US:
        raise ValueError("Invalid development interval")

    if start_us % SECOND_US or end_us % SECOND_US:
        raise ValueError("End must align with second grid")

    # 1. Create the one-second grid

    grid = np.arange(
        start_us,
        end_us,
        SECOND_US,
        dtype=np.int64,
    )

    n = len(grid)

    buy_volume = np.zeros(n)
    sell_volume = np.zeros(n)
    trade_count = np.zeros(n)

    previous_id = None
    previous_ts = None

    duplicates = 0

    # 2. Read raw aggregated trades

    for table in reader(
        venue,
        "aggTrade",
        columns=TRADE_COLUMNS,
        end_us=end_us,
    ):

        for column in TRADE_COLUMNS:
            if table[column].null_count:
                raise ValueError(
                    f"Missing trade field: {column}"
                )

        ts = repair_receive_times(
            table["ts_local"].to_numpy(),
            previous_ts,
        )
        ids = table["agg_id"].to_numpy()
        qty = table["qty"].to_numpy()
        maker = table["is_buyer_maker"].to_numpy()

        if np.any(~np.isfinite(qty) | (qty <= 0)):
            raise ValueError("Invalid trade quantity")

        if np.any(np.diff(ts) < 0):
            raise ValueError("Unordered timestamps")

        if np.any(np.diff(ids) < 0):
            raise ValueError("Unordered trade IDs")

        # 3. Detect duplicate trade IDs

        keep = np.r_[True, ids[1:] != ids[:-1]]

        if previous_id is not None:

            if ts[0] < previous_ts:
                raise ValueError(
                    "Timestamps moved backwards"
                )

            if ids[0] < previous_id:
                raise ValueError(
                    "Trade IDs moved backwards"
                )

            if ids[0] == previous_id:
                keep[0] = False

        duplicates += int(np.count_nonzero(~keep))

        previous_id = int(ids[-1])
        previous_ts = int(ts[-1])

        ts = ts[keep]
        qty = qty[keep]
        maker = maker[keep]

        # 4. Assign trades to eligible grid points

        bins = (
            ts - start_us + SECOND_US - 1
        ) // SECOND_US

        inside = (bins >= 0) & (bins < n)

        bins = bins[inside]
        qty = qty[inside]
        maker = maker[inside]

        # 5. Aggregate aggressive trade volume

        np.add.at(
            buy_volume,
            bins[~maker],
            qty[~maker],
        )

        np.add.at(
            sell_volume,
            bins[maker],
            qty[maker],
        )

        np.add.at(
            trade_count,
            bins,
            1,
        )

    # 6. Identify missing observations

    gaps = find_stream_gaps(venue, "aggTrade", end_us, start_us=start_us, reader=reader)

    invalid = gap_mask(grid, gaps)

    # The first second has no complete history
    invalid[0] = True

    # 7. Calculate volume and delta

    total_volume = buy_volume + sell_volume
    delta = buy_volume - sell_volume

    relative_delta = np.divide(
        delta,
        total_volume,
        out=np.zeros(n),
        where=total_volume > 0,
    )

    # Missing data is not zero trading activity

    for values in [
        buy_volume,
        sell_volume,
        total_volume,
        trade_count,
        delta,
        relative_delta,
    ]:
        values[invalid] = np.nan

    return {
        "ts_local": grid,
        "buy_volume": buy_volume,
        "sell_volume": sell_volume,
        "total_volume": total_volume,
        "agg_trade_count": trade_count,
        "delta": delta,
        "relative_delta": relative_delta,
        "valid": ~invalid,
        "duplicates_removed": duplicates,
    }

