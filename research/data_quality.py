
import argparse
from datetime import datetime

import numpy as np

from research.data_access import (
    iter_development_tables,
    START_US,
    HOLDOUT_US,
)


def audit_stream(venue, stream, end_us):

    is_book = stream == "bookTicker"
    id_col = "update_id" if is_book else "agg_id"

    columns = [
        "ts_local",
        "ts_exchange",
        id_col,
    ]

    if is_book:
        columns += ["bid_px", "ask_px"]
    else:
        columns += ["price"]

    stats = {
        "files": 0,
        "records": 0,
        "repeated_adjacent_ids": 0,
        "backward_ids": 0,
        "backward_timestamps": 0,
        "max_gap_seconds": 0.0,
        "suspected_gaps": 0,
        "suspected_gap_seconds": 0.0,
        "crossed_books": 0,
        "locked_books": 0,
        "invalid_prices": 0,
        "missing_exchange_timestamps": 0,
    }

    gap_threshold = 5 if is_book else 15

    previous_id = None
    previous_ts = None

    for table in iter_development_tables(
        venue,
        stream,
        columns=columns,
        end_us=end_us,
    ):

        ts = table["ts_local"].to_numpy()
        ids = table[id_col].to_numpy()

        stats["files"] += 1
        stats["records"] += len(ts)

        stats["missing_exchange_timestamps"] += (
            table["ts_exchange"].null_count
        )

        if previous_ts is None:
            time_diff = np.diff(ts)
            id_diff = np.diff(ids)

        else:
            time_diff = np.diff(
                ts, prepend=previous_ts
            )

            id_diff = np.diff(
                ids, prepend=previous_id
            )

        stats["repeated_adjacent_ids"] += int(
            np.count_nonzero(id_diff == 0)
        )

        stats["backward_ids"] += int(
            np.count_nonzero(id_diff < 0)
        )

        stats["backward_timestamps"] += int(
            np.count_nonzero(time_diff < 0)
        )

        gaps = time_diff / 1_000_000

        if len(gaps) > 0:

            stats["max_gap_seconds"] = max(
                stats["max_gap_seconds"],
                float(np.max(gaps)),
            )

            suspected = gaps > gap_threshold

            stats["suspected_gaps"] += int(
                np.count_nonzero(suspected)
            )

            stats["suspected_gap_seconds"] += float(
                np.sum(gaps[suspected])
            )

        if is_book:

            bid = table["bid_px"].to_numpy()
            ask = table["ask_px"].to_numpy()

            stats["crossed_books"] += int(
                np.count_nonzero(bid > ask)
            )

            stats["locked_books"] += int(
                np.count_nonzero(bid == ask)
            )

            invalid = (
                ~np.isfinite(bid)
                | ~np.isfinite(ask)
                | (bid <= 0)
                | (ask <= 0)
            )

        else:

            price = table["price"].to_numpy()

            invalid = (
                ~np.isfinite(price)
                | (price <= 0)
            )

        stats["invalid_prices"] += int(
            np.count_nonzero(invalid)
        )

        previous_id = int(ids[-1])
        previous_ts = int(ts[-1])

    duration = (end_us - START_US) / 1_000_000

    stats["messages_per_second"] = (
        stats["records"] / duration
    )

    return stats


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--end",
        required=True,
        help="Exclusive audit end in ISO UTC format",
    )

    args = parser.parse_args()

    end = datetime.fromisoformat(
        args.end.replace("Z", "+00:00")
    )

    if end.tzinfo is None:
        parser.error("Timezone is required")

    end_us = int(end.timestamp() * 1_000_000)

    if not START_US < end_us <= HOLDOUT_US:
        parser.error("End exceeds development boundaries")

    for venue in ["binance_spot", "binance_um"]:

        for stream in ["bookTicker", "aggTrade"]:

            stats = audit_stream(
                venue, stream, end_us
            )

            print("\n" + "=" * 60)
            print(f"{venue} | {stream}")
            print("=" * 60)

            for key, value in stats.items():

                if isinstance(value, float):
                    print(f"{key}: {value:,.4f}")
                else:
                    print(f"{key}: {value:,}")


if __name__ == "__main__":
    main()

