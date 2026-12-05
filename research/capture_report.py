
import argparse
import re

from pathlib import Path
from datetime import datetime, timezone

from research.data_access import (
    START_US,
    END_US,
)


S = 1_000_000

STREAMS = (
    "spot_book",
    "spot_trade",
    "perp_book",
    "perp_trade",
)

PATTERN = re.compile(
    r"(spot_book|spot_trade|perp_book|perp_trade)"
    r" (DISCONNECTED|FIRST_MESSAGE)"
    r" (?:last_received|ts_local)=(\d+)"
)


def utc(ts):

    return datetime.fromtimestamp(
        ts / S,
        tz=timezone.utc,
    ).isoformat()


def merge_intervals(intervals):

    merged = []

    for start, end in sorted(intervals):

        if merged and start <= merged[-1][1]:

            merged[-1] = (
                merged[-1][0],
                max(merged[-1][1], end),
            )

        else:
            merged.append((start, end))

    return merged


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--end", required=True)

    parser.add_argument(
        "--log",
        default="logs/collector.log",
    )

    args = parser.parse_args()

    dt = datetime.fromisoformat(
        args.end.replace("Z", "+00:00")
    )

    if dt.tzinfo is None:
        parser.error("Timezone is required")

    end_us = int(dt.timestamp() * S)

    if not START_US < end_us <= END_US:
        parser.error("Invalid report interval")

    if dt > datetime.now(timezone.utc):
        parser.error("Report interval has not finished")

    pending = {}
    gaps = {stream: [] for stream in STREAMS}
    unpaired = {stream: 0 for stream in STREAMS}

    def add_gap(stream, start, end):

        start = max(start, START_US)
        end = min(end, end_us)

        if start < end:
            gaps[stream].append((start, end))

    with Path(args.log).open() as file:

        for line in file:

            match = PATTERN.search(line)

            if not match:
                continue

            log_time = datetime.fromisoformat(
                line.split()[0].replace("Z", "+00:00")
            )

            log_us = int(log_time.timestamp() * S)

            if log_us >= end_us:
                continue

            stream, event, timestamp = match.groups()
            timestamp = int(timestamp)

            if event == "DISCONNECTED":

                if timestamp <= 0:
                    continue

                pending[stream] = min(
                    pending.get(stream, timestamp),
                    timestamp,
                )

            elif stream in pending:

                start = pending.pop(stream)

                add_gap(stream, start, timestamp)

            elif timestamp >= START_US:

                unpaired[stream] += 1

    for stream, start in pending.items():
        add_gap(stream, start, end_us)

    print("CAPTURE RECONNECT DIAGNOSTICS")
    print("START:", utc(START_US))
    print("END:", utc(end_us))

    duration = (end_us - START_US) / S

    print("INTERVAL HOURS:", duration / 3600)

    all_gaps = []

    for stream in STREAMS:

        intervals = merge_intervals(gaps[stream])

        seconds = sum(
            (end - start) / S
            for start, end in intervals
        )

        all_gaps.extend(intervals)

        print("\nSTREAM:", stream)
        print("GAP INTERVALS:", len(intervals))
        print("GAP SECONDS:", round(seconds, 3))

        print(
            "UNPAIRED FIRST MESSAGES:",
            unpaired[stream],
        )

        print(
            "OPEN DISCONNECT:",
            stream in pending,
        )

    combined = merge_intervals(all_gaps)

    total_gap_seconds = sum(
        (end - start) / S
        for start, end in combined
    )

    previous = START_US
    longest = 0

    for start, end in combined:

        longest = max(longest, start - previous)
        previous = end

    longest = max(
        longest,
        end_us - previous,
    )

    print("\nCOMBINED FOUR-STREAM DIAGNOSTICS")

    print("UNION GAP COUNT:", len(combined))

    print(
        "UNION GAP HOURS:",
        round(total_gap_seconds / 3600, 6),
    )

    print(
        "HOURS OUTSIDE LOGGED GAPS:",
        round(
            (duration - total_gap_seconds) / 3600,
            6,
        ),
    )

    print(
        "LONGEST INTERVAL WITHOUT LOGGED GAP HOURS:",
        round(longest / S / 3600, 6),
    )

    print("\nLARGEST LOGGED GAPS:")

    largest = sorted(
        combined,
        key=lambda interval: interval[1] - interval[0],
        reverse=True,
    )[:10]

    for start, end in largest:

        print(
            utc(start),
            "->",
            utc(end),
            "| seconds:",
            round((end - start) / S, 3),
        )

    print(
        "\nLIMITATION: These are logged reconnect intervals."
        "\nUnlogged interruptions may not be represented."
        "\nThis report does not prove continuous capture."
    )


if __name__ == "__main__":
    main()

