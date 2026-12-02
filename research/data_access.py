
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"

COLLECTION_START = datetime(
    2026, 12, 1, 17, 15, tzinfo=timezone.utc
)

HOLDOUT_START = datetime(
    2026, 12, 5, 17, 15, tzinfo=timezone.utc
)

COLLECTION_END = datetime(
    2026, 12, 6, 17, 15, tzinfo=timezone.utc
)

START_US = int(COLLECTION_START.timestamp()) * 1_000_000
HOLDOUT_US = int(HOLDOUT_START.timestamp()) * 1_000_000
END_US = int(COLLECTION_END.timestamp()) * 1_000_000


def iter_development_tables(
    venue,
    stream,
    columns=None,
    end_us=HOLDOUT_US,
):
    if not START_US < end_us <= HOLDOUT_US:
        raise ValueError(
            "Requested interval exceeds development boundaries"
        )

    folder = DATA_DIR / venue / "BTCUSDT" / stream

    files = sorted(folder.rglob("*.parquet"))

    for file in files:

        file_start_us = int(file.name.split("-")[1])

        if file_start_us >= end_us:
            continue

        table = pq.read_table(
            file,
            columns=columns,
            filters=[
                ("ts_local", ">=", START_US),
                ("ts_local", "<", end_us),
            ],
        )

        if table.num_rows > 0:
            yield table

