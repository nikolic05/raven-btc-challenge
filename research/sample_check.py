
import json
from pathlib import Path
from unittest.mock import patch

from research import data_access
from research.book_grid import build_book_grid
from research.trade_grid import build_trade_grid


def main():

    root = Path("data/sample")

    manifest = json.loads(
        (root / "manifest.json").read_text()
    )

    start_us = manifest["start_us"]
    end_us = manifest["end_us_exclusive"]

    assert start_us == data_access.START_US

    with patch.object(data_access, "DATA_DIR", root):

        for stream in manifest["streams"]:

            tables = list(
                data_access.iter_development_tables(
                    stream["venue"],
                    stream["stream"],
                    end_us=end_us,
                )
            )

            count = sum(
                table.num_rows for table in tables
            )

            assert count == stream["records"]

            print(
                stream["venue"],
                stream["stream"],
                "RECORDS:", count,
                "PASS",
            )

        for venue in ("binance_spot", "binance_um"):

            book = build_book_grid(venue, end_us)
            trade = build_trade_grid(venue, end_us)

            print(
                venue,
                "VALID BOOK SECONDS:",
                int(book["valid"].sum()),
            )

            print(
                venue,
                "VALID TRADE SECONDS:",
                int(trade["valid"].sum()),
            )

            assert len(book["ts_local"]) == 60
            assert len(trade["ts_local"]) == 60

            assert book["valid"].any()
            assert trade["valid"].any()

    print("\nSAMPLE PIPELINE: PASS")


if __name__ == "__main__":
    main()

