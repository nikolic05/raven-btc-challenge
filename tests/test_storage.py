
import json
import unittest
import tempfile

from pathlib import Path
from datetime import datetime, timezone
from unittest.mock import patch

import pyarrow.parquet as pq

from collector import collect


def book_message():
    return {
        "s": "BTCUSDT",
        "u": 100,
        "b": "60000.00",
        "B": "2.5",
        "a": "60000.01",
        "A": "1.5",
    }


def trade_message():
    return {
        "s": "BTCUSDT",
        "a": 200,
        "E": 1796145236417,
        "T": 1796145236416,
        "p": "60000.01",
        "q": "0.25",
        "f": 300,
        "l": 302,
        "m": False,
    }


class TestParsing(unittest.TestCase):

    def test_spot_book_without_exchange_timestamp(self):
        row = collect.parse_message(
            json.dumps(book_message()),
            1796145236496367,
            "binance_spot",
            "bookTicker",
        )

        self.assertIsNone(row["ts_exchange"])
        self.assertIsNone(row["ts_transaction"])

        self.assertEqual(
            row["ts_local"], 1796145236496367
        )

        self.assertEqual(row["bid_px"], 60000.0)
        self.assertEqual(row["bid_qty"], 2.5)
        self.assertEqual(row["ask_px"], 60000.01)
        self.assertEqual(row["ask_qty"], 1.5)


    def test_trade_parsing(self):
        row = collect.parse_message(
            json.dumps(trade_message()),
            1796145236496367,
            "binance_spot",
            "aggTrade",
        )

        self.assertEqual(
            row["ts_exchange"], 1796145236417000
        )

        self.assertEqual(
            row["ts_transaction"], 1796145236416000
        )

        self.assertEqual(row["qty"], 0.25)
        self.assertIs(row["is_buyer_maker"], False)
        self.assertEqual(row["agg_id"], 200)


    def test_invalid_maker_flag(self):
        message = trade_message()
        message["m"] = "false"

        with self.assertRaises(ValueError):
            collect.parse_message(
                json.dumps(message),
                1796145236496367,
                "binance_spot",
                "aggTrade",
            )


class TestStorage(unittest.TestCase):

    def test_parquet_hour_partitioning(self):

        dt = datetime(
            2026, 12, 1, 23, 59, 59,
            tzinfo=timezone.utc,
        )

        ts = int(dt.timestamp()) * 1_000_000

        first = collect.parse_message(
            json.dumps(book_message()),
            ts,
            "binance_spot",
            "bookTicker",
        )

        second = first.copy()
        second["update_id"] = 101
        second["ts_local"] = ts + 1_000_000

        with tempfile.TemporaryDirectory() as tmp:

            root = Path(tmp)

            with patch.object(
                collect, "DATA_DIR", root
            ):
                collect.write_batch({
                    "spot_book": [first, second]
                })

            base = (
                root / "binance_spot"
                / "BTCUSDT" / "bookTicker"
            )

            files1 = list(
                (base / "2026-12-01" / "23")
                .glob("*.parquet")
            )

            files2 = list(
                (base / "2026-12-02" / "00")
                .glob("*.parquet")
            )

            self.assertEqual(len(files1), 1)
            self.assertEqual(len(files2), 1)

            table1 = pq.ParquetFile(files1[0]).read()
            table2 = pq.ParquetFile(files2[0]).read()

            self.assertEqual(
                table1.to_pylist(), [first]
            )

            self.assertEqual(
                table2.to_pylist(), [second]
            )

            self.assertTrue(
                table1.schema.equals(
                    collect.BOOK_SCHEMA
                )
            )

            self.assertEqual(
                list(root.rglob("*.tmp")), []
            )


if __name__ == "__main__":
    unittest.main()

