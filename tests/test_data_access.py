
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from research import data_access as da


class TestDataAccess(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

        self.root = Path(self.tmp.name)

        patcher = patch.object(
            da, "DATA_DIR", self.root
        )

        patcher.start()
        self.addCleanup(patcher.stop)

        self.folder = (
            self.root / "binance_spot"
            / "BTCUSDT" / "bookTicker"
        )

        self.folder.mkdir(parents=True)


    def write_records(self, timestamps):
        path = self.folder / (
            f"part-{timestamps[0]}-test.parquet"
        )

        table = pa.table({
            "ts_local": timestamps,
            "bid_px": [60000.0] * len(timestamps),
        })

        pq.write_table(table, path)

        return path


    def read_timestamps(self, **kwargs):
        timestamps = []

        for table in da.iter_development_tables(
            "binance_spot",
            "bookTicker",
            columns=["ts_local"],
            **kwargs,
        ):
            timestamps.extend(
                table["ts_local"].to_pylist()
            )

        return timestamps


    def test_collection_start_boundary(self):
        self.write_records([
            da.START_US - 1,
            da.START_US,
            da.START_US + 1,
        ])

        result = self.read_timestamps()

        self.assertEqual(result, [
            da.START_US,
            da.START_US + 1,
        ])


    def test_holdout_boundary(self):
        self.write_records([
            da.HOLDOUT_US - 1,
            da.HOLDOUT_US,
            da.HOLDOUT_US + 1,
        ])

        result = self.read_timestamps()

        self.assertEqual(result, [
            da.HOLDOUT_US - 1,
        ])


    def test_reject_holdout_request(self):
        with self.assertRaises(ValueError):
            self.read_timestamps(
                end_us=da.HOLDOUT_US + 1
            )


    def test_skip_holdout_only_file(self):
        self.write_records([
            da.HOLDOUT_US,
            da.HOLDOUT_US + 1,
        ])

        with patch.object(
            da.pq, "read_table"
        ) as read_table:

            result = self.read_timestamps()

            self.assertEqual(result, [])

            read_table.assert_not_called()


if __name__ == "__main__":
    unittest.main()

