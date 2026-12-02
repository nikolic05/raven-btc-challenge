
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa

from research import book_grid as bg
from research.gaps import detect_gaps, gap_mask
from research.targets import make_targets


S = 1_000_000


class TestGaps(unittest.TestCase):

    def test_gap_across_batches(self):

        batches = [
            np.array([0, 1, 2]) * S,
            np.array([10, 11]) * S,
        ]

        gaps = detect_gaps(
            batches, 0, 12 * S, 5 * S
        )

        self.assertEqual(gaps, [(2 * S, 10 * S)])

        grid = np.arange(12) * S
        mask = gap_mask(grid, gaps)

        self.assertEqual(
            np.flatnonzero(mask).tolist(),
            list(range(2, 11)),
        )

    def test_empty_stream(self):

        gaps = detect_gaps(
            [], 0, 10 * S, 5 * S
        )

        grid = np.arange(10) * S

        self.assertTrue(
            gap_mask(grid, gaps).all()
        )


class TestBookGrid(unittest.TestCase):

    def test_no_future_quotes_and_stale_price(self):

        start = bg.START_US

        def table(offsets, prices):

            n = len(offsets)

            return pa.table({
                "ts_local": [
                    start + x for x in offsets
                ],
                "bid_px": prices,
                "ask_px": [p + 2 for p in prices],
                "bid_qty": [1.0] * n,
                "ask_qty": [1.0] * n,
            })

        batches = [
            table([200_000, 800_000], [100.0, 101.0]),
            table([S, S + 1], [102.0, 103.0]),
        ]

        with patch.object(
            bg,
            "iter_development_tables",
            return_value=iter(batches),
        ):

            data = bg.build_book_grid(
                "binance_spot",
                start + 8 * S,
            )

        self.assertTrue(np.isnan(data["mid"][0]))

        self.assertEqual(data["mid"][1], 103.0)
        self.assertEqual(data["mid"][2], 104.0)

        self.assertTrue(data["valid"][6])
        self.assertFalse(data["valid"][7])

        self.assertFalse(
            np.any(
                data["quote_ts"] > data["ts_local"]
            )
        )


class TestTargets(unittest.TestCase):

    def test_exact_horizons(self):

        grid = np.arange(40) * S

        mid = 100 * np.exp(
            np.arange(40) * 0.0001
        )

        invalid = np.zeros(40, dtype=bool)

        targets = make_targets(
            grid, mid, invalid
        )

        np.testing.assert_allclose(
            targets["y5"][:-5], 5.0
        )

        np.testing.assert_allclose(
            targets["y30"][:-30], 30.0
        )

        self.assertTrue(
            np.isnan(targets["y5"][-5:]).all()
        )

        self.assertTrue(
            np.isnan(targets["y30"][-30:]).all()
        )

    def test_target_crossing_gap(self):

        grid = np.arange(10) * S

        mid = 100 * np.exp(
            np.arange(10) * 0.0001
        )

        invalid = np.zeros(10, dtype=bool)
        invalid[3] = True

        y5 = make_targets(
            grid, mid, invalid
        )["y5"]

        self.assertTrue(
            np.isnan(y5[:4]).all()
        )

        self.assertAlmostEqual(y5[4], 5.0)

    def test_reject_irregular_grid(self):

        with self.assertRaises(ValueError):

            make_targets(
                [0, S, 3 * S],
                [100, 101, 102],
                [False, False, False],
            )


if __name__ == "__main__":
    unittest.main()

