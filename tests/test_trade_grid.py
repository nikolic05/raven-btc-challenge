
import unittest

from unittest.mock import patch

import numpy as np
import pyarrow as pa

from research import trade_grid as tg


S = 1_000_000


def trade_table(offsets, ids, quantities, makers):

    return pa.table({
        "ts_local": [
            tg.START_US + x for x in offsets
        ],
        "agg_id": ids,
        "qty": quantities,
        "is_buyer_maker": makers,
    })


class TestTradeGrid(unittest.TestCase):

    def test_aggregation_and_information_boundary(self):

        batches = [
            trade_table(
                [200_000, S],
                [1, 2],
                [2.0, 0.5],
                [False, True],
            ),
            trade_table(
                [S, S + 1, 3 * S + 1],
                [2, 3, 4],
                [0.5, 1.5, 7.0],
                [True, False, False],
            ),
        ]

        with (
            patch.object(
                tg,
                "iter_development_tables",
                return_value=iter(batches),
            ),
            patch.object(
                tg,
                "find_stream_gaps",
                return_value=[],
            ),
        ):

            data = tg.build_trade_grid(
                "binance_spot",
                tg.START_US + 4 * S,
            )

        np.testing.assert_allclose(
            data["buy_volume"],
            [np.nan, 2.0, 1.5, 0.0],
        )

        np.testing.assert_allclose(
            data["sell_volume"],
            [np.nan, 0.5, 0.0, 0.0],
        )

        np.testing.assert_allclose(
            data["delta"],
            [np.nan, 1.5, 1.5, 0.0],
        )

        self.assertEqual(
            data["duplicates_removed"], 1
        )

        self.assertEqual(
            data["agg_trade_count"][1], 2
        )


    def test_gap_is_not_zero_volume(self):

        batches = [
            trade_table(
                [S],
                [1],
                [2.0],
                [False],
            ),
        ]

        gaps = [
            (
                tg.START_US + 2 * S,
                tg.START_US + 4 * S,
            ),
        ]

        with (
            patch.object(
                tg,
                "iter_development_tables",
                return_value=iter(batches),
            ),
            patch.object(
                tg,
                "find_stream_gaps",
                return_value=gaps,
            ),
        ):

            data = tg.build_trade_grid(
                "binance_spot",
                tg.START_US + 6 * S,
            )

        self.assertTrue(
            np.isnan(data["delta"][2:5]).all()
        )

        self.assertEqual(
            data["delta"][5], 0.0
        )


if __name__ == "__main__":
    unittest.main()

