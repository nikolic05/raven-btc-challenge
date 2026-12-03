
import unittest

import numpy as np

from research.dataset import (
    assemble_dataset,
    MODEL_FEATURES,
    common_valid_rows,
)


def synthetic_market(n, offset=0):

    x = np.arange(n)

    mid = 100.0 + offset + x * 0.01

    book = {
        "ts_local": x * 1_000_000,
        "mid": mid,
        "bid_px": mid - 0.5,
        "ask_px": mid + 0.5,
        "bid_qty": np.full(n, 3.0),
        "ask_qty": np.full(n, 1.0),
        "valid": np.ones(n, dtype=bool),
    }

    delta = ((x % 13) - 6) / 10

    trades = {
        "ts_local": book["ts_local"].copy(),
        "delta": delta,
        "total_volume": np.abs(delta) + 1,
    }

    return book, trades


def synthetic_inputs(n=1100):

    spot_book, spot_trades = synthetic_market(n)

    perp_book, perp_trades = synthetic_market(
        n, offset=2
    )

    books = {
        "spot": spot_book,
        "perp": perp_book,
    }

    trades = {
        "spot": spot_trades,
        "perp": perp_trades,
    }

    masks = {
        "spot": np.zeros(n, dtype=bool),
        "perp": np.zeros(n, dtype=bool),
    }

    return books, trades, masks


class TestDataset(unittest.TestCase):

    def test_feature_groups_and_formulas(self):

        books, trades, masks = synthetic_inputs()

        frame = assemble_dataset(
            books, trades, masks
        )

        self.assertEqual(len(frame), 1100)

        self.assertEqual(len(MODEL_FEATURES["M1"]), 25)
        self.assertEqual(len(MODEL_FEATURES["M2"]), 29)
        self.assertEqual(len(MODEL_FEATURES["M3"]), 33)

        self.assertEqual(len(frame.columns), 36)

        self.assertAlmostEqual(
            frame["spot_queue_imbalance"].iloc[0],
            0.5,
        )

        self.assertAlmostEqual(
            frame["spot_spread_bps"].iloc[0],
            100.0,
        )

        self.assertAlmostEqual(
            frame["spot_weighted_mid_dev_bps"].iloc[0],
            25.0,
        )

        self.assertAlmostEqual(
            frame["basis_bps"].iloc[0],
            10_000 * np.log(102 / 100),
        )

        self.assertAlmostEqual(
            frame["y5"].iloc[0],
            10_000 * np.log(100.05 / 100),
        )

        self.assertTrue(
            frame["y30"].iloc[-30:].isna().all()
        )

        self.assertNotIn("y5", MODEL_FEATURES["M3"])
        self.assertNotIn("y30", MODEL_FEATURES["M3"])

        valid = common_valid_rows(frame, 5)

        self.assertTrue(valid.any())
        self.assertFalse(valid[-5:].any())


    def test_future_data_does_not_change_features(self):

        books, trades, masks = synthetic_inputs()

        original = assemble_dataset(
            books, trades, masks
        )

        cutoff = 1070

        for column in ["mid", "bid_px", "ask_px"]:
            books["spot"][column][cutoff:] += 100

        trades["spot"]["delta"][cutoff:] = -50
        trades["spot"]["total_volume"][cutoff:] = 60

        modified = assemble_dataset(
            books, trades, masks
        )

        columns = MODEL_FEATURES["M3"]

        np.testing.assert_allclose(
            original[columns].iloc[:cutoff].to_numpy(),
            modified[columns].iloc[:cutoff].to_numpy(),
            equal_nan=True,
        )


    def test_missing_book_data(self):

        books, trades, masks = synthetic_inputs()

        masks["spot"][50] = True

        frame = assemble_dataset(
            books, trades, masks
        )

        self.assertTrue(
            np.isnan(
                frame["spot_spread_bps"].iloc[50]
            )
        )

        self.assertTrue(
            frame["spot_momentum_5s"]
            .iloc[50:56].isna().all()
        )

        self.assertTrue(
            frame["y5"].iloc[45:51].isna().all()
        )

        self.assertTrue(
            np.isfinite(frame["y5"].iloc[51])
        )


if __name__ == "__main__":
    unittest.main()

