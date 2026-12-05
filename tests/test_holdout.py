
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from research import holdout as ho


class TestHoldout(unittest.TestCase):

    def test_frozen_prediction(self):

        frame = pd.DataFrame({
            "x": [2.0, 4.0]
        })

        params = {
            "features": ["x"],
            "mean": [2.0],
            "scale": [2.0],
            "coef": [3.0],
            "intercept": 1.0,
        }

        predictions = ho.predict_frozen(
            frame, params
        )

        np.testing.assert_allclose(
            predictions, [1.0, 4.0]
        )


    def test_warmup_and_end_excluded(self):

        grid = (
            ho.HOLDOUT_US
            + np.arange(-2, 12) * ho.S
        )

        frame = pd.DataFrame({
            name: np.ones(len(grid))
            for name in ho.MODEL_FEATURES["M3"]
        })

        frame["ts_local"] = grid
        frame["y5"] = 1.0

        mask = ho.select_final_rows(
            frame,
            horizon=5,
            start_us=ho.HOLDOUT_US,
            end_us=ho.HOLDOUT_US + 12 * ho.S,
        )

        np.testing.assert_array_equal(
            grid[mask],
            ho.HOLDOUT_US + np.arange(7) * ho.S,
        )


    def test_reader_locked(self):

        with tempfile.TemporaryDirectory() as tmp:

            marker = Path(tmp) / "attempt.json"

            with patch.object(ho, "ATTEMPT", marker):

                with self.assertRaises(RuntimeError):

                    list(ho.iter_final_tables(
                        "binance_spot",
                        "bookTicker",
                    ))


    def test_repeated_attempt_rejected(self):

        with tempfile.TemporaryDirectory() as tmp:

            marker = Path(tmp) / "attempt.json"

            ho.reserve_attempt(
                marker, {"attempt": 1}
            )

            with self.assertRaises(FileExistsError):

                ho.reserve_attempt(
                    marker, {"attempt": 2}
                )


if __name__ == "__main__":
    unittest.main()

