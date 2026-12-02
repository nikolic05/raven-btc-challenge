
import unittest

import numpy as np

from research.delta_features import build_delta_features


class TestDeltaFeatures(unittest.TestCase):

    def test_rolling_delta_and_historical_reference(self):

        delta = np.array([
            1, 2, 3, 4, 5, 6, 7
        ], dtype=float)

        result = build_delta_features(
            delta,
            np.abs(delta),
            window=2,
            history=3,
        )

        np.testing.assert_allclose(
            result["delta"],
            [np.nan, 3, 5, 7, 9, 11, 13],
        )

        self.assertTrue(
            np.isnan(result["delta_zscore"][4])
        )

        # At t=5:
        # Current delta = 5 + 6 = 11
        # Reference deltas = [3, 5, 7]

        self.assertAlmostEqual(
            result["historical_mean"][5], 5.0
        )

        self.assertAlmostEqual(
            result["historical_median"][5], 5.0
        )

        self.assertAlmostEqual(
            result["delta_zscore"][5],
            6.0 / np.sqrt(8.0 / 3.0),
        )

        # Changing a future observation must not
        # alter earlier features.

        changed = delta.copy()
        changed[6] = 100

        modified = build_delta_features(
            changed,
            np.abs(changed),
            window=2,
            history=3,
        )

        for name in result:

            np.testing.assert_allclose(
                result[name][:6],
                modified[name][:6],
                equal_nan=True,
            )


    def test_gap_invalidates_windows(self):

        delta = np.array([
            1, 2, np.nan, 4, 5,
            6, 7, 8, 9
        ])

        result = build_delta_features(
            delta,
            np.abs(delta),
            window=2,
            history=2,
        )

        self.assertTrue(
            np.isnan(result["delta"][2:4]).all()
        )

        self.assertTrue(
            np.isnan(result["delta_zscore"][:7]).all()
        )

        self.assertAlmostEqual(
            result["delta_zscore"][7], 5.0
        )


    def test_constant_history(self):

        delta = np.zeros(20)

        result = build_delta_features(
            delta,
            delta,
            window=2,
            history=3,
        )

        self.assertEqual(
            result["relative_delta"][10], 0
        )

        self.assertTrue(
            np.isnan(result["delta_zscore"]).all()
        )


if __name__ == "__main__":
    unittest.main()

