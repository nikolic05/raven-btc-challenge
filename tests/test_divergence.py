import unittest

import numpy as np

from research.divergence import (
    build_divergence_features,
)


class TestDivergence(unittest.TestCase):

    def test_signal_direction(self):

        mid = np.array([
            100, 99, 100, 101, 100, 99, 100
        ], dtype=float)

        delta = np.array([
            np.nan, 5, -5, 5, -5, -1, 1
        ])

        zscore = np.array([
            np.nan, 3, -4, 3, -3, 2.5, -2.5
        ])

        invalid = np.zeros(len(mid), dtype=bool)

        result = build_divergence_features(
            mid,
            invalid,
            delta,
            zscore,
            window=1,
        )

        np.testing.assert_allclose(
            result["divergence_score"],
            [np.nan, -3, 4, 0, 0, 0, 0],
        )

        self.assertTrue(
            result["trapped_buyers"][1]
        )

        self.assertTrue(
            result["trapped_sellers"][2]
        )


    def test_gap_invalidates_momentum(self):

        mid = np.arange(100, 106, dtype=float)

        invalid = np.zeros(6, dtype=bool)
        invalid[2] = True

        result = build_divergence_features(
            mid,
            invalid,
            np.full(6, -3.0),
            np.full(6, -3.0),
            window=2,
        )

        self.assertTrue(
            np.isnan(
                result["divergence_score"][:5]
            ).all()
        )

        self.assertEqual(
            result["divergence_score"][5], 3.0
        )


    def test_future_data_does_not_change_features(self):

        mid = np.array([
            100, 99, 98, 101, 102, 103
        ], dtype=float)

        invalid = np.zeros(6, dtype=bool)

        delta = np.full(6, 5.0)
        zscore = np.full(6, 3.0)

        original = build_divergence_features(
            mid,
            invalid,
            delta,
            zscore,
            window=2,
        )

        changed_mid = mid.copy()
        changed_mid[4:] = 500

        changed_delta = delta.copy()
        changed_delta[4:] = -100

        changed_zscore = zscore.copy()
        changed_zscore[4:] = -10

        modified = build_divergence_features(
            changed_mid,
            invalid,
            changed_delta,
            changed_zscore,
            window=2,
        )

        for name in original:

            np.testing.assert_allclose(
                original[name][:4],
                modified[name][:4],
                equal_nan=True,
            )


if __name__ == "__main__":
    unittest.main()

