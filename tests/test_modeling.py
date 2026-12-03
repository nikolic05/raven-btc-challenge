
import unittest

import numpy as np

from research.evaluation import evaluate_predictions
from research.validation import expanding_splits
from research.modeling import make_ridge


S = 1_000_000


class TestEvaluation(unittest.TestCase):

    def test_zero_benchmark(self):

        y = np.array([1.0, -2.0, 3.0, -4.0])

        result = evaluate_predictions(
            y,
            np.zeros(len(y)),
            horizon=5,
        )

        self.assertAlmostEqual(
            result["r2_zero"], 0.0
        )

        self.assertTrue(
            np.isnan(result["ic"])
        )

        self.assertEqual(
            result["da_main"], 0.0
        )


    def test_known_metrics(self):

        y = np.array([1.0, -2.0, 3.0, -4.0])
        yhat = np.array([0.0, -1.0, -1.0, -4.0])

        result = evaluate_predictions(
            y, yhat, horizon=5
        )

        self.assertAlmostEqual(
            result["r2_zero"], 0.4
        )

        self.assertAlmostEqual(
            result["rmse_bps"], np.sqrt(4.5)
        )

        self.assertAlmostEqual(
            result["da_main"], 2 / 3
        )

        self.assertEqual(
            result["n_main"], 3
        )


    def test_perfect_predictions(self):

        y = np.array([1.0, -2.0, 3.0, -4.0])

        result = evaluate_predictions(
            y, y, horizon=5
        )

        self.assertAlmostEqual(
            result["r2_zero"], 1.0
        )

        self.assertAlmostEqual(
            result["ic"], 1.0
        )

        self.assertEqual(
            result["rmse_bps"], 0.0
        )


class TestValidation(unittest.TestCase):

    def test_purged_chronological_splits(self):

        grid = np.arange(360) * S

        for horizon in (5, 30):

            folds = list(
                expanding_splits(grid, horizon)
            )

            self.assertEqual(len(folds), 3)

            previous_val = np.array([], dtype=int)

            for fold, train, val in folds:

                self.assertLess(
                    grid[train[-1]] + horizon * S,
                    grid[val[0]],
                )

                self.assertFalse(
                    np.intersect1d(
                        previous_val, val
                    ).size
                )

                self.assertLess(
                    val[-1] + horizon,
                    len(grid),
                )

                previous_val = val


    def test_reject_irregular_grid(self):

        with self.assertRaises(ValueError):

            list(expanding_splits(
                [0, S, 3 * S],
                horizon=5,
            ))


class TestRidge(unittest.TestCase):

    def test_scaler_fitted_only_on_training(self):

        X_train = np.array([
            [1.0, 10.0],
            [2.0, 20.0],
            [3.0, 30.0],
        ])

        y_train = np.array([1.0, 2.0, 3.0])

        X_val = np.array([
            [100.0, 1000.0]
        ])

        model = make_ridge()

        model.fit(X_train, y_train)

        model.predict(X_val)

        np.testing.assert_allclose(
            model.named_steps["scaler"].mean_,
            [2.0, 20.0],
        )


if __name__ == "__main__":
    unittest.main()

