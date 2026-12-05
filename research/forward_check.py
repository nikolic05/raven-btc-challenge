
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from research.dataset import (
    build_development_dataset,
    MODEL_FEATURES,
    common_valid_rows,
)
from research.modeling import make_ridge
from research.evaluation import evaluate_predictions
from research.signal_analysis import analyze_signals


S = 1_000_000

SPLIT_US = int(datetime(
    2026, 12, 2, 23, 0,
    tzinfo=timezone.utc,
).timestamp()) * S

END_US = int(datetime(
    2026, 12, 3, 19, 0,
    tzinfo=timezone.utc,
).timestamp()) * S


def main():

    print("Building extended dataset...", flush=True)

    frame = build_development_dataset(END_US)

    print("DATASET:", frame.shape, flush=True)

    grid = frame["ts_local"].to_numpy()

    metrics = []
    predictions = []

    for horizon in (5, 30):

        y = frame[f"y{horizon}"].to_numpy()

        common = common_valid_rows(
            frame, horizon
        )

        train_mask = (
            common
            & (grid + horizon * S < SPLIT_US)
        )

        test_mask = (
            common
            & (grid >= SPLIT_US)
            & (grid + horizon * S < END_US)
        )

        if not train_mask.any() or not test_mask.any():
            raise ValueError("Empty train or test sample")

        assert (
            grid[train_mask].max() + horizon * S
            < grid[test_mask].min()
        )

        print(
            f"\nHorizon: {horizon}s",
            f"Train: {train_mask.sum()}",
            f"Test: {test_mask.sum()}",
            flush=True,
        )

        for name in ("M0", "M1", "M2", "M3"):

            if name == "M0":

                yhat = np.zeros(test_mask.sum())

            else:

                X = frame[
                    MODEL_FEATURES[name]
                ].to_numpy(dtype=float)

                model = make_ridge(alpha=1.0)

                model.fit(
                    X[train_mask],
                    y[train_mask],
                )

                yhat = model.predict(X[test_mask])

            result = evaluate_predictions(
                y[test_mask],
                yhat,
                horizon,
            )

            metrics.append({
                "horizon": horizon,
                "model": name,
                "train_n": int(train_mask.sum()),
                **result,
            })

            predictions.append(pd.DataFrame({
                "ts_local": grid[test_mask],
                "horizon": horizon,
                "model": name,
                "fold": 1,
                "y": y[test_mask],
                "yhat": yhat,
            }))

    metrics = pd.DataFrame(metrics)

    predictions = pd.concat(
        predictions, ignore_index=True
    )

    signals = analyze_signals(
        frame, predictions
    )

    print("\nFORWARD EVALUATION:")

    print(metrics[[
        "horizon", "model", "train_n", "n",
        "r2_zero", "ic", "rmse_bps", "da_main",
    ]].to_string(index=False))

    print("\nFORWARD CONDITIONAL SIGNALS:")

    print(signals.loc[
        signals["fold"] == "ALL"
    ].to_string(index=False))

    Path("results").mkdir(exist_ok=True)

    metrics.to_csv(
        "results/development_forward.csv",
        index=False,
    )

    signals.to_csv(
        "results/development_forward_signals.csv",
        index=False,
    )


if __name__ == "__main__":
    main()

