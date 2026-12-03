
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from research.data_access import START_US, HOLDOUT_US

from research.dataset import (
    MODEL_FEATURES,
    common_valid_rows,
)

from research.validation import expanding_splits
from research.evaluation import evaluate_predictions


def make_ridge(alpha=1.0):

    return Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=alpha)),
    ])


def run_validation(
    frame,
    model_names=("M0", "M1"),
    alpha=1.0,
):

    grid = frame["ts_local"].to_numpy()

    if (
        len(grid) == 0
        or grid[0] < START_US
        or grid[-1] >= HOLDOUT_US
    ):
        raise ValueError("Outside development boundaries")

    for name in model_names:

        if name != "M0" and name not in MODEL_FEATURES:
            raise ValueError(f"Unknown model: {name}")

    metrics = []
    predictions = []

    for horizon in (5, 30):

        y = frame[f"y{horizon}"].to_numpy()

        common = common_valid_rows(
            frame, horizon
        )

        for fold, train_idx, val_idx in expanding_splits(
            grid, horizon
        ):

            # Identical valid samples for all models

            train_idx = train_idx[common[train_idx]]
            val_idx = val_idx[common[val_idx]]

            if len(train_idx) == 0 or len(val_idx) == 0:
                raise ValueError(
                    f"Empty sample in fold {fold}"
                )

            y_train = y[train_idx]
            y_val = y[val_idx]

            for name in model_names:

                if name == "M0":

                    yhat = np.zeros(len(val_idx))

                else:

                    columns = MODEL_FEATURES[name]

                    X = frame[columns].to_numpy(
                        dtype=float
                    )

                    X_train = X[train_idx]
                    X_val = X[val_idx]

                    model = make_ridge(alpha)

                    # Both scaler and ridge fit on training only

                    model.fit(X_train, y_train)

                    yhat = model.predict(X_val)

                result = evaluate_predictions(
                    y_val, yhat, horizon
                )

                metrics.append({
                    "horizon": horizon,
                    "model": name,
                    "fold": fold,
                    "train_n": len(train_idx),
                    **result,
                })

                predictions.append(pd.DataFrame({
                    "ts_local": grid[val_idx],
                    "horizon": horizon,
                    "model": name,
                    "fold": fold,
                    "y": y_val,
                    "yhat": yhat,
                }))

    predictions = pd.concat(
        predictions, ignore_index=True
    )

    # Pooled out-of-sample evaluation

    for (horizon, name), group in predictions.groupby(
        ["horizon", "model"],
        sort=False,
    ):

        result = evaluate_predictions(
            group["y"].to_numpy(),
            group["yhat"].to_numpy(),
            int(horizon),
        )

        metrics.append({
            "horizon": horizon,
            "model": name,
            "fold": "ALL",
            "train_n": np.nan,
            **result,
        })

    return pd.DataFrame(metrics), predictions

