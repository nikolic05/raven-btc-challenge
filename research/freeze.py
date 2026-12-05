
import json
import time
from pathlib import Path

import numpy as np

from research.data_access import (
    START_US,
    HOLDOUT_US,
    END_US,
)

from research.dataset import (
    build_development_dataset,
    MODEL_FEATURES,
    common_valid_rows,
)

from research.modeling import make_ridge
from research.evaluation import THRESHOLDS
from research.delta_features import HISTORY_LENGTH
from research.divergence import Z_THRESHOLD


S = 1_000_000

ALPHA = 1.0

OUTPUT = Path("results/frozen_models.json")


def main():

    if time.time_ns() // 1000 < HOLDOUT_US + 120 * S:
        raise RuntimeError(
            "Development collection is not finished"
        )

    if OUTPUT.exists():
        raise RuntimeError(
            "Frozen models already exist"
        )

    print("Building final development dataset...", flush=True)

    frame = build_development_dataset(HOLDOUT_US)

    grid = frame["ts_local"].to_numpy()

    if (
        grid[0] != START_US
        or grid[-1] != HOLDOUT_US - S
    ):
        raise ValueError("Unexpected development grid")

    frozen = {
        "collection_start_us": START_US,
        "holdout_start_us": HOLDOUT_US,
        "collection_end_us": END_US,
        "primary_model": "M1",
        "alpha": ALPHA,
        "history_length": HISTORY_LENGTH,
        "z_threshold": Z_THRESHOLD,
        "directional_thresholds": THRESHOLDS,
        "models": {},
    }

    for horizon in (5, 30):

        common = common_valid_rows(
            frame, horizon
        )

        train_mask = (
            common
            & (grid + horizon * S < HOLDOUT_US)
        )

        if not train_mask.any():
            raise ValueError("Empty training sample")

        y = frame[f"y{horizon}"].to_numpy()
        y_train = y[train_mask]

        frozen["models"][str(horizon)] = {}

        for name in ("M1", "M2", "M3"):

            columns = MODEL_FEATURES[name]

            X = frame[columns].to_numpy(
                dtype=float
            )

            X_train = X[train_mask]

            model = make_ridge(alpha=ALPHA)

            model.fit(X_train, y_train)

            scaler = model.named_steps["scaler"]
            ridge = model.named_steps["ridge"]

            params = {
                "features": columns,
                "train_n": int(train_mask.sum()),
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
                "coef": ridge.coef_.tolist(),
                "intercept": float(ridge.intercept_),
            }

            # Verify that saved parameters reproduce
            # sklearn predictions.

            sample = X_train[:100]

            reconstructed = (
                (sample - scaler.mean_)
                / scaler.scale_
            ) @ ridge.coef_ + ridge.intercept_

            np.testing.assert_allclose(
                reconstructed,
                model.predict(sample),
                rtol=1e-9,
                atol=1e-9,
            )

            frozen["models"][str(horizon)][name] = params

            print(
                f"FROZEN: {name} | "
                f"Horizon={horizon}s | "
                f"Training samples={train_mask.sum()}",
                flush=True,
            )

    OUTPUT.parent.mkdir(
        parents=True, exist_ok=True
    )

    with OUTPUT.open("x") as file:

        json.dump(
            frozen,
            file,
            indent=2,
            allow_nan=False,
        )

    print("\nFrozen models saved:", OUTPUT)


if __name__ == "__main__":
    main()

