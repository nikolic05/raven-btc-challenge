
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from research.data_access import (
    DATA_DIR,
    START_US,
    HOLDOUT_US,
    END_US,
)
from research.book_grid import build_book_grid
from research.trade_grid import build_trade_grid
from research.gaps import find_stream_gaps, gap_mask

from research.dataset import (
    VENUES,
    MODEL_FEATURES,
    assemble_dataset,
    common_valid_rows,
)
from research.evaluation import (
    evaluate_predictions,
    THRESHOLDS,
)
from research.delta_features import HISTORY_LENGTH
from research.divergence import Z_THRESHOLD


S = 1_000_000
HOUR_US = 3600 * S

WARMUP_US = HOLDOUT_US - 1200 * S

RESULTS = Path("results")

FROZEN = RESULTS / "frozen_models.json"
ATTEMPT = RESULTS / "holdout_attempt.json"

METRICS = RESULTS / "holdout_metrics.csv"
PREDICTIONS = RESULTS / "holdout_predictions.parquet"


# 1. Controlled access to final data

def iter_final_tables(
    venue,
    stream,
    columns=None,
    end_us=END_US,
):

    if not ATTEMPT.is_file():
        raise RuntimeError("Holdout access is locked")

    if time.time_ns() // 1000 < END_US + 120 * S:
        raise RuntimeError("Collection is not finished")

    if end_us != END_US:
        raise ValueError("Invalid final interval")

    if venue not in VENUES.values():
        raise ValueError("Invalid venue")

    if stream not in ("bookTicker", "aggTrade"):
        raise ValueError("Invalid stream")

    folder = DATA_DIR / venue / "BTCUSDT" / stream

    first_hour = (WARMUP_US // HOUR_US) * HOUR_US

    for hour in range(first_hour, END_US, HOUR_US):

        dt = datetime.fromtimestamp(
            hour // S, tz=timezone.utc
        )

        partition = (
            folder
            / dt.strftime("%Y-%m-%d")
            / dt.strftime("%H")
        )

        for path in sorted(partition.glob("*.parquet")):

            file_start = int(path.name.split("-")[1])

            if file_start >= END_US:
                continue

            table = pq.read_table(
                path,
                columns=columns,
                filters=[
                    ("ts_local", ">=", WARMUP_US),
                    ("ts_local", "<", END_US),
                ],
            )

            if table.num_rows:
                yield table


# 2. Reuse the existing feature pipeline

def build_final_dataset():

    books = {}
    trades = {}
    masks = {}

    for market, venue in VENUES.items():

        books[market] = build_book_grid(
            venue,
            END_US,
            start_us=WARMUP_US,
            reader=iter_final_tables,
        )

        trades[market] = build_trade_grid(
            venue,
            END_US,
            start_us=WARMUP_US,
            reader=iter_final_tables,
        )

        gaps = find_stream_gaps(
            venue,
            "bookTicker",
            END_US,
            start_us=WARMUP_US,
            reader=iter_final_tables,
        )

        masks[market] = gap_mask(
            books[market]["ts_local"],
            gaps,
        )

    return assemble_dataset(
        books, trades, masks
    )


# 3. Validate frozen model configuration

def validate_frozen(frozen):

    expected = {
        "collection_start_us": START_US,
        "holdout_start_us": HOLDOUT_US,
        "collection_end_us": END_US,
        "primary_model": "M1",
        "alpha": 1.0,
        "history_length": HISTORY_LENGTH,
        "z_threshold": Z_THRESHOLD,
        "directional_thresholds": {
            str(h): list(v)
            for h, v in THRESHOLDS.items()
        },
    }

    for key, value in expected.items():

        if frozen[key] != value:
            raise ValueError(
                f"Frozen configuration mismatch: {key}"
            )

    for horizon in (5, 30):

        for name in ("M1", "M2", "M3"):

            params = frozen["models"][str(horizon)][name]

            if params["features"] != MODEL_FEATURES[name]:
                raise ValueError("Feature order mismatch")

            n = len(params["features"])

            for key in ("mean", "scale", "coef"):

                values = np.asarray(
                    params[key], dtype=float
                )

                if values.shape != (n,):
                    raise ValueError("Invalid parameter shape")

                if not np.isfinite(values).all():
                    raise ValueError("Non-finite parameter")

            if np.any(np.asarray(params["scale"]) <= 0):
                raise ValueError("Invalid scaler")

            if not np.isfinite(params["intercept"]):
                raise ValueError("Invalid intercept")


# 4. Predict without training

def predict_frozen(frame, params):

    X = frame[params["features"]].to_numpy(
        dtype=float
    )

    mean = np.asarray(params["mean"])
    scale = np.asarray(params["scale"])
    coef = np.asarray(params["coef"])

    return (
        ((X - mean) / scale) @ coef
        + params["intercept"]
    )


def select_final_rows(
    frame,
    horizon,
    start_us=HOLDOUT_US,
    end_us=END_US,
):

    grid = frame["ts_local"].to_numpy()

    return (
        common_valid_rows(frame, horizon)
        & (grid >= start_us)
        & (grid + horizon * S < end_us)
    )


# 5. Final evaluation and session stability

def evaluate_final(frame, frozen):

    metrics = []
    predictions = []

    for horizon in (5, 30):

        valid = select_final_rows(frame, horizon)

        if not valid.any():
            raise ValueError("Empty holdout sample")

        sample = frame.loc[valid]

        grid = sample["ts_local"].to_numpy()

        y = sample[f"y{horizon}"].to_numpy()

        output = pd.DataFrame({
            "ts_local": grid,
            "horizon": horizon,
            "y": y,
        })

        sessions = (
            (grid - HOLDOUT_US)
            // (6 * HOUR_US)
        )

        subsets = [
            ("ALL", np.ones(len(y), dtype=bool))
        ]

        subsets.extend([
            (f"S{i + 1}", sessions == i)
            for i in range(4)
        ])

        for name in ("M0", "M1", "M2", "M3"):

            if name == "M0":

                yhat = np.zeros(len(y))

            else:

                params = frozen["models"][str(horizon)][name]

                yhat = predict_frozen(
                    sample, params
                )

            output[name] = yhat

            for session, mask in subsets:

                if mask.any():

                    result = evaluate_predictions(
                        y[mask],
                        yhat[mask],
                        horizon,
                    )

                else:
                    result = {"n": 0}

                metrics.append({
                    "horizon": horizon,
                    "model": name,
                    "session": session,
                    **result,
                })

        predictions.append(output)

    return (
        pd.DataFrame(metrics),
        pd.concat(predictions, ignore_index=True),
    )


# 6. One-shot evaluation marker

def reserve_attempt(path, metadata):

    with path.open("x") as file:
        json.dump(metadata, file, indent=2)


def main():

    if time.time_ns() // 1000 < END_US + 120 * S:
        raise RuntimeError("Collection is not finished")

    if any(p.exists() for p in (
        ATTEMPT, METRICS, PREDICTIONS
    )):
        raise RuntimeError(
            "A final evaluation attempt already exists"
        )

    frozen_bytes = FROZEN.read_bytes()
    frozen = json.loads(frozen_bytes)

    validate_frozen(frozen)

    RESULTS.mkdir(exist_ok=True)

    # Reserve the evaluation before accessing holdout data

    reserve_attempt(ATTEMPT, {
        "started_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "frozen_sha256": hashlib.sha256(
            frozen_bytes
        ).hexdigest(),
    })

    print("Building final dataset...", flush=True)

    frame = build_final_dataset()

    expected_grid = np.arange(
        WARMUP_US,
        END_US,
        S,
        dtype=np.int64,
    )

    np.testing.assert_array_equal(
        frame["ts_local"].to_numpy(),
        expected_grid,
    )

    print("Running frozen models...", flush=True)

    metrics, predictions = evaluate_final(
        frame, frozen
    )

    metrics.to_csv(METRICS, index=False)

    predictions.to_parquet(
        PREDICTIONS, index=False
    )

    print("\nFINAL HOLDOUT RESULTS:")

    print(
        metrics.loc[
            metrics["session"] == "ALL"
        ].to_string(index=False)
    )

    print("\nFinal evaluation saved.")


if __name__ == "__main__":
    main()

