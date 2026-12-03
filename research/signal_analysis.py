
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from research.dataset import (
    build_development_dataset,
    DIVERGENCE_FEATURES,
)

from research.modeling import run_validation
from research.evaluation import evaluate_predictions


SECOND_US = 1_000_000


def thin_events(frame, separation_seconds):

    selected = []
    previous = None

    for i, ts in enumerate(frame["ts_local"]):

        if (
            previous is None
            or ts - previous >= separation_seconds * SECOND_US
        ):
            selected.append(i)
            previous = ts

    return frame.iloc[selected]


def summarize(frame, feature, horizon):

    if frame.empty:
        return {"n": 0}

    y = frame["y"].to_numpy()

    direction = np.sign(
        frame[feature].to_numpy()
    )

    signed_returns = direction * y

    result = {
        "n": len(frame),
        "mean_signed_return_bps": float(
            np.mean(signed_returns)
        ),
        "signal_hit_rate": float(
            np.mean(signed_returns > 0)
        ),
        "zero_return_rate": float(
            np.mean(y == 0)
        ),
    }

    for model in ("M1", "M2", "M3"):

        metrics = evaluate_predictions(
            y,
            frame[model].to_numpy(),
            horizon,
        )

        result[f"{model}_r2"] = metrics["r2_zero"]

    result["M3_minus_M2"] = (
        result["M3_r2"] - result["M2_r2"]
    )

    return result


def analyze_signals(frame, predictions):

    paired = predictions.pivot(
        index=["horizon", "fold", "ts_local", "y"],
        columns="model",
        values="yhat",
    ).reset_index()

    paired = paired.merge(
        frame[["ts_local"] + DIVERGENCE_FEATURES],
        on="ts_local",
        validate="many_to_one",
    )

    rows = []

    for horizon in (5, 30):

        pool = paired.loc[
            paired["horizon"] == horizon
        ].sort_values("ts_local")

        for feature in DIVERGENCE_FEATURES:

            window = int(
                feature.rsplit("_", 1)[1][:-1]
            )

            active = pool.loc[
                np.isfinite(pool[feature])
                & (pool[feature] != 0)
            ]

            thinned = thin_events(
                active,
                separation_seconds=window + horizon,
            )

            for name, subset in [
                ("all_active", active),
                ("thinned", thinned),
            ]:

                rows.append({
                    "horizon": horizon,
                    "feature": feature,
                    "sample": name,
                    "fold": "ALL",
                    **summarize(
                        subset, feature, horizon
                    ),
                })

            for fold, subset in thinned.groupby("fold"):

                rows.append({
                    "horizon": horizon,
                    "feature": feature,
                    "sample": "thinned",
                    "fold": fold,
                    **summarize(
                        subset, feature, horizon
                    ),
                })

    return pd.DataFrame(rows)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--end", required=True)

    args = parser.parse_args()

    end = datetime.fromisoformat(
        args.end.replace("Z", "+00:00")
    )

    if end.tzinfo is None or end.microsecond != 0:
        parser.error("Timezone and second alignment required")

    end_us = int(end.timestamp()) * SECOND_US

    print("Building development dataset...", flush=True)

    frame = build_development_dataset(end_us)

    print("Generating out-of-sample predictions...", flush=True)

    _, predictions = run_validation(
        frame,
        model_names=("M1", "M2", "M3"),
        alpha=1.0,
    )

    results = analyze_signals(
        frame, predictions
    )

    print("\nCONDITIONAL SIGNAL ANALYSIS:")

    print(
        results.loc[
            results["fold"] == "ALL"
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nTHINNED EVENTS BY FOLD:")

    print(
        results.loc[
            results["fold"] != "ALL",
            [
                "horizon",
                "feature",
                "fold",
                "n",
                "mean_signed_return_bps",
                "signal_hit_rate",
                "M3_minus_M2",
            ],
        ].to_string(index=False)
    )

    Path("results").mkdir(exist_ok=True)

    results.to_csv(
        "results/development_signal_analysis.csv",
        index=False,
    )


if __name__ == "__main__":
    main()

