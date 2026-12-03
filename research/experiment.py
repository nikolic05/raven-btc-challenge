
import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from research.dataset import build_development_dataset
from research.modeling import run_validation


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--end",
        required=True,
        help="Exclusive development end in ISO UTC format",
    )

    parser.add_argument(
        "--output",
        default="results/development_ablation.csv",
    )

    parser.add_argument(
        "--verify-baseline",
        default=None,
    )

    args = parser.parse_args()

    end = datetime.fromisoformat(
        args.end.replace("Z", "+00:00")
    )

    if end.tzinfo is None or end.microsecond != 0:
        parser.error("Timezone and second alignment required")

    end_us = int(end.timestamp()) * 1_000_000

    print("Building dataset...", flush=True)

    frame = build_development_dataset(end_us)

    print("DATASET:", frame.shape, flush=True)

    print("Running ablation study...", flush=True)

    metrics, predictions = run_validation(
        frame,
        model_names=("M0", "M1", "M2", "M3"),
        alpha=1.0,
    )

    # Verify that the original baseline is unchanged

    if args.verify_baseline:

        original = pd.read_csv(
            args.verify_baseline,
            dtype={"fold": str},
        )

        repeated = metrics.loc[
            metrics["model"].isin(["M0", "M1"])
        ].copy()

        repeated["fold"] = repeated["fold"].astype(str)

        keys = ["horizon", "model", "fold"]

        pd.testing.assert_frame_equal(
            original.sort_values(keys).reset_index(drop=True),
            repeated.sort_values(keys).reset_index(drop=True),
            check_dtype=False,
            rtol=1e-8,
            atol=1e-10,
        )

        print("\nBASELINE REPRODUCTION: PASS")

    columns = [
        "horizon",
        "model",
        "fold",
        "n",
        "r2_zero",
        "ic",
        "rmse_bps",
        "da_main",
        "n_main",
    ]

    print("\nFOLD RESULTS:")

    print(
        metrics.loc[
            metrics["fold"] != "ALL",
            columns,
        ].to_string(index=False)
    )

    print("\nPOOLED RESULTS:")

    print(
        metrics.loc[
            metrics["fold"] == "ALL",
            columns,
        ].to_string(index=False)
    )

    print("\nINCREMENTAL R2 CONTRIBUTION:")

    for horizon in (5, 30):

        for fold in (1, 2, 3, "ALL"):

            group = metrics.loc[
                (metrics["horizon"] == horizon)
                & (metrics["fold"] == fold)
            ].set_index("model")

            m1 = group.loc["M1", "r2_zero"]
            m2 = group.loc["M2", "r2_zero"]
            m3 = group.loc["M3", "r2_zero"]

            print(
                f"Horizon={horizon}s Fold={fold} "
                f"M2-M1={m2-m1:+.8f} "
                f"M3-M2={m3-m2:+.8f}"
            )

    output = Path(args.output)

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    metrics.to_csv(output, index=False)

    print("\nSaved:", output)


if __name__ == "__main__":
    main()

