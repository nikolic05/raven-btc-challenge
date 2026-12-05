
import io
import json
import tempfile
import unittest

from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from research import holdout as ho


def write_stream(root, venue, stream, fields):

    ts = fields["ts_local"]
    hours = ts // ho.HOUR_US

    for hour in np.unique(hours):

        mask = hours == hour

        dt = datetime.fromtimestamp(
            int(hour) * 3600,
            tz=timezone.utc,
        )

        folder = (
            root / venue / "BTCUSDT" / stream
            / dt.strftime("%Y-%m-%d")
            / dt.strftime("%H")
        )

        folder.mkdir(parents=True, exist_ok=True)

        table = pa.table({
            name: values[mask]
            for name, values in fields.items()
        })

        pq.write_table(
            table,
            folder / f"part-{ts[mask][0]}-test.parquet",
        )


def create_synthetic_data(root):

    ts = np.r_[
        ho.WARMUP_US - ho.S,
        ho.WARMUP_US + np.arange(1301) * ho.S,
        ho.END_US - ho.S,
        ho.END_US,
        ho.END_US + ho.S,
    ]

    i = np.arange(len(ts))

    for market, venue in ho.VENUES.items():

        offset = 0 if market == "spot" else -30

        mid = 60000.0 + offset + i * 0.01

        write_stream(root, venue, "bookTicker", {
            "ts_local": ts,
            "bid_px": mid - 0.05,
            "ask_px": mid + 0.05,
            "bid_qty": np.full(len(ts), 3.0),
            "ask_qty": np.full(len(ts), 1.0),
        })

        write_stream(root, venue, "aggTrade", {
            "ts_local": ts,
            "agg_id": i + 1,
            "qty": 1.0 + (i % 13) * 0.1,
            "is_buyer_maker": i % 3 == 0,
        })

    return ts


def synthetic_frozen_models():

    frozen = {
        "collection_start_us": ho.START_US,
        "holdout_start_us": ho.HOLDOUT_US,
        "collection_end_us": ho.END_US,
        "primary_model": "M1",
        "alpha": 1.0,
        "history_length": ho.HISTORY_LENGTH,
        "z_threshold": ho.Z_THRESHOLD,
        "directional_thresholds": ho.THRESHOLDS,
        "models": {},
    }

    for horizon in (5, 30):

        models = {}

        for name in ("M1", "M2", "M3"):

            columns = ho.MODEL_FEATURES[name]
            n = len(columns)

            models[name] = {
                "features": columns,
                "train_n": 1000,
                "mean": [0.0] * n,
                "scale": [1.0] * n,
                "coef": [0.0] * n,
                "intercept": 0.125,
            }

        frozen["models"][str(horizon)] = models

    return frozen


class TestFinalPipeline(unittest.TestCase):

    def test_complete_synthetic_evaluation(self):

        with tempfile.TemporaryDirectory() as tmp:

            root = Path(tmp)
            raw = root / "raw"
            results = root / "results"

            results.mkdir()

            ts = create_synthetic_data(raw)

            frozen = results / "frozen_models.json"
            attempt = results / "holdout_attempt.json"
            metrics = results / "holdout_metrics.csv"
            predictions = results / "holdout_predictions.parquet"

            frozen.write_text(
                json.dumps(synthetic_frozen_models())
            )

            with (
                patch.multiple(
                    ho,
                    DATA_DIR=raw,
                    RESULTS=results,
                    FROZEN=frozen,
                    ATTEMPT=attempt,
                    METRICS=metrics,
                    PREDICTIONS=predictions,
                ),
                patch.object(
                    ho.time,
                    "time_ns",
                    return_value=(
                        ho.END_US + 121 * ho.S
                    ) * 1000,
                ),
            ):

                # Test reader boundaries using a
                # separate temporary marker.

                probe = results / "probe.json"
                probe.write_text("{}")

                with patch.object(ho, "ATTEMPT", probe):

                    tables = list(ho.iter_final_tables(
                        "binance_spot",
                        "bookTicker",
                        columns=["ts_local"],
                    ))

                    received = np.concatenate([
                        table["ts_local"].to_numpy()
                        for table in tables
                    ])

                    expected = ts[
                        (ts >= ho.WARMUP_US)
                        & (ts < ho.END_US)
                    ]

                    np.testing.assert_array_equal(
                        received, expected
                    )

                # Execute the complete final pipeline.

                with redirect_stdout(io.StringIO()):
                    ho.main()

                self.assertTrue(attempt.exists())
                self.assertTrue(metrics.exists())
                self.assertTrue(predictions.exists())

                report = pd.read_csv(metrics)
                preds = pd.read_parquet(predictions)

                self.assertEqual(len(report), 40)

                self.assertEqual(
                    set(preds["horizon"]), {5, 30}
                )

                self.assertTrue(
                    (preds["ts_local"] >= ho.HOLDOUT_US).all()
                )

                self.assertTrue((
                    preds["ts_local"]
                    + preds["horizon"] * ho.S
                    < ho.END_US
                ).all())

                np.testing.assert_allclose(
                    preds["M0"], 0.0
                )

                for name in ("M1", "M2", "M3"):

                    np.testing.assert_allclose(
                        preds[name], 0.125
                    )

                # A second evaluation must be rejected.

                with self.assertRaises(RuntimeError):
                    ho.main()


if __name__ == "__main__":
    unittest.main()

