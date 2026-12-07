# BTCUSDT Short-Horizon Return Prediction

**Author:** [Jovan Nikolic]  
**Email:** [runsposrb@gmail.com]

## Raven Research Challenge — December 2026

## 1. Executive Summary

This project investigates whether live cryptocurrency market microstructure information can predict BTCUSDT spot mid-price returns over 5-second and 30-second horizons.

The system implements an end-to-end research pipeline, including live WebSocket data collection, partitioned Parquet storage, automated data-quality diagnostics, causal feature engineering, chronological model validation and a controlled final holdout evaluation.

The original research hypothesis examines whether unusually large aggressive order flow accompanied by opposing price movement provides incremental predictive information.

Development experiments show that the standard microstructure ridge baseline exhibits measurable short-horizon predictive information in the initial validation period, but substantially weaker performance in a subsequent period with larger price movements.

Historical delta normalization and divergence features do not consistently improve aggregate predictive performance.

The objective is rigorous and reproducible research rather than maximizing reported predictive performance.

## 2. Repository Structure

```text
collector/
    collect.py

research/
    data_access.py
    data_quality.py
    book_grid.py
    trade_grid.py
    clock.py
    gaps.py
    targets.py
    delta_features.py
    divergence.py
    dataset.py
    evaluation.py
    validation.py
    modeling.py
    experiment.py
    signal_analysis.py
    forward_check.py
    freeze.py
    holdout.py

tests/
results/
data/
research_report.ipynb
DECISIONS.md
AI_USAGE.md
requirements.txt
README.md
```

Raw market data and operational logs are excluded from Git because of their size.

## 3. Installation

The implementation was developed on macOS with Python 3.14.6.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Run the automated test suite:

```bash
python -m unittest discover -s tests -v
```

## 4. Live Data Collection

The collector subscribes to four Binance WebSocket streams:

- BTCUSDT spot bookTicker
- BTCUSDT spot aggTrade
- BTCUSDT USD-M perpetual bookTicker
- BTCUSDT USD-M perpetual aggTrade

Start the collector:

```bash
python -u collector/collect.py
```

On macOS, the following command helps prevent idle sleep while collecting:

```bash
caffeinate -i -s python -u collector/collect.py
```

The computer should remain connected to AC power with its lid open.

The collector implements asynchronous message reception, automatic reconnection, exponential retry backoff, receive timestamping, buffered writes and operational logging.

Market records are stored in compressed, hourly partitioned Parquet files.

Exchange timestamps are preserved where available. Spot bookTicker does not provide an exchange timestamp in the collected message format.

Local receive timestamps define the information boundary for subsequent research.

## 5. Research Timeline

All timestamps below are UTC.

| Boundary | Timestamp |
|---|---|
| Research start | 2026-12-01 17:15 |
| Development end | 2026-12-05 17:15 |
| Final holdout end | 2026-12-06 17:15 |

The predefined research interval spans 120 hours.

The first 96 hours constitute the development interval, while the final 24 hours constitute the frozen holdout.

These boundaries remain unchanged despite collection interruptions.

The development loader rejects requests extending beyond the development boundary.

## 6. Data Quality

Development-period diagnostics:

| Stream | Records | Suspected gap duration |
|---|---:|---:|
| Spot bookTicker | 124,186,919 | 46,628.43 s |
| Spot aggTrade | 12,862,472 | 46,657.85 s |
| Perpetual bookTicker | 333,526,804 | 46,622.95 s |
| Perpetual aggTrade | 32,162,885 | 46,621.42 s |
| Total | 502,739,080 | Not additive |

Across 39,846 development Parquet files:

- No adjacent repeated sequence IDs were detected.
- No backward sequence IDs were detected.
- No crossed or locked books were detected.
- No invalid prices were detected.
- 28 direct receive timestamp regressions were detected.
- 905 observations required monotonic timestamp correction.
- The maximum required correction was 50.469 milliseconds.

The maximum permitted timestamp correction is fixed at 100 milliseconds. Affected intervals are conservatively masked. Original raw records remain unchanged.

The detailed development report is available at:

`results/development_data_quality.txt`

### Collection interruptions

Several extended interruptions occurred due to laptop sleep, low-battery hibernation and connectivity problems.

The collector automatically recovered when connectivity and system execution resumed.

The longest detected development message gap was approximately 5 hours and 29 minutes.

The spot bookTicker gap-based diagnostic indicates approximately 83 hours of development time outside detected gaps, corresponding to approximately 86.51% of the development interval.

This is a coverage estimate, not an exact measurement of connection uptime or proof of uninterrupted collection.

The required 72-hour continuous capture criterion has not been demonstrated. Collection interruptions are disclosed rather than hidden through changes to the research boundaries.

Final capture diagnostics will be reported alongside the completed holdout evaluation.

## 7. Target Construction and Temporal Integrity

The reference price is the simple BTCUSDT spot mid-price:

`mid = (best_bid + best_ask) / 2`

Observations are constructed on a uniform one-second grid.

The prediction target for horizon h is:

`y_h(t) = 10000 * log(mid(t+h) / mid(t))`

Targets are expressed in basis points.

The prediction horizons are 5 and 30 seconds.

Feature inputs are restricted to observations available at the prediction timestamp according to local receive time.

Stale quotes, missing observations and affected gap intervals are conservatively excluded.

Targets crossing invalid market-data intervals are rejected.

Training labels crossing chronological validation boundaries are purged.

Feature standardization is fitted exclusively on training observations.

Retrospective data-quality filtering is used to identify eligible research observations. Consequently, reported performance is conditional on data availability and is not a fully simulated live execution result.

## 8. Feature Engineering

The baseline feature set includes:

- Bid-ask spread.
- Queue imbalance.
- Weighted-mid deviation.
- Realised volatility.
- Trailing price momentum.
- Signed aggressive trade volume.
- Relative signed volume.
- Log-transformed trading volume.
- Spot-perpetual basis.

Features are constructed from both spot and perpetual market information.

Signed aggressive volume is derived from the buyer-maker indicator.

Historical delta normalization compares current rolling signed volume with 1,000 previous rolling observations. The historical reference excludes overlap with the current delta window.

### Original hypothesis: historical delta divergence

Unusually strong aggressive buying accompanied by falling prices may indicate absorption of aggressive buy flow.

Conversely, unusually strong aggressive selling accompanied by rising prices may indicate absorption of aggressive sell flow.

The divergence signal tests whether these conditions contain incremental information about subsequent price continuation.

The fixed historical z-score threshold is 2.

This is a proxy for potentially trapped aggressive participants. Actual positions, entries and exits cannot be observed directly from the collected streams.

## 9. Models

| Model | Features | Description |
|---|---:|---|
| M0 | 0 | Zero-return benchmark |
| M1 | 25 | Standard microstructure ridge baseline |
| M2 | 29 | Baseline plus historical delta normalization |
| M3 | 33 | Historical delta model plus divergence features |

All learned models use ridge regression with alpha = 1.0.

Comparisons use identical eligible observations within each evaluation horizon.

The initial development experiment uses three expanding chronological validation folds.

A separate forward development evaluation investigates generalization to a subsequent 20-hour period without retraining inside that period.

## 10. Development Results

### Initial chronological validation

Pooled out-of-sample R-squared against zero:

| Model | 5 seconds | 30 seconds |
|---|---:|---:|
| M0 | 0.000000 | 0.000000 |
| M1 | 0.050691 | 0.000017 |
| M2 | 0.050423 | -0.001670 |
| M3 | 0.050265 | -0.001268 |

M1 achieved positive 5-second R-squared in all three chronological validation folds.

Its pooled conditional directional accuracy was 67.41% at 5 seconds for absolute realised returns exceeding 1 bp, and 56.74% at 30 seconds for absolute realised returns exceeding 2 bps.

### Subsequent forward development evaluation

| Model | 5 seconds | 30 seconds |
|---|---:|---:|
| M0 | 0.000000 | 0.000000 |
| M1 | 0.000448 | -0.002915 |
| M2 | -0.001496 | -0.013595 |
| M3 | -0.001267 | -0.012991 |

The predictive performance of all learned models deteriorated.

The root mean square magnitude of realised returns increased approximately 3.48 times at the 5-second horizon and 3.27 times at the 30-second horizon.

This indicates substantially different market conditions, although it does not establish a causal explanation for performance degradation.

### Conditional divergence analysis

The perpetual 30-second divergence signal initially achieved a 63.45% hit rate across 290 active observations when predicting 30-second returns.

After temporal thinning, the sample decreased to 32 events and the hit rate fell to 46.88%.

Some conditional signed-return results were positive across development periods. However, the small event counts and inconsistent incremental model performance do not establish robust predictive value.

The original hypothesis is not supported by the aggregate development results.

## 11. Evaluation Metrics

The evaluation protocol reports:

- R-squared against zero.
- Pearson information coefficient.
- RMSE in basis points.
- Conditional directional accuracy at predefined thresholds.
- Stability across chronological evaluation periods.

R-squared against zero is defined as:

`R2_zero = 1 - sum((y - prediction)^2) / sum(y^2)`

Directional accuracy thresholds are fixed at 0.5, 1 and 2 bps for the 5-second horizon, and 1, 2 and 4 bps for the 30-second horizon.

The primary thresholds are 1 bp and 2 bps respectively.

Conditional directional accuracy uses realised return magnitudes for evaluation. It does not constitute a live trading decision rule.

## 12. Reproducing Development Experiments

The original experiments require the corresponding historical raw Parquet data.

Initial baseline and controlled ablation:

```bash
python -m research.experiment \
    --end 2026-12-02T23:00:00Z \
    --verify-baseline results/development_baseline.csv
```

Conditional signal analysis:

```bash
python -m research.signal_analysis \
    --end 2026-12-02T23:00:00Z
```

Forward development evaluation:

```bash
python -m research.forward_check
```

Development data-quality diagnostics:

```bash
python -m research.data_quality \
    --end 2026-12-05T17:15:00Z
```

The complete historical raw dataset is not committed to this repository. The original historical experiments therefore require access to the corresponding capture.

Stored experiment results allow the research notebook to be reproduced without downloading the complete raw dataset.

Synthetic integration tests independently exercise the temporal processing and final evaluation pipeline.

## 13. Research Notebook

The executed research notebook contains the experimental methodology, tables, visualizations and interpretation of the results.

```bash
jupyter notebook research_report.ipynb
```

Alternatively, execute the notebook from the repository root:

```bash
jupyter nbconvert --to notebook --execute --inplace \
    research_report.ipynb
```

The notebook reads previously generated experiment results. It does not fit models or directly access frozen holdout market data.

## 14. Frozen Final Models

M1 is retained as the primary learned model. M0, M2 and M3 remain fixed research comparisons.

All six learned models were fitted exclusively on the complete development interval.

| Horizon | Common valid training observations |
|---|---:|
| 5 seconds | 285,462 |
| 30 seconds | 285,012 |

Model coefficients, intercepts and training-only standardization parameters are serialized in:

`results/frozen_models.json`

Their SHA-256 checksum is stored in:

`results/frozen_models.sha256`

The final evaluator applies these fixed parameters without additional fitting.

Before final evaluation, model integrity is verified using:

```bash
shasum -a 256 -c results/frozen_models.sha256
```

The final evaluation protocol reserves a one-shot execution marker before accessing holdout data.

The evaluator must not be repeatedly executed for model selection or parameter optimization.

### Final holdout results

| Horizon | Model | Samples | R² against zero | IC | RMSE (bps) | Directional accuracy |
|---|---|---:|---:|---:|---:|---:|
| 5s | M0 | 84,915 | 0.000000 | N/A | 5.034414 | 0.00% |
| 5s | M1 | 84,915 | 0.008581 | 0.096655 | 5.012766 | 56.18% |
| 5s | M2 | 84,915 | 0.008293 | 0.095404 | 5.013494 | 56.17% |
| 5s | M3 | 84,915 | 0.008276 | 0.095515 | 5.013538 | 56.15% |
| 30s | M0 | 84,815 | 0.000000 | N/A | 12.043980 | 0.00% |
| 30s | M1 | 84,815 | -0.002767 | 0.029084 | 12.060633 | 52.27% |
| 30s | M2 | 84,815 | -0.002620 | 0.034114 | 12.059745 | 52.55% |
| 30s | M3 | 84,815 | -0.002873 | 0.034308 | 12.061272 | 52.59% |

The final frozen holdout evaluation was executed once
on December 7, 2026, without further model fitting or
parameter optimization.

The primary learned model, M1, achieved positive
out-of-sample R-squared of 0.008581 at the 5-second
horizon, improving upon the zero-return benchmark.

At the 30-second horizon, none of the learned models
outperformed the zero benchmark in squared error.

Historical delta divergence did not consistently
improve aggregate predictive performance. The original
hypothesis is therefore not supported by the primary
evaluation metric.

M3 achieved the highest information coefficient and
conditional directional accuracy at 30 seconds among
the learned models, but this did not translate into
improved R-squared.

These results do not establish trading profitability.


## 15. Limitations

- Extended collection interruptions prevent a demonstrated uninterrupted 72-hour capture.
- The research period is relatively short.
- Market conditions change across evaluation intervals.
- Overlapping prediction labels are serially dependent.
- Temporally thinned divergence samples remain small.
- Conditional divergence analysis is exploratory.
- Retrospective data-quality filtering conditions the evaluated sample.
- Full order-book depth was not collected.
- Actual participant positions are not directly observable.
- Transaction costs, execution latency and net trading profitability have not been established.

Positive predictive statistics should not be interpreted as proof of a profitable trading strategy.

## 16. Future Research Priorities

Given one additional research week:

1. Improve collection reliability and gather a longer uninterrupted dataset using a dedicated always-on environment.
2. Evaluate stability across different volatility and liquidity regimes.
3. Compare divergence events with matched momentum-only control observations.
4. Quantify uncertainty using time-block resampling.
5. Investigate prediction calibration and execution-aware cost sensitivity.
6. Explore cross-market lead-lag relationships and richer order-book information.

These experiments are deferred rather than optimized against the frozen holdout.

## 17. Documentation and AI Usage

Research decisions, implementation trade-offs and rejected hypotheses are documented in `DECISIONS.md`.

AI-assisted implementation, research support and identified limitations are documented in `AI_USAGE.md`.

The Git history records the progressive development of the collector, research pipeline, tests, modeling experiments and frozen evaluation protocol.

## 18. Included Sample Dataset

The repository includes approximately 824 KiB of original market observations under `data/sample/`.

| Stream | Records |
|---|---:|
| Spot bookTicker | 12,426 |
| Spot aggTrade | 690 |
| Perpetual bookTicker | 42,609 |
| Perpetual aggTrade | 992 |
| Total | 56,717 |

The sample preserves the original Parquet schema and partition structure.

To verify data loading and one-second grid construction without the complete historical dataset:

```bash
python -m research.sample_check
```

All four streams successfully passed the sample verification, with 59 valid one-second observations per stream.

The sample is intended for format and pipeline verification, not complete model training, because it is shorter than the historical feature warm-up period.

## 19. Development Capture Continuity

An independent operational log analysis identified the following:

| Metric | Result |
|---|---:|
| Development interval | 96 hours |
| Combined logged gap intervals | 32 |
| Combined logged gap duration | 12.984827 hours |
| Time outside logged gaps | 83.015173 hours |
| Estimated coverage outside logged gaps | 86.47% |
| Longest interval without a logged gap | 18.251292 hours |

Overlapping interruption intervals across multiple streams were merged to avoid double-counting downtime.

The continuous 72-hour capture requirement was not demonstrated.

This diagnostic describes logged reconnect intervals and may not represent unlogged interruptions.

The detailed report is available in `results/development_capture_report.txt`.


## 20. Final Capture Continuity

The predefined research interval spans 120 hours.

| Metric | Result |
|---|---:|
| Logged combined gap intervals | 35 |
| Logged combined gap duration | 12.990776 hours |
| Time outside logged gaps | 107.009224 hours |
| Estimated coverage outside logged gaps | 89.17% |
| Longest interval without logged gaps | 19.876857 hours |
| Eligible 5-second holdout observations | 84,915 |
| Eligible 30-second holdout observations | 84,815 |

A manual collector interruption occurred on December 6.
All four streams resumed receiving observations at
approximately 15:08:52 UTC.

The restart produced unpaired FIRST_MESSAGE events.
Its full downtime is not captured by the reconnect
interval calculation.

Consequently, time outside logged gaps must not be
interpreted as exact uptime.

The 72-hour uninterrupted collection requirement
was not achieved.

The complete operational reconnect report is available
in `results/final_capture_report.txt`.

The raw-message integrity audit covers the development
interval. Final holdout eligibility and operational
reconnect diagnostics are reported separately.


### Final evaluation artifacts

- `results/holdout_metrics.csv`
- `results/holdout_predictions.parquet`
- `results/holdout_attempt.json`
- `results/final_capture_report.txt`

The historical final evaluation was performed using
`python -m research.holdout`.

The recorded attempt marker is intentionally retained
to prevent accidental repeated evaluation.
