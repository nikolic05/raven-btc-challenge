# Research and Engineering Decisions

## 2026-12-01 — Primary Research Hypothesis

### Research question

Does divergence between historically abnormal aggressive order flow and contemporaneous price movements provide incremental predictive information for 5-second and 30-second BTCUSDT spot mid-price returns?

### Hypothesis

Exceptionally positive signed trade volume accompanied by declining prices may indicate absorption of aggressive buying pressure and predict further downward price movement.

Conversely, exceptionally negative signed trade volume accompanied by rising prices may indicate absorption of aggressive selling pressure and predict further upward price movement.

These observations are motivated by practical trading experience with delta divergence. However, the existence of trapped positions cannot be directly established from aggregated trade data.

### Initial experimental design

- Calculate signed trade volume independently for spot and perpetual markets.
- Investigate trailing 5-second and 30-second observation windows.
- Compare current delta against an initial historical reference of 1,000 previous one-second observations, excluding overlap with the current observation window.
- Measure abnormal delta using historical mean and standard deviation.
- Compare ordinary order flow, historically normalized order flow, and price-response divergence.
- Use ridge regression as the initial modelling framework.
- Control for recent price momentum to isolate the incremental contribution of divergence.
- Construct all features exclusively from information available at prediction time.

### Falsification criteria

The hypothesis will not be considered supported if divergence features fail to produce consistent incremental out-of-sample improvements over models containing ordinary and historically normalized order flow and recent price movements.

The expected directional relationship must also be examined across chronological validation folds.

A negative result will be reported without changing the hypothesis retrospectively.

### Scope decision

A secondary idea involving untapped four-hour Traditional and Woodie pivot levels was considered.


This idea is deferred because of the limited number of independent four-hour market periods available and its uncertain relevance to second-level prediction horizons. It will be discussed as a potential extension.

## 2026-12-01 — Collector Architecture

Python was selected for its asynchronous networking capabilities and research ecosystem.

The initial collector uses four independent WebSocket connections, typed Parquet storage, UTC microsecond receive timestamps, periodic asynchronous writes, reconnect logic and per-stream message monitoring.

All four required streams were successfully connected, and the first saved Parquet files were successfully read.

Missing exchange timestamps are preserved as null values rather than replaced with estimated timestamps.

## 2026-12-01 — Data Collection and Holdout Boundaries

The predefined research period is 120 hours.

All timestamps below are UTC.

- Collection window start: 2026-12-01 17:15:00
- Frozen holdout start: 2026-12-05 17:15:00
- Collection window end: 2026-12-06 17:15:00

The first 96 hours constitute the development period. The final 24 hours constitute the frozen holdout.

Initial observations before the defined start are treated as collector commissioning data and excluded from the research dataset.

Any subsequent observations outside the defined collection window will also be excluded.

The holdout will remain inaccessible to research and model-selection procedures until the final evaluation. Collector health monitoring will remain operational.

## 2026-12-02 — Collector Validation and Testing

An initial integrity audit covered 491,856 records across 76 Parquet files.

No repeated IDs, backward IDs, backward receive timestamps, crossed books or locked books were observed in the audited sample.

Five automated tests passed, covering simulated reconnection, message parsing, missing exchange timestamps, invalid maker flags and Parquet partitioning across UTC midnight.

After approximately six hours of live collection, more than 17 million market records had been stored without logged disconnections or parsing errors.

The existing collector will remain running without interruption. Further collector development will be driven by observed failures and data-quality findings rather than speculative complexity.

The initial audit and simulated reconnection test do not establish reliability under all production conditions.


## 2026-12-02 — Collector Downtime and Recovery

Two interruptions were identified during live data collection.

The first was caused by laptop lid closure and resulted in approximately 45 seconds of missing observations.

The second was caused by low battery hibernation and resulted in approximately 5 hours and 29 minutes of missing observations across all four streams.

These causes were confirmed using macOS power management logs.

The collector automatically recovered from both incidents. Following hibernation, all four streams resumed receiving messages approximately 21 seconds after system wake, despite initial DNS resolution failures.

The laptop will remain connected to AC power with its lid open for the remainder of the collection period.

The predefined collection and holdout boundaries remain unchanged. Missing observations will not be reconstructed through interpolation or treated as zero trading activity.

The research pipeline will explicitly identify and exclude samples affected by data gaps, including incomplete feature windows and prediction horizons crossing missing intervals.


## 2026-12-03 — Receive Timestamp Anomalies and Dataset Integration

During development dataset construction, three backward receive timestamp movements were detected in the BBO streams: 24.120 ms and 14.595 ms on spot, and 0.137 ms on perpetual.

The associated update IDs remained increasing. A local wall-clock adjustment is a possible explanation, although the exact cause was not established.

Rather than sorting observations and potentially changing their arrival order, a monotonic timestamp correction was implemented. Timestamps are never moved earlier, affected grid observations are conservatively masked, and corrections exceeding 50 ms are rejected.

Original raw data remains unchanged.

The integrated feature pipeline successfully produced 107,100 one-second observations, with 83,984 common valid samples for the 5-second horizon and 83,859 for the 30-second horizon.

All 30 automated tests passed.

The comparison uses three nested feature sets: 25 baseline features, 29 features including historical delta normalization, and 33 features including delta divergence.


## 2026-12-03 — Initial Baseline and Evaluation Protocol

The initial baseline is a ridge regression with 25 market microstructure features and alpha = 1.0.

Three expanding-window validation folds were constructed chronologically on the original one-second grid. Training labels crossing validation boundaries and validation labels crossing fold boundaries were purged.

Feature standardization was fitted exclusively on each training subset.

All models are evaluated on common valid observations to ensure comparable results.

Directional accuracy thresholds were predefined as 0.5, 1 and 2 bps for the 5-second horizon, and 1, 2 and 4 bps for the 30-second horizon.

### Initial development results

Development interval: 2026-12-01 17:15 UTC to 2026-12-02 23:00 UTC.

- 5-second horizon: R² against zero = 0.050691, IC = 0.229906, RMSE = 1.731638 bps, conditional directional accuracy = 67.41%.
- 30-second horizon: R² against zero = 0.000017, IC = 0.084742, RMSE = 4.592268 bps, conditional directional accuracy = 56.74%.

The 5-second baseline achieved positive R² in all three validation folds. The 30-second baseline exhibited weaker and less stable predictive performance.

These are preliminary development results, not final holdout results. Overlapping labels, retrospective data-quality filtering and the limited observation period remain important limitations.

The baseline is retained unchanged for subsequent ablation experiments.

All 36 automated tests passed.

## 2026-12-03 — Initial Delta Divergence Ablation

The original baseline results were successfully reproduced. All models were compared using identical chronological folds, observations, regularization parameters and evaluation metrics.

At the 5-second horizon, historical delta normalization and divergence features slightly reduced pooled out-of-sample R².

At the 30-second horizon, divergence improved R² relative to the historical delta model by 0.00040136 and increased the information coefficient. However, the complete model remained inferior to the original baseline in terms of R² and RMSE.

The primary hypothesis is therefore not supported by the initial development experiment.

Because divergence events are relatively rare, a subsequent exploratory analysis will examine predictive performance conditional on signal activation, including temporally separated observations to reduce overlapping-window effects.

No feature thresholds or model parameters have been changed. The frozen holdout remains untouched.


## 2026-12-03 — Conditional Divergence Signal Analysis

An exploratory conditional analysis was conducted to investigate whether the divergence signal contains predictive information specifically during active events.

The perpetual 30-second divergence signal achieved a mean signed forward return of 1.502 bps and a hit rate of 63.45% when predicting 30-second returns across 290 active observations.

After temporal thinning, the sample decreased to 32 observations, the hit rate fell to 46.88%, and the incremental R² contribution became negative.

The effect was unstable across chronological folds.

Perpetual 5-second divergence also exhibited negative mean signed 5-second forward returns across all three thinned validation folds.

These findings illustrate the importance of overlapping observations and the limitations of evaluating rare signals on small samples.

The original hypothesis remains unsupported. No signal inversion, threshold adjustment or selective model modification will be performed on the basis of these exploratory results.

A subsequent development-only forward evaluation will examine whether the findings persist on newly collected data.

## 2026-12-03 — Forward Development Evaluation

Models were trained on the original development interval ending on December 2 at 23:00 UTC and evaluated on a subsequent, non-overlapping 20-hour development interval.

All model parameters, feature definitions and evaluation thresholds remained unchanged.

The original ridge baseline achieved an R² against zero of 0.000448 at the 5-second horizon and -0.002915 at the 30-second horizon.

The root mean squared magnitude of realised returns increased approximately 3.48 times at 5 seconds and 3.27 times at 30 seconds compared with the initial validation period. This suggests a substantial change in market conditions, although it does not establish the cause of performance degradation.

Neither historical delta normalization nor divergence features consistently improved predictive performance relative to the original baseline.

Exploratory conditional analysis showed positive mean signed 30-second returns following perpetual divergence events in both development periods. However, the observations remain insufficient to establish robust incremental predictive value.

M1 is retained as the primary learned model. M0, M2 and M3 will be retained as fixed benchmarks and research comparisons.

No additional feature optimization or signal inversion is planned.

## 2026-12-03 — Second Extended Collection Interruption

A second low-battery hibernation caused approximately 3 hours and 41 minutes of missing market observations.

All four streams automatically resumed receiving data at approximately 07:59:03 UTC.

The original collection and frozen holdout boundaries remain unchanged.

Continuous collection duration and subsequent reconnect gaps will be assessed separately from total accumulated data volume.

## 2026-12-05 — Final Development Clock Integrity Check

The first attempt to freeze the final models was interrupted by a receive timestamp regression of 50,469 microseconds, exceeding the previously established 50 ms safety threshold.

A complete development-only timestamp scan was conducted across 502,739,080 market records.

Results:

- Spot bookTicker: 62 corrected records, maximum correction 42,281 microseconds.
- Spot aggTrade: no corrections required.
- Perpetual bookTicker: 748 corrected records, maximum correction 50,469 microseconds.
- Perpetual aggTrade: 95 corrected records, maximum correction 43,181 microseconds.

A total of 905 records required monotonic timestamp correction, representing approximately 0.000180% of development observations.

Only one record exceeded the original 50 ms threshold. No record exceeded 100 ms.

The maximum permitted correction was increased to 100 ms, representing one tenth of the one-second observation interval. Conservative masking of affected intervals remains unchanged.

Raw market data, feature definitions, model parameters, research hypotheses and temporal boundaries remain unchanged.

This is a data-integrity correction based exclusively on development observations, not an adjustment based on predictive performance.

The updated threshold will remain fixed for the final holdout evaluation.


## 2026-12-05 — Final Model Freeze

All six ridge models were successfully trained on the complete development interval, covering the first 80% of the predefined research period.

Training observations:

- 5-second horizon: 285,462 common valid observations.
- 30-second horizon: 285,012 common valid observations.

The feature sets, regularization parameter, historical reference length, divergence threshold and evaluation protocol remain unchanged.

M1 is retained as the primary learned model. M0, M2 and M3 remain fixed benchmark and research comparisons.

All learned coefficients, intercepts and training-only standardization parameters have been serialized to `results/frozen_models.json`.

The frozen model configuration was successfully validated.

The final holdout evaluation has not been executed. No further model fitting, feature optimization or hyperparameter adjustments are planned.


## 2026-12-07 — Final Frozen Holdout Evaluation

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

No further model modifications were performed.

## 2026-12-07 — Final Collection Assessment

The 72-hour uninterrupted capture requirement was not achieved. All original research boundaries were retained. A manual collector restart on December 6 is disclosed separately because its full downtime is not represented by the reconnect diagnostics.
