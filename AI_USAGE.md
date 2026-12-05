\# AI Usage

## 2026-12-01

ChatGPT was used to interpret the challenge specification, discuss architectural alternatives, assist with the initial Python collector implementation, and explain WebSocket communication, timestamp handling and Parquet storage.

The initial collector was executed locally, and all four WebSocket connections and the resulting Parquet files were checked using terminal-based tests.

The primary research idea concerning historical order flow delta divergence originated from my own trading experience. AI assistance was used to translate this intuition into a testable research hypothesis and discuss potential methodological limitations.

This document will be updated throughout development to record further assistance, independent decisions, and actual mistakes identified and corrected during the project.


## 2026-12-03 — Identified AI-Assisted Implementation Limitation

The initial AI-assisted temporal processing implementation assumed that local wall-clock receive timestamps would always be non-decreasing.

When I executed the integrated pipeline on a larger development dataset, this assumption caused a runtime failure.

We investigated the raw timestamps and identified three backward movements. Instead of blindly sorting the data, we implemented a conservative correction preserving arrival order, masking affected observations, and rejecting larger regressions.

The corrected implementation was verified through additional synthetic tests and successful execution on the real development dataset.

## 2026-12-05 — Timestamp Correction Threshold Limitation

The initial AI-assisted timestamp correction implementation used a conservative but insufficiently empirically validated 50 ms correction threshold.

During final development dataset construction, the pipeline correctly rejected a timestamp regression of 50.469 ms.

The issue was investigated by scanning timestamps across all four development streams before modifying the implementation.

The correction threshold was revised to 100 ms, and automated boundary tests were updated accordingly.

No holdout observations or predictive performance metrics were used to justify this change.
