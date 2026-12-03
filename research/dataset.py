
import numpy as np
import pandas as pd

from research.book_grid import build_book_grid
from research.trade_grid import build_trade_grid
from research.delta_features import build_delta_features
from research.divergence import (
    build_divergence_features,
    trailing_return_bps,
)
from research.gaps import find_stream_gaps, gap_mask
from research.targets import make_targets


WINDOWS = (5, 30)

VENUES = {
    "spot": "binance_spot",
    "perp": "binance_um",
}

# Explicit feature groups for model comparison

BASE_SUFFIXES = [
    "spread_bps",
    "queue_imbalance",
    "weighted_mid_dev_bps",
    "rv_30s_bps",
]

for w in WINDOWS:
    BASE_SUFFIXES.extend([
        f"momentum_{w}s",
        f"delta_{w}s",
        f"relative_delta_{w}s",
        f"log_volume_{w}s",
    ])

BASE_FEATURES = [
    f"{market}_{suffix}"
    for market in VENUES
    for suffix in BASE_SUFFIXES
] + ["basis_bps"]

HISTORICAL_FEATURES = [
    f"{market}_delta_zscore_{w}s"
    for market in VENUES
    for w in WINDOWS
]

DIVERGENCE_FEATURES = [
    f"{market}_divergence_{w}s"
    for market in VENUES
    for w in WINDOWS
]

MODEL_FEATURES = {
    "M1": BASE_FEATURES,
    "M2": BASE_FEATURES + HISTORICAL_FEATURES,
    "M3": (
        BASE_FEATURES
        + HISTORICAL_FEATURES
        + DIVERGENCE_FEATURES
    ),
}


def build_market_features(
    book,
    trades,
    book_gap,
    prefix,
):

    grid = book["ts_local"]

    if not np.array_equal(
        grid, trades["ts_local"]
    ):
        raise ValueError("Book and trade grids differ")

    book_gap = np.asarray(book_gap, dtype=bool)

    if book_gap.shape != grid.shape:
        raise ValueError("Invalid gap mask shape")

    bad = ~book["valid"] | book_gap

    # 1. Mask unusable book observations

    mid = np.where(bad, np.nan, book["mid"])

    bid = np.where(bad, np.nan, book["bid_px"])
    ask = np.where(bad, np.nan, book["ask_px"])

    bid_qty = np.where(bad, np.nan, book["bid_qty"])
    ask_qty = np.where(bad, np.nan, book["ask_qty"])

    features = {}

    # 2. Spread in basis points

    features[f"{prefix}_spread_bps"] = (
        10_000 * (ask - bid) / mid
    )

    # 3. Queue imbalance

    total_qty = bid_qty + ask_qty

    features[f"{prefix}_queue_imbalance"] = (
        (bid_qty - ask_qty) / total_qty
    )

    # 4. Size-weighted mid-price deviation

    weighted_mid = (
        bid * ask_qty
        + ask * bid_qty
    ) / total_qty

    features[f"{prefix}_weighted_mid_dev_bps"] = (
        10_000 * (weighted_mid - mid) / mid
    )

    # 5. Realised volatility

    returns_1s = trailing_return_bps(
        mid, bad, window=1
    )

    squared_returns = pd.Series(
        returns_1s ** 2
    )

    features[f"{prefix}_rv_30s_bps"] = np.sqrt(
        squared_returns.rolling(
            window=30,
            min_periods=30,
        ).sum().to_numpy()
    )

    # 6. Order flow and price-response features

    for w in WINDOWS:

        delta = build_delta_features(
            trades["delta"],
            trades["total_volume"],
            window=w,
        )

        divergence = build_divergence_features(
            mid,
            bad,
            delta["delta"],
            delta["delta_zscore"],
            window=w,
        )

        features[f"{prefix}_momentum_{w}s"] = (
            divergence["past_return_bps"]
        )

        features[f"{prefix}_delta_{w}s"] = (
            delta["delta"]
        )

        features[f"{prefix}_relative_delta_{w}s"] = (
            delta["relative_delta"]
        )

        features[f"{prefix}_log_volume_{w}s"] = (
            np.log1p(delta["volume"])
        )

        features[f"{prefix}_delta_zscore_{w}s"] = (
            delta["delta_zscore"]
        )

        features[f"{prefix}_divergence_{w}s"] = (
            divergence["divergence_score"]
        )

    return features, mid, bad


def assemble_dataset(books, trades, gap_masks):

    grid = books["spot"]["ts_local"]

    if not np.array_equal(
        grid, books["perp"]["ts_local"]
    ):
        raise ValueError("Market grids differ")

    # Calculate features independently per market

    spot_features, spot_mid, spot_bad = (
        build_market_features(
            books["spot"],
            trades["spot"],
            gap_masks["spot"],
            "spot",
        )
    )

    perp_features, perp_mid, _ = (
        build_market_features(
            books["perp"],
            trades["perp"],
            gap_masks["perp"],
            "perp",
        )
    )

    # Cross-market basis in basis points

    basis = 10_000 * (
        np.log(perp_mid) - np.log(spot_mid)
    )

    # Headline targets: spot only

    targets = make_targets(
        grid,
        spot_mid,
        spot_bad,
    )

    frame = pd.DataFrame({
        "ts_local": grid,
        **spot_features,
        **perp_features,
        "basis_bps": basis,
        **targets,
    })

    return frame[
        ["ts_local"]
        + MODEL_FEATURES["M3"]
        + ["y5", "y30"]
    ]


def build_development_dataset(end_us):

    books = {}
    trades = {}
    gap_masks = {}

    for market, venue in VENUES.items():

        books[market] = build_book_grid(
            venue, end_us
        )

        trades[market] = build_trade_grid(
            venue, end_us
        )

        gaps = find_stream_gaps(
            venue,
            "bookTicker",
            end_us,
        )

        gap_masks[market] = gap_mask(
            books[market]["ts_local"],
            gaps,
        )

    return assemble_dataset(
        books, trades, gap_masks
    )


def common_valid_rows(frame, horizon):

    if horizon not in WINDOWS:
        raise ValueError("Invalid target horizon")

    required = (
        MODEL_FEATURES["M3"]
        + [f"y{horizon}"]
    )

    values = frame[required].to_numpy(dtype=float)

    return np.isfinite(values).all(axis=1)

