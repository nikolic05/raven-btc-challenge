
import numpy as np


THRESHOLDS = {
    5: (0.5, 1.0, 2.0),
    30: (1.0, 2.0, 4.0),
}


def evaluate_predictions(y, yhat, horizon):

    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)

    if y.ndim != 1 or y.shape != yhat.shape:
        raise ValueError("Invalid prediction shapes")

    if len(y) == 0:
        raise ValueError("Empty evaluation sample")

    if not (
        np.isfinite(y).all()
        and np.isfinite(yhat).all()
    ):
        raise ValueError("Non-finite evaluation values")

    if horizon not in THRESHOLDS:
        raise ValueError("Invalid horizon")

    error = y - yhat

    sse = np.sum(error ** 2)
    zero_sse = np.sum(y ** 2)

    # 1. R² against zero prediction

    r2_zero = (
        1 - sse / zero_sse
        if zero_sse > 0 else np.nan
    )

    # 2. Root mean squared error

    rmse = np.sqrt(np.mean(error ** 2))

    # 3. Pearson information coefficient

    ic = np.nan

    if (
        len(y) > 1
        and np.ptp(y) > 0
        and np.ptp(yhat) > 0
    ):
        ic = np.corrcoef(y, yhat)[0, 1]

    metrics = {
        "n": len(y),
        "r2_zero": float(r2_zero),
        "ic": float(ic),
        "rmse_bps": float(rmse),
    }

    # 4. Directional accuracy and sensitivity

    for label, theta in zip(
        ["low", "main", "high"],
        THRESHOLDS[horizon],
    ):

        mask = np.abs(y) > theta

        correct = (
            np.sign(y[mask])
            == np.sign(yhat[mask])
        )

        metrics[f"theta_{label}"] = theta

        metrics[f"n_{label}"] = int(mask.sum())

        metrics[f"da_{label}"] = (
            float(correct.mean())
            if mask.any() else np.nan
        )

    return metrics

