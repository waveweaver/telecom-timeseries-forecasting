"""Point and probabilistic forecast metrics."""

from __future__ import annotations

import numpy as np

QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def mase(y: np.ndarray, point: np.ndarray, scale: float) -> float:
    return float(np.mean(np.abs(y - point)) / scale)


def pinball(y: np.ndarray, q_pred: np.ndarray, q: float) -> np.ndarray:
    d = y - q_pred
    return np.maximum(q * d, (q - 1) * d)


def wql_parts(y: np.ndarray, quantiles: np.ndarray) -> tuple[float, float]:
    """Numerator and denominator of the weighted quantile loss (as used by GluonTS/Chronos):
    WQL = sum_q sum_t 2 * pinball_q / (len(Q) * sum_t |y|). Summed across windows before
    dividing, so windows with large values weigh more - the standard aggregate."""
    num = sum(float(np.sum(2 * pinball(y, quantiles[i], q))) for i, q in enumerate(QUANTILES))
    return num / len(QUANTILES), float(np.sum(np.abs(y)))


def coverage80(y: np.ndarray, quantiles: np.ndarray) -> float:
    lo, hi = quantiles[0], quantiles[-1]
    return float(np.mean((y >= lo) & (y <= hi)))
