"""Forecast windows: (context, future) pairs cut from the time-split recordings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Recording, naive_scale

SETTINGS = {
    # resolution: (context length, horizon)
    "100ms": (512, 10),   # 51.2 s of history, forecast the next 1 s
    "1s": (120, 30),      # 2 min of history, forecast the next 30 s
}


@dataclass
class Window:
    recording: str
    target: str
    origin: int
    context: np.ndarray            # shape (C,)
    future: np.ndarray             # shape (H,)
    covariates: dict[str, np.ndarray]  # past covariates, each shape (C,)
    scale: float                   # MASE denominator from the training part


def make_windows(recs: list[Recording], targets: list[str], covariates: list[str],
                 resolution: str, part: str = "test", max_per_rec: int = 60) -> list[Window]:
    """Non-overlapping forecast origins inside ``part`` ("val" or "test") of each recording,
    evenly thinned to at most ``max_per_rec`` origins per recording."""
    C, H = SETTINGS[resolution]
    out: list[Window] = []
    for rec in recs:
        tr_end, va_end = rec.bounds()
        lo, hi = (tr_end, va_end) if part == "val" else (va_end, rec.n)
        origins = np.arange(max(lo, C), hi - H + 1, H)
        if origins.size > max_per_rec:
            origins = origins[np.linspace(0, origins.size - 1, max_per_rec).astype(int)]
        for t in targets:
            y = rec.frame[t].to_numpy()
            scale = naive_scale(y[:tr_end])
            for o in origins:
                cov = {c: rec.frame[c].to_numpy()[o - C:o]
                       for c in covariates + targets if c != t}
                out.append(Window(rec.name, t, int(o), y[o - C:o], y[o:o + H], cov, scale))
    return out


def training_pairs(recs: list[Recording], target: str, resolution: str, p: int,
                   stride: int, max_pairs: int, seed: int = 0):
    """(last p values, next H values) pairs from the TRAINING part of every recording."""
    _, H = SETTINGS[resolution]
    xs, ys = [], []
    for rec in recs:
        tr_end, _ = rec.bounds()
        y = rec.frame[target].to_numpy()
        for o in range(p, tr_end - H + 1, stride):
            xs.append(y[o - p:o])
            ys.append(y[o:o + H])
    x, yy = np.array(xs), np.array(ys)
    if len(x) > max_pairs:
        idx = np.random.default_rng(seed).choice(len(x), max_pairs, replace=False)
        x, yy = x[idx], yy[idx]
    return x, yy
