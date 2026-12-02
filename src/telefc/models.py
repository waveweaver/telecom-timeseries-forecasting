"""Forecasters. Every model returns quantiles of shape (n_windows, 9, H) for QUANTILES;
the median (index 4) is the point forecast.

Point models (naive, moving mean, ridge AR) get their quantiles from their own residuals on
the validation windows, scaled per window by the recording's MASE scale - a standard
empirical calibration, so probabilistic scores compare like with like.
"""

from __future__ import annotations

import time

import numpy as np

from .metrics import QUANTILES
from .windows import SETTINGS, Window, training_pairs

CHRONOS_REVISIONS = {
    "amazon/chronos-bolt-small": "772f3d25d38aec6d914c8949dab4462e2d46f5d8",
    "amazon/chronos-2": "29ec3766d36d6f73f0696f85560a422f50e8498c",
}


class Forecaster:
    name = "base"
    #: seconds of wall time per window for the last predict() call
    seconds_per_window = float("nan")

    def fit(self, recs, resolution, val_windows):  # noqa: B027 - optional hook
        pass

    def predict(self, windows: list[Window]) -> np.ndarray:
        t0 = time.perf_counter()
        out = self._predict(windows)
        self.seconds_per_window = (time.perf_counter() - t0) / max(1, len(windows))
        return out

    def _predict(self, windows):
        raise NotImplementedError


class _ResidualCalibrated(Forecaster):
    """Adds empirical quantiles from validation residuals (per target, per horizon step)."""

    def point(self, windows: list[Window]) -> np.ndarray:
        raise NotImplementedError

    def calibrate(self, val_windows: list[Window]) -> None:
        pts = self.point(val_windows)
        self._resid: dict[str, np.ndarray] = {}
        for t in {w.target for w in val_windows}:
            idx = [i for i, w in enumerate(val_windows) if w.target == t]
            r = np.stack([(val_windows[i].future - pts[i]) / val_windows[i].scale for i in idx])
            self._resid[t] = np.quantile(r, QUANTILES, axis=0)  # (9, H)

    def _predict(self, windows):
        pts = self.point(windows)
        return np.stack([pts[i][None, :] + w.scale * self._resid[w.target]
                         for i, w in enumerate(windows)])


class Naive(_ResidualCalibrated):
    name = "naive (last value)"

    def fit(self, recs, resolution, val_windows):
        self.calibrate(val_windows)

    def point(self, windows):
        return np.stack([np.full(w.future.shape, w.context[-1]) for w in windows])


class MovingMean(_ResidualCalibrated):
    """Mean of the last k values; k chosen per target on the validation windows."""

    name = "moving mean"
    candidates = (2, 5, 10, 30, 100)

    def fit(self, recs, resolution, val_windows):
        self.k: dict[str, int] = {}
        for t in {w.target for w in val_windows}:
            ws = [w for w in val_windows if w.target == t]
            err = {k: np.mean([np.mean(np.abs(w.future - w.context[-k:].mean())) / w.scale
                               for w in ws]) for k in self.candidates}
            self.k[t] = min(err, key=err.get)
        self.calibrate(val_windows)

    def point(self, windows):
        return np.stack([np.full(w.future.shape, w.context[-self.k[w.target]:].mean())
                         for w in windows])


class RidgeAR(_ResidualCalibrated):
    """Global direct multi-horizon linear autoregression per target.

    Inputs: the last p values divided by their mean absolute value (so recordings with very
    different byte rates share one model); output: the next H values on the same scale.
    The scale has a floor (10% of the median training-context scale): many KPIs here are
    zero-inflated, and dividing an almost-all-zero context by its tiny mean would blow up
    both the inputs and the targets."""

    name = "ridge AR (global)"

    def __init__(self, p: int = 64, alpha: float = 1.0):
        self.p, self.alpha = p, alpha

    def fit(self, recs, resolution, val_windows):
        from sklearn.linear_model import Ridge

        self.models, self.floor = {}, {}
        _, H = SETTINGS[resolution]
        for t in {w.target for w in val_windows}:
            x, y = training_pairs(recs, t, resolution, self.p, stride=max(1, H // 2),
                                  max_pairs=200_000)
            raw = np.abs(x).mean(axis=1)
            self.floor[t] = 0.1 * float(np.median(raw[raw > 0])) if (raw > 0).any() else 1.0
            s = np.maximum(raw, self.floor[t])[:, None]
            self.models[t] = Ridge(alpha=self.alpha).fit(x / s, y / s)
        self.calibrate(val_windows)

    def point(self, windows):
        out = []
        for w in windows:
            x = w.context[-self.p:]
            s = max(float(np.abs(x).mean()), self.floor[w.target])
            out.append(self.models[w.target].predict((x / s)[None, :])[0] * s)
        return np.stack(out)


class ETS(Forecaster):
    """statsforecast AutoETS fitted on each context; quantiles from its prediction intervals.

    Restricted to additive errors and no seasonality (model "AZN": additive error, trend
    chosen by AICc). With multiplicative errors allowed, AutoETS picked models whose
    intervals diverged on zero-inflated series (weighted quantile loss ~1e80 in a trial run).
    """

    name = "AutoETS"

    def _predict(self, windows):
        from statsforecast.models import AutoETS

        levels = [20, 40, 60, 80]
        out = []
        for w in windows:
            H = len(w.future)
            try:
                f = AutoETS(model="AZN", season_length=1).forecast(y=w.context.astype(float), h=H,
                                                      level=levels)
                q = [f[f"lo-{lv}"] for lv in reversed(levels)] + [f["mean"]] + \
                    [f[f"hi-{lv}"] for lv in levels]
            except Exception:  # degenerate context (e.g. constant): fall back to last value
                q = [np.full(H, w.context[-1])] * 9
            out.append(np.stack(q))
        return np.stack(out)


class ChronosBolt(Forecaster):
    def __init__(self, model_id: str = "amazon/chronos-bolt-small", batch: int = 128):
        self.model_id, self.batch = model_id, batch
        self.name = f"{model_id.split('/')[-1]} (zero-shot)"

    def fit(self, recs, resolution, val_windows):
        import torch
        from chronos import ChronosBoltPipeline

        torch.set_num_threads(4)
        self.pipe = ChronosBoltPipeline.from_pretrained(
            self.model_id, revision=CHRONOS_REVISIONS.get(self.model_id), device_map="cpu",
            dtype=torch.float32)

    def _predict(self, windows):
        import torch

        out = []
        for i in range(0, len(windows), self.batch):
            chunk = windows[i:i + self.batch]
            ctx = [torch.tensor(w.context, dtype=torch.float32) for w in chunk]
            q, _ = self.pipe.predict_quantiles(ctx, prediction_length=len(chunk[0].future),
                                               quantile_levels=list(QUANTILES))
            out.append(q.numpy().transpose(0, 2, 1))  # (n, H, 9) -> (n, 9, H)
        return np.concatenate(out)


class Chronos2(Forecaster):
    """Chronos-2: zero-shot univariate, zero-shot with past covariates, or after fine-tuning."""

    def __init__(self, covariates: bool = False, finetune_steps: int = 0, batch: int = 64,
                 lora: bool = True, seed: int = 0):
        self.covariates, self.finetune_steps, self.batch = covariates, finetune_steps, batch
        self.lora, self.seed = lora, seed
        mode = "fine-tuned" if finetune_steps else "zero-shot"
        self.name = f"chronos-2 ({mode}{', + covariates' if covariates else ''})"

    def fit(self, recs, resolution, val_windows):
        import torch
        from chronos import Chronos2Pipeline

        torch.set_num_threads(4)
        torch.manual_seed(self.seed)
        self.pipe = Chronos2Pipeline.from_pretrained(
            "amazon/chronos-2", revision=CHRONOS_REVISIONS["amazon/chronos-2"],
            device_map="cpu", dtype=torch.float32)
        if self.finetune_steps:
            C, H = SETTINGS[resolution]
            targets = sorted({w.target for w in val_windows})
            # Training data: the training part of every recording, one series per target.
            train = [{"target": r.frame[t].to_numpy()[:r.bounds()[0]].astype(np.float32)}
                     for r in recs for t in targets]
            t0 = time.perf_counter()
            self.pipe = self.pipe.fit(
                inputs=train, prediction_length=H, context_length=C,
                finetune_mode="lora" if self.lora else "full", learning_rate=1e-4,
                num_steps=self.finetune_steps, batch_size=32, disable_data_parallel=True,
                remove_printer_callback=True, output_dir=f"models/chronos2-{resolution}")
            self.finetune_seconds = time.perf_counter() - t0

    def _predict(self, windows):
        # Batch per target: each window's covariates exclude its own target KPI, and Chronos-2
        # requires every series in a batch to carry the same covariate names.
        out: list = [None] * len(windows)
        for tgt in sorted({w.target for w in windows}):
            idx = [i for i, w in enumerate(windows) if w.target == tgt]
            for j in range(0, len(idx), self.batch):
                part = idx[j:j + self.batch]
                items = []
                for i in part:
                    w = windows[i]
                    item = {"target": w.context.astype(np.float32)}
                    if self.covariates:
                        item["past_covariates"] = {k: v.astype(np.float32)
                                                   for k, v in w.covariates.items()}
                    items.append(item)
                q, _ = self.pipe.predict_quantiles(
                    items, prediction_length=len(windows[part[0]].future),
                    quantile_levels=list(QUANTILES))
                for i, x in zip(part, q, strict=True):  # each x: (1 variate, H, 9)
                    out[i] = x[0].numpy().T
        return np.stack(out)
