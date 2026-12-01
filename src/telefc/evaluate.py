"""Run every forecaster on the test windows and score it."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import COVARIATES, TARGETS, load_all
from .metrics import coverage80, mase, wql_parts
from .windows import make_windows


def score(model_name: str, windows, q: np.ndarray, seconds_per_window: float) -> pd.DataFrame:
    rows = []
    for w, qw in zip(windows, q, strict=True):
        num, den = wql_parts(w.future, qw)
        rows.append({"model": model_name, "recording": w.recording, "target": w.target,
                     "origin": w.origin, "mase": mase(w.future, qw[4], w.scale),
                     "wql_num": num, "wql_den": den, "cov80": coverage80(w.future, qw),
                     "sec_per_window": seconds_per_window})
    return pd.DataFrame(rows)


def run(root: Path, resolution: str, models, out: Path, max_per_rec: int = 60) -> pd.DataFrame:
    recs = load_all(root, resolution)
    val = make_windows(recs, TARGETS, COVARIATES, resolution, "val", max_per_rec)
    test = make_windows(recs, TARGETS, COVARIATES, resolution, "test", max_per_rec)
    print(f"[{resolution}] {len(recs)} recordings, {len(val)} val / {len(test)} test windows",
          flush=True)
    frames, meta = [], {}
    for m in models:
        m.fit(recs, resolution, val)
        q = m.predict(test)
        frames.append(score(m.name, test, q, m.seconds_per_window))
        meta[m.name] = {"sec_per_window": m.seconds_per_window,
                        "finetune_seconds": getattr(m, "finetune_seconds", None),
                        "moving_mean_k": getattr(m, "k", None)}
        print(f"[{resolution}] {m.name}: done ({m.seconds_per_window * 1e3:.2f} ms/window)",
              flush=True)
    df = pd.concat(frames, ignore_index=True)
    df["resolution"] = resolution
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"windows_{resolution}.csv.gz", index=False)
    (out / f"models_{resolution}.json").write_text(json.dumps(meta, indent=2, default=str))
    return df


def summarise(df: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Per (resolution, target, model): mean MASE with a 95% CI from resampling recordings,
    aggregate WQL, 80% interval coverage and inference time."""
    rng = np.random.default_rng(seed)
    rows = []
    for (res, tgt, model), g in df.groupby(["resolution", "target", "model"]):
        per_rec = g.groupby("recording").agg(m=("mase", "sum"), n=("mase", "size"))
        s, c = per_rec.m.to_numpy(), per_rec.n.to_numpy()
        w = rng.multinomial(len(s), np.full(len(s), 1 / len(s)), size=n_boot)
        boots = (w @ s) / (w @ c)
        rows.append({"resolution": res, "target": tgt, "model": model,
                     "windows": len(g), "mase": g.mase.mean(),
                     "mase_ci_lo": np.quantile(boots, 0.025),
                     "mase_ci_hi": np.quantile(boots, 0.975),
                     "wql": g.wql_num.sum() / g.wql_den.sum(),
                     "coverage80": g.cov80.mean(),
                     "ms_per_window": 1e3 * g.sec_per_window.iloc[0]})
    return pd.DataFrame(rows)
