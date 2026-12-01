"""Reproduce the forecasting task of the upstream TelecomTS benchmark and check its setup.

Runs the authors' own code (github.com/Ali-maatouk/TelecomTS @ bd244f9, cloned to
data/upstream/TelecomTS) on the chunks their forecasting task uses: the anomalous,
non-jamming 128-step chunks (anomalous/synthetic/*). Findings it measures:

1. With the shipped configuration (seq_len = 128) the forecasting preprocessing fails:
   make_sliding_windows asserts T > window_size, and every chunk has T = 128.
2. Only anomalous chunks are forecast (non-anomalous ones are skipped).
3. The split is random over 12.8 s chunks cut from continuous recordings, so most test chunks
   have a training chunk from the same recording immediately before or after them.
4. Train and test windows are each z-scored with their own statistics.

Then it trains their TimesNet forecaster with a valid window (seq_len 64), using their
preprocess / prepare code and hyperparameters, and compares its one-step test MSE with a
last-value forecast in the same normalised units.

The upstream split uses ``datasets.train_test_split`` over all 32k chunks before filtering;
here the forecasting subset is split 80/20 with the same seed via numpy, so the exact
assignment of chunks differs from the authors' run.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


def load_chunks(chunk_root: Path) -> list[dict]:
    data = []
    for f in sorted(chunk_root.glob("anomalous/synthetic/**/chunked.jsonl")):
        rec = f.parent.parent.relative_to(chunk_root).as_posix()
        for line in f.open(encoding="utf-8"):
            d = json.loads(line)
            d["_recording"] = rec
            data.append(d)
    return data


def adjacency_leakage(train: list[dict], test: list[dict], tol_s: float = 1.0) -> float:
    """Share of test chunks with a training chunk from the same recording that ends within
    ``tol_s`` seconds before it starts, or starts within ``tol_s`` after it ends."""
    def span(d):
        return pd.Timestamp(d["start_time"]), pd.Timestamp(d["end_time"])

    by_rec: dict[str, list] = {}
    for d in train:
        by_rec.setdefault(d["_recording"], []).append(span(d))
    hit = 0
    for d in test:
        s, e = span(d)
        for ts, te in by_rec.get(d["_recording"], []):
            if abs((s - te).total_seconds()) <= tol_s or abs((ts - e).total_seconds()) <= tol_s:
                hit += 1
                break
    return hit / max(1, len(test))


def run(upstream_src: Path, chunk_root: Path, out: Path, epochs: int = 5,
        seed: int = 42, max_train_windows: int = 60_000) -> dict:
    import torch
    import yaml

    sys.path.insert(0, str(upstream_src / "src"))
    from utils.data_utils import preprocess  # upstream code
    from utils.train_utils import prepare  # upstream code

    cfg = yaml.safe_load((upstream_src / "configs" / "config.yaml").read_text())
    cfg["task_type"] = "forecasting"
    cfg["encoder_type"] = "TimesNet"
    report: dict = {"upstream_commit": "bd244f97c4c185badd0926925291e027d9340c53"}

    data = load_chunks(chunk_root)
    used = [d for d in data if d["anomalies"]["exists"] and d["anomalies"]["type"] != "Jamming"]
    report["chunks_in_files"] = len(data)
    report["chunks_used_for_forecasting"] = len(used)

    # 1. shipped configuration
    try:
        preprocess(used[:4], "forecasting", cfg["TimesNet_model"]["seq_len"])
        report["shipped_config_runs"] = True
    except AssertionError as exc:
        report["shipped_config_runs"] = False
        report["shipped_config_error"] = f"AssertionError: {exc}"

    # 3. split and leakage
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(used))
    n_test = int(0.2 * len(used))
    test = [used[i] for i in idx[:n_test]]
    train = [used[i] for i in idx[n_test:]]
    report["test_chunks_adjacent_to_a_train_chunk"] = adjacency_leakage(train, test)

    # 4 + TimesNet with a valid window
    seq_len = 64
    cfg["TimesNet_model"]["seq_len"] = seq_len
    cfg["TimesNet_model"]["pred_len"] = 0
    random_state = np.random.default_rng(seed)
    torch.manual_seed(seed)
    X_tr, y_tr = preprocess(train, "forecasting", seq_len)
    X_te, y_te = preprocess(test, "forecasting", seq_len)
    # Their preprocess z-scores each set with its own statistics. Undo that for the test set
    # to measure how far the two normalisations disagree.
    raw_tr = np.concatenate([_raw(train, seq_len)], axis=0)
    raw_te = np.concatenate([_raw(test, seq_len)], axis=0)
    mu_tr, mu_te = raw_tr.mean(axis=(0, 2)), raw_te.mean(axis=(0, 2))
    sd_tr = raw_tr.std(axis=(0, 2))
    sd_tr[sd_tr == 0] = 1.0
    report["max_abs_mean_shift_in_train_sd_units"] = float(np.max(np.abs(mu_te - mu_tr) / sd_tr))

    if len(X_tr) > max_train_windows:
        keep = random_state.choice(len(X_tr), max_train_windows, replace=False)
        X_tr, y_tr = X_tr[keep], y_tr[keep]
    report["train_windows"], report["test_windows"] = int(len(X_tr)), int(len(X_te))

    torch.set_num_threads(4)
    model, head, _, loader, optim, crit = prepare(cfg, X_tr, y_tr)
    t0 = time.perf_counter()
    losses = []
    for _ in range(epochs):
        model.train()
        head.train()
        ep = []
        for xb, yb in loader:
            optim.zero_grad()
            loss = crit(head(model(xb.permute(0, 2, 1))), yb)
            loss.backward()
            optim.step()
            ep.append(loss.item())
        losses.append(float(np.mean(ep)))
    report["train_seconds"] = time.perf_counter() - t0
    report["train_loss_per_epoch"] = losses

    model.eval()
    head.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_te), 512):
            xb = torch.tensor(X_te[i:i + 512]).permute(0, 2, 1)
            preds.append(head(model(xb)).numpy())
    pred = np.concatenate(preds)
    report["timesnet_test_mse"] = float(np.mean((pred - y_te) ** 2))
    # Last-value forecast in the same normalised units: x[:, :, -1] predicts y.
    report["last_value_test_mse"] = float(np.mean((X_te[:, :, -1] - y_te) ** 2))
    report["zero_forecast_test_mse"] = float(np.mean(y_te ** 2))  # predicting the mean

    out.mkdir(parents=True, exist_ok=True)
    (out / "upstream_reproduction.json").write_text(json.dumps(report, indent=2))
    return report


def _raw(chunks: list[dict], seq_len: int) -> np.ndarray:
    """Un-normalised sliding windows, built the same way as the upstream preprocess."""
    from utils.data_utils import make_sliding_windows, protocol_map

    rows = []
    for item in chunks:
        row = []
        for key, values in item["KPIs"].items():
            row.append([protocol_map.get(v, 2) for v in values]
                       if key in ("UL_Protocol", "DL_Protocol") else values)
        rows.append(np.array(row, dtype=np.float32))
    x, _ = make_sliding_windows(np.stack(rows), window_size=seq_len)
    return x
