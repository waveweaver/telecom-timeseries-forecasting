"""Load TelecomTS recordings and split each one by time.

TelecomTS (A. Maatouk et al., MIT) publishes 33 continuous 10 Hz KPI recordings from a 5G
testbed. This project forecasts on the 21 recordings without anomalies:

* normal/stationary/Zone_{A,B,C}/{congestion,no_congestion}/{File,Twitch,YouTube}
* normal/mobile/{File,Twitch,YouTube}

Each recording is split by time: the first 70% trains, the next 10% validates, the last
20% tests. Forecast origins are only placed in the test part; a forecast's context may reach
back into earlier data, as it would in deployment, but no model ever sees test-period values
before predicting them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HF_REPO = "AliMaatouk/TelecomTS"
HF_REVISION = "1b3a88a440f4922edfcd1e230e42c003c0e13bdf"

# KPIs forecast in this project (names as in TelecomTS).
TARGETS = ["TX_Bytes", "PRB_Utilization_DL", "DL_MCS", "RSRP"]
# Other numeric KPIs, used as past covariates by Chronos-2.
COVARIATES = ["RX_Bytes", "DL_BLER", "UL_SNR", "UL_MCS", "PRBs_DL_Current",
              "DL_NumberOfPackets"]
SPLITS = (0.70, 0.80)  # train end, val end (fractions of each recording)


@dataclass
class Recording:
    name: str             # e.g. normal/stationary/Zone_A/congestion/File
    frame: pd.DataFrame   # numeric KPIs, one row per step
    step_s: float         # 0.1 (raw) or 1.0 (aggregated)

    @property
    def n(self) -> int:
        return len(self.frame)

    def bounds(self) -> tuple[int, int]:
        return int(self.n * SPLITS[0]), int(self.n * SPLITS[1])

    @property
    def app(self) -> str:
        return self.name.rsplit("/", 1)[-1]

    @property
    def condition(self) -> str:
        parts = self.name.split("/")
        return "mobile" if parts[1] == "mobile" else parts[3]


def recording_paths(root: Path) -> list[Path]:
    return sorted(p for p in root.glob("normal/**/raw/metrics.csv"))


def load_recording(path: Path, root: Path, resolution: str) -> Recording:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    num = df[TARGETS + COVARIATES].astype("float64")
    name = path.parent.parent.relative_to(root).as_posix()
    if resolution == "100ms":
        return Recording(name, num.reset_index(drop=True), 0.1)
    if resolution == "1s":
        # Byte and packet counters are summed per second; levels and ratios are averaged.
        num.index = df.timestamp
        sums = ["TX_Bytes", "RX_Bytes", "DL_NumberOfPackets"]
        agg = {c: ("sum" if c in sums else "mean") for c in num.columns}
        out = num.resample("1s").agg(agg).dropna().reset_index(drop=True)
        return Recording(name, out, 1.0)
    raise ValueError(resolution)


def load_all(root: Path, resolution: str) -> list[Recording]:
    paths = recording_paths(root)
    if not paths:
        raise FileNotFoundError(f"no normal/**/raw/metrics.csv under {root}; run `telefc fetch`")
    return [load_recording(p, root, resolution) for p in paths]


def naive_scale(y_train: np.ndarray) -> float:
    """MASE denominator: mean absolute one-step change over the training part."""
    d = np.abs(np.diff(y_train))
    s = float(d.mean()) if d.size else 0.0
    return s if s > 0 else 1.0


def fetch(root: Path) -> None:
    """Download the raw recordings at the pinned dataset revision."""
    import json
    import urllib.request

    api = f"https://huggingface.co/api/datasets/{HF_REPO}/tree/{HF_REVISION}?recursive=true"
    with urllib.request.urlopen(api) as r:
        files = [x["path"] for x in json.load(r)
                 if x["type"] == "file" and "/raw/" in x["path"]]
    for f in files:
        dest = root / f
        if dest.exists() and dest.stat().st_size > 0:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}/{f}"
        urllib.request.urlretrieve(url, dest)
    print(f"{len(files)} raw files under {root} at revision {HF_REVISION[:10]}")
