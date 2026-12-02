# telecom-timeseries-forecasting

Forecasting 5G network KPIs from a real testbed with simple baselines and the Chronos time
series foundation models (zero-shot, with covariates, and LoRA fine-tuned). Includes a
reproduction of the upstream TelecomTS forecasting benchmark and a check of its setup.

The data is **measured** on a 5G testbed (TelecomTS, Maatouk et al.). It was recorded
offline; nothing here forecasts a live network.

## Data and setup

| | |
|---|---|
| Dataset | TelecomTS: 21 continuous recordings without anomalies (stationary users in 3 zones with and without congestion, plus mobile users; file download, Twitch and YouTube traffic) |
| Targets | `TX_Bytes` (downlink volume), `PRB_Utilization_DL`, `DL_MCS`, `RSRP` |
| Covariates | `RX_Bytes`, `DL_BLER`, `UL_SNR`, `UL_MCS`, `PRBs_DL_Current`, `DL_NumberOfPackets` (past values only) |
| Split | each recording by **time**: first 70% train, next 10% validation, last 20% test; forecasts start only in the test part |
| Resolutions | 1 s: 2 min of context, forecast 30 s ahead. 100 ms: 51.2 s of context, forecast 1 s ahead |
| Test windows | 612 per target at 1 s, 1,260 per target at 100 ms (up to 60 per recording) |
| Metrics | MASE (1.0 = the in-sample one-step naive error), weighted quantile loss (WQL), coverage of the 80% interval, CPU time per window. 95% CIs resample whole recordings |

Models: last value, moving mean (window tuned on validation), a global ridge AR, AutoETS
(1 s only), Chronos-Bolt-small zero-shot, and Chronos-2 zero-shot, zero-shot with past
covariates, and LoRA fine-tuned (300 steps on the training part, 1 s only). The baselines get
prediction intervals from quantiles of their validation residuals.

## Results

### 1 s resolution (30 s ahead)

MASE, mean over test windows, with 95% CI:

| Model | TX_Bytes | PRB_Utilization_DL | RSRP | DL_MCS |
|---|---|---|---|---|
| Last value | 0.819 [0.61, 1.04] | 0.966 [0.68, 1.33] | 2.044 [1.49, 2.71] | 5.500 [2.34, 8.58] |
| Moving mean | 0.735 [0.54, 0.97] | 0.847 [0.57, 1.28] | 2.026 [1.48, 2.72] | **5.493** [2.69, 8.25] |
| Ridge AR (global) | 1.310 | 1.428 | 2.227 | 7.620 |
| AutoETS | 0.992 | 1.109 | 2.236 | 5.765 |
| Chronos-Bolt-small | 0.654 | 0.782 | 2.369 | 6.014 |
| Chronos-2 zero-shot | 0.660 | 0.820 | 1.859 | 6.570 |
| Chronos-2 + covariates | 0.633 | 0.762 | **1.812** | 6.115 |
| **Chronos-2 fine-tuned (LoRA)** | **0.594** [0.40, 0.79] | **0.713** [0.45, 1.11] | 1.822 | 5.542 |

* For **traffic volume and PRB load**, fine-tuned Chronos-2 has 27% and 26% lower error than
  the last value. Its WQL is about a third lower (TX_Bytes 0.051 vs 0.074).
* For **RSRP**, Chronos-2 is about 11% better than the last value, but the CIs overlap.
* For **MCS**, no model beats the last value or the moving mean. MCS jumps with link
  adaptation, and a 30 s horizon is beyond what its own history predicts.
* Fine-tuning helps over zero-shot on every target: about 10% on TX_Bytes and 13% on PRB load.
  It took 18 minutes on a laptop CPU.
* Past covariates give Chronos-2 a small gain at 1 s and cost 10× the inference time.

### 100 ms resolution (1 s ahead)

| Model | TX_Bytes | PRB_Utilization_DL | RSRP | DL_MCS | CPU ms / window |
|---|---|---|---|---|---:|
| Last value | 0.909 | 1.058 | **3.103** | **1.518** | 0.015 |
| Moving mean | 0.836 | 0.897 | 3.143 | 1.798 | 0.03 |
| Ridge AR (global) | 1.352 | 1.156 | 3.836 | 2.513 | 0.3 |
| Chronos-Bolt-small | 0.750 | 0.819 | 3.433 | 2.052 | 28 |
| **Chronos-2 zero-shot** | **0.699** | **0.809** | 3.310 | 1.648 | 110 |
| Chronos-2 + covariates | 0.720 | 0.821 | 3.248 | 1.649 | 1,569 |

The same pattern holds at 100 ms. Chronos-2 cuts error on traffic volume by 23% and on PRB
load by 24% vs the last value. For RSRP and MCS one second ahead, the last value is best, and
covariates do not help.

**Cost.** Chronos-2 takes 110 ms of CPU per 1 s forecast window, and 1.6 s with covariates,
so a per-UE, per-100 ms real-time loop is not feasible on a CPU. The baselines take
microseconds.

**Calibration.** At both resolutions, Chronos intervals for TX_Bytes and PRB load cover
77-84% (target 80%). For MCS, the intervals of all models except ridge AR are too wide
(91-98% coverage), because MCS takes few distinct values.

![WQL at 1 s](reports/figures/wql_1s.png)

Full tables (including WQL and coverage for every model) are in
[reports/summary.md](reports/summary.md).

## Reproducing the upstream TelecomTS forecasting task

`telefc reproduce-upstream` runs the authors' code (commit `bd244f9`) on the chunks their
forecasting task uses. Findings:

1. **The shipped configuration does not run.** The config sets the window to 128 steps, but
   every chunk is exactly 128 steps long, so preprocessing fails with
   `AssertionError: Sequence too short for given window_size`.
2. **The random split leaks time.** The data is cut into 12.8 s chunks from continuous
   recordings and split at random, so 84% of test chunks have a training chunk from the same
   recording right before or after them. This project splits each recording by time instead.
3. **Train and test are normalised separately.** Each split is z-scored with its own
   statistics, so test windows are scaled with statistics of the test data. Here the effect is
   small: the train and test means of every feature differ by at most 0.11 training standard
   deviations.
4. **With a valid window** (64 steps; their preprocessing, model and hyperparameters,
   3 epochs on 20,000 windows), their TimesNet reaches a one-step test MSE of 0.151 (z-scored
   units). The last value reaches 0.166 and predicting zero 1.036. TimesNet is 9% better than
   the last value, on a split where test chunks sit next to training data.

The authors' split is over all 32k chunks before filtering, and this reproduction splits the
956 forecasting chunks 80/20 with numpy, so the exact chunk assignment differs from theirs.

## Reproduce

```bash
pip install -e ".[dev]"
telefc fetch                                   # TelecomTS recordings (pinned revision)
telefc evaluate --resolution 1s --models naive,mean,ridge,ets,bolt,c2,c2cov,c2ft --finetune-steps 300
telefc evaluate --resolution 100ms --models naive,mean,ridge,bolt,c2,c2cov
git clone https://github.com/Ali-maatouk/TelecomTS data/upstream/TelecomTS   # checkout bd244f9
telefc reproduce-upstream --epochs 3 --max-train-windows 20000
telefc report                                  # reports/summary.md and figures
pytest -q
```

On a laptop CPU (16 threads) the full run took about 2.5 hours. Most of it is Chronos-2 with
covariates at 100 ms.

## Layout

```
src/telefc/data.py       loading TelecomTS, time split, MASE scale
src/telefc/windows.py    forecast windows and training pairs
src/telefc/models.py     baselines, AutoETS, Chronos-Bolt, Chronos-2 (zero-shot / covariates / LoRA)
src/telefc/metrics.py    MASE, pinball / WQL, coverage
src/telefc/evaluate.py   scoring and recording-level bootstrap
src/telefc/upstream.py   reproduction of the upstream benchmark
src/telefc/report.py     summary tables and figures
```

## License

Code: MIT ([LICENSE](LICENSE)). TelecomTS data (MIT) and the Chronos models (Apache-2.0) are
downloaded at run time ([ATTRIBUTION.md](ATTRIBUTION.md)).
