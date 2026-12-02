# Attribution

## Data

TelecomTS, by A. Maatouk et al.: Hugging Face dataset
[`AliMaatouk/TelecomTS`](https://huggingface.co/datasets/AliMaatouk/TelecomTS), revision
`1b3a88a440f4922edfcd1e230e42c003c0e13bdf`, MIT license. It contains KPI recordings from a 5G
testbed at 10 Hz. `telefc fetch` downloads the recordings at run time. They are not stored in
this repository. Only per-window error scores (`reports/results/windows_*.csv.gz`) are
committed.

## Upstream code

The reproduction runs the authors' benchmark code,
[github.com/Ali-maatouk/TelecomTS](https://github.com/Ali-maatouk/TelecomTS) at commit
`bd244f97c4c185badd0926925291e027d9340c53`, from a local clone in `data/upstream/`. That
repository has no license file, so none of its code is copied here. `src/telefc/upstream.py`
imports it from the clone.

## Models

* Chronos-Bolt (small) and Chronos-2, by Amazon (Apache-2.0), loaded through the
  `chronos-forecasting` package at the pinned revisions in `src/telefc/models.py`.
* AutoETS from Nixtla `statsforecast` (Apache-2.0).

## What is new in this repository

* The time-based split of each recording (train / validation / test by time), forecast
  windows at two resolutions, and the seasonal-naive MASE scaling.
* The baselines (last value, moving mean with a tuned window, global ridge AR) with
  quantiles calibrated on validation residuals.
* LoRA fine-tuning of Chronos-2 on the training part of the recordings, and the use of other
  KPIs as past covariates.
* The scoring (MASE, weighted quantile loss, 80% interval coverage, CPU time), with
  confidence intervals from resampling recordings.
* The checks of the upstream benchmark setup and the reproduction of its TimesNet forecaster
  against a last-value baseline.
