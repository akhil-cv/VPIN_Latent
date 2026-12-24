# VPIN_Latent

Simplified VPIN/RFOI + Beta latent-state pipeline for NSE trades:
kdb trades -> 4 clocks x 3 intervals (12 series) -> BVC -> rolling
VPIN/RFOI -> per-series Beta latent AR(1) calibration -> one-step-ahead
predicted mean with 1-99% predictive variance bounds and signed
deviation/toxicity-candidate flags.

Methodology contract: `Skills.md`. Executable demo: `vpin_latent.ipynb`.

## Layout

Flat modules under `src/` (add `src` to `sys.path`, import directly):

| Module | Responsibility |
|---|---|
| `data.py` | File loaders + NSE kdb loading, canonical schema (`ts` UTC, `day`, `symbol`, `price`, `vol`, `trade_id`, `exchange`) |
| `clocks.py` | Calendar/transaction/volume/multifractal buckets at 1/5/15min, data-derived bucket targets |
| `bvc.py` | Bulk volume classification (past-only volatility, Normal/Student-t CDF) |
| `imbalance.py` | Rolling VPIN (volume clock) / RFOI (other clocks) |
| `beta_state.py` | Beta latent-state calibration + EKF filter, predictive bounds |
| `plots.py` | Price/imbalance/innovation panels |
| `pipeline.py` | `run_pipeline(config)` orchestration + `EXAMPLE_CONFIG` |

## Dependencies

```bash
pip install pandas numpy scipy matplotlib pyarrow
pip install pykx   # only for the kdb data source
```

## Prerequisites for the NSE kdb path

- kdb+ running on `localhost:5002` serving a `trades` table with columns
  `date, sym, tradeID, time, price, qty` (the setup used by
  `C:\GIT\VPIN\NSE_engine`).
- A Python environment with `pykx`. On this machine that is
  `C:\GIT\.venv` (kernelspec `git-3.12`); the notebook is configured with it.

## Notebook quickstart

Three aligned notebooks (same config source, same functions, same outputs;
only the compute split differs):

- `vpin_latent.ipynb` — combined single-symbol demo (staged sections).
- `vpin_latent_phase1_calibrate.ipynb` — **remote**: per-symbol
  `run_pipeline` (load + clocks + BVC + Stage-8 + Beta calibration on the
  first 5 trading days), plots disabled; writes the transferable
  `result/<TICKER>/` bundles. CLI equivalent: `python src/run.py --config
  config/nse_kdb.yaml --no-plots`.
- `vpin_latent_phase2_diagnostics.ipynb` — **local**: loads a Phase-1
  bundle for one ticker (`TICKER` variable; no kdb/`pykx` needed) into the
  same `beta_results`/`imbalance_results`/`bvc_results` objects and runs
  the identical diagnostic cells (returns KDE/PP-QQ, forecast evaluation,
  state/per-horizon/legacy plots).

All three read `config/nse_kdb.yaml` (common dates + symbol list); the
combined notebook's constants are pulled from the same file so results
agree across entry points.

## Script quickstart

```python
import sys
sys.path.insert(0, "src")
from copy import deepcopy
from pipeline import run_pipeline, EXAMPLE_CONFIG

config = deepcopy(EXAMPLE_CONFIG)   # source="kdb", RELIANCE Jan-2022 by default
results = run_pipeline(config)
print(results["data_summary"])
print({k: len(v) for k, v in results["beta_state"].items()})
```

File-based loading (CSV/Parquet, NSE or IEX) remains available via
`config["data"] = {"source": "file", "path": ..., "exchange": "NSE"|"IEX", ...}`.

## CLI quickstart

The notebook pipeline is also runnable end-to-end from the command line
(same `run_pipeline` code path, same outputs):

```powershell
python src/run.py --config config/nse_kdb.yaml
python src/run.py --symbols RELIANCE --start 03012022 --end 20012022 --out result/cli_run
python src/run.py --symbols RELIANCE,TCS --no-horizon-plots
```

`--config` accepts YAML (needs PyYAML) or JSON; without it,
`pipeline.EXAMPLE_CONFIG` is the base. Outputs mirror the notebook:
per-series buckets/BVC/imbalance/Beta parquets, state plots, per-horizon
forecast plots (36), return-distribution KDE/PP/QQ plots with
`return_distribution_stats.csv`, legacy VPIN plot, `forecast_evaluation.csv`,
validation experiments A–D (`validation/expA–expD.csv` via `save_validation`;
notebook §6 in combined/Phase-2),
`beta_parameters.json`, `run_summary.json`.

## Multi-stock configuration

`config/nse_kdb.yaml` holds shared `defaults:` (including the common
start/end dates for every stock) plus a `symbols:` list — the 50 tickers
copied from `C:\GIT\VPIN\NSE_engine\tickers.txt`. Per-symbol overrides
(start/end, calibration window, …) are optional nested keys; a VPIN-style
`tickers_file` list is also accepted. Each stock runs
independently (`result/<TICKER>/…`) via the notebook batch cell
(`RUN_ALL_SYMBOLS`) or `python src/run.py --config config/nse_kdb.yaml`
(`--symbols A,B` filters), with a top-level `result/manifest.json`
(ok/error per symbol; no-data tickers are skipped, not fatal).

## Configuration essentials

- **Intervals**: `clocks.intervals = ("1min", "5min", "15min")` crossed with
  the 4 clocks gives 12 series, each BVC-classified, rolled and
  Beta-calibrated **separately** (375/75/25 buckets per day).
- **Bucket targets**: `clocks.derive_bucket_params=True` derives
  trades-per-bucket and volume-per-bucket per symbol/interval from the
  first trading day only (VPIN method), held fixed for the entire run;
  multifractal keeps a 1min base grid and varies buckets-per-day.
- **Session**: 09:15-15:30 IST inclusive (= 03:45-10:00 UTC, 375 min/day).
- **Stage-8 threshold**: `imbalance.threshold_window=500`,
  `threshold_quantile=0.95`, `threshold_min_periods=100`,
  `threshold_mode="rolling"` (or `"expanding"`) add causal
  `flow_threshold`/`rfoi_threshold`, `abnormal_rfoi` flags and `event_id`
  episode numbers (VPIN Stage-8B style), computed per symbol × clock ×
  interval — flow extreme relative to the trailing 500 buckets, e.g.
  exogenous volume surges. The flow CDF keeps its own `cdf_window=50`.
- **Beta**: calibrate once on the first 5 trading days
  (`calibration_days_first: 5`; explicit dates also supported) using all
  valid observations (the `[a,b]` monitoring bounds never filter the
  calibration sample), then filter the rest out-of-sample with fixed
  parameters. Outputs include
  `predicted_mean`, block-anchor forecasts `fc_h1/fc_h5/fc_h15`
  (1/5/15 periods for every series; each horizon resets after its own
  block of actuals),
  `pred_q01/pred_q99` (1-99% predictive variance bounds, data only),
  `filtered_mean`, signed `deviation` plus per-horizon
  `deviation_h1/h5/h15`, `boundary_breach`,
  `deviation_breach`, `toxicity_candidate` + direction.

## Outputs

Under `config["output"]["root"]` (default `result/`):

```
result/
  data/trades.parquet
  <clock>_<interval>/buckets.parquet | bvc.parquet | imbalance.parquet | beta_state.parquet
  plots/<clock>_<interval>/...
  beta_parameters.json     # per-series calibrated parameters
  run_summary.json
```

## Interpretation

BVC buy/sell volume is an estimate, not aggressor-labelled flow. A
toxicity candidate is an abnormal-deviation flag for investigation, not
confirmed informed trading. `predicted_mean` is one-step-ahead (no current
observation used); `filtered_mean` uses the current observation and is not
a forecast. Plots show the mean forecast only (variance bounds remain in
the data outputs), use a gapless bucket axis with vertical day-boundary
lines, and include the classic legacy VPIN figure (`plot_legacy_vpin`:
Close + legacy mean-OI VPIN + past-only CDF). See `Skills.md` sections 7-9, 12 and 15.
