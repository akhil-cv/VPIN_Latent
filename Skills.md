---
name: vpin-latent-research-pipeline
description: Reconstruct, run, validate, and extend the VPIN_Latent research pipeline for trade-flow imbalance, activity clocks, BVC estimation, rolling VPIN/RFOI, and Beta latent-state monitoring. Use when working in the VPIN_Latent repository or interpreting its methodology and outputs.
---

# VPIN_Latent — Agent Skill

## 1. Mission and operating principles

This skill defines the complete research workflow implemented by `VPIN_Latent`. Its purpose is to let an agent understand the motivation, reproduce the pipeline, validate each stage, and make controlled changes without silently changing the research question.

The project studies whether trade-volume imbalance contains persistent information about market activity and whether the observed imbalance departs abnormally from its expected latent level.

The pipeline is a **measurement and monitoring framework**. It does not, by itself:
- identify actual informed traders;
- classify individual trades using exchange aggressor-side labels;
- prove that an imbalance deviation is caused by informed trading;
- predict future prices;
- establish causal or permanent price impact;
- implement a fully specified Mandelbrot multifractal model.

A detected deviation is a **toxicity candidate** for subsequent investigation, not a confirmed toxic or informed order-flow event.

### Non-negotiable principles

1. Preserve the distinction between observed data, estimated BVC quantities, rolling imbalance metrics, and latent-state estimates.
2. Do not describe BVC buy/sell volume as actual buyer-initiated/seller-initiated volume. It is a bulk-volume estimate.
3. Use past-only information when estimating the volatility used by BVC. Do not introduce look-ahead bias.
4. Treat the first bucket of each symbol-day as having no valid previous bucket close. Its BVC split is neutral: 50% buy and 50% sell.
5. Use all valid observations in the configured Beta-model calibration date range. The monitoring interval `[a,b]` is not a calibration filter.
6. Calibrate model parameters once on the calibration sample, then filter sequentially. Do not recalibrate at every observation unless the research design is explicitly changed.
7. A boundary breach and a deviation breach are different events. Do not merge them.
8. Preserve positive and negative deviation direction.
9. Never claim that code has been validated merely because it imports or passes syntax checks.
10. Keep the implementation modular. Notebook and future CLI entry points must call the same functions.

---

## 2. Research question and conceptual structure

The main question is:

> Given an observed order-flow imbalance series, can a latent-state model describe its expected level and identify observations that deviate materially from that expected level?

The pipeline creates comparable imbalance observations under several time constructions:

- Calendar-time buckets;
- Transaction-count buckets;
- Fixed-volume buckets;
- One combined multifractal-inspired activity clock.

For each clock, BVC estimates buy and sell volume from the bucket return. Rolling imbalance metrics are then calculated. The Beta state-space model is applied to the resulting bounded `flow_imbalance` series.

The conceptual sequence is:

```text
Raw trades
   |
   v
Canonical trade data
   |
   v
Calendar / transaction / volume / multifractal-inspired clocks
   |
   v
OHLCV activity buckets
   |
   v
Bulk Volume Classification (BVC)
   |
   v
Buy volume, sell volume, signed imbalance, absolute imbalance
   |
   v
Rolling VPIN / RFOI
   |
   v
Beta observation model + latent AR(1) state
   |
   v
Predicted level, filtered level, deviations, breach flags
   |
   v
Diagnostics, plots, tables, and saved results
```

The different clocks are alternative measurement grids. They should not be interpreted as different trading strategies.

---

## 3. Repository architecture

The intended structure is flat under `src/`:

```text
VPIN_Latent/
├── README.md
├── vpin_latent.ipynb
├── src/
│   ├── data.py
│   ├── clocks.py
│   ├── bvc.py
│   ├── imbalance.py
│   ├── beta_state.py
│   ├── plots.py
│   └── pipeline.py
└── result/
```

Notebook import convention:

```python
import sys
sys.path.insert(0, "src")

from data import load_trades
from clocks import build_clocks
from bvc import run_bvc
from imbalance import run_imbalance
from beta_state import BetaStateConfig, fit_beta_state
from pipeline import run_pipeline, EXAMPLE_CONFIG
```

### Module responsibilities

| Module | Responsibility | Must not absorb |
|---|---|---|
| `data.py` | Load and standardise raw trade data | Clock construction or modelling |
| `clocks.py` | Construct time/activity buckets and OHLCV summaries | BVC classification |
| `bvc.py` | Estimate bulk buy/sell volume using return CDF | Rolling VPIN/RFOI |
| `imbalance.py` | Calculate rolling imbalance metrics | Latent-state calibration |
| `beta_state.py` | Calibrate and filter the Beta latent-state model | File loading or plotting |
| `plots.py` | Visualise price, observed imbalance, latent state, and flags | Re-estimation |
| `pipeline.py` | Orchestrate modules, persist results, and return outputs | Duplicate implementations of module logic |

Do not introduce a nested package structure unless the repository owner explicitly requests it. Do not move CLI argument parsing into the research functions. A future CLI should parse arguments/configuration and call `run_pipeline`.

---

## 4. Data contract and standardisation

### Canonical trade schema

After loading, downstream modules should work with a consistent schema:

| Column | Meaning |
|---|---|
| `ts` | Timestamp of the trade |
| `day` | Local trading date associated with the exchange |
| `symbol` | Instrument identifier |
| `price` | Trade price |
| `vol` | Trade quantity/volume |
| `trade_id` | Trade identifier, if available |
| `exchange` | Exchange/data-source label |

The exact raw column names vary by source. The loader should map source-specific names to the canonical names.

Examples of source mappings used in the project:

**NSE**
- price: `price`
- volume: `qty`
- symbol: `sym`
- trade identifier: `tradeID`
- date/time: `date`, `time`
- exchange timezone: `Asia/Kolkata`

**IEX**
- price: `price`
- volume: `size`
- symbol: `symbol`
- trade identifier: `trade_id`
- timestamp: `ts`
- exchange timezone: `America/New_York`

These are defaults, not universal guarantees. Inspect the actual input schema before changing mappings.

### Timestamp rules

- Preserve timezone awareness.
- Derive `day` in the relevant exchange timezone, not by blindly taking the UTC date.
- Integer epoch timestamps require an explicit unit: seconds, milliseconds, microseconds, or nanoseconds.
- Never infer an epoch unit solely from a column name.
- Sort trades by symbol and timestamp before aggregation.
- Check duplicate timestamps and trade IDs, but do not silently remove records without documenting the rule.
- Validate price and volume types and reject or explicitly handle non-positive prices and invalid volumes.

### Session filtering

Session filters are optional and must be configured in the exchange's local timezone. Avoid assuming that every dataset uses the same market hours. If a dataset already contains a filtered session, document that fact rather than applying a second incompatible filter.

### Data validation checklist

Before constructing clocks, report:
- row count;
- number of symbols;
- first and last timestamps;
- timezone;
- number of trading days per symbol;
- missing values in required columns;
- duplicate trade IDs, if available;
- non-positive prices;
- negative or zero volumes;
- timestamp ordering;
- volume and price summary statistics.

Do not continue silently if the required columns are missing.

### NSE kdb+ source

`data.py` also loads NSE trades directly from a local kdb+ process (`connect_kdb`, `get_kdb_trades`, `load_nse_trades_kdb`), ported from `C:\GIT\VPIN\NSE_engine\run_nse_analysis.py`. Essentials: `pykx` imported lazily; q symbol literals use `` `$"TICKER" `` (required for `BAJAJ-AUTO`/`M&M`); config dates are `ddmmyyyy` converted to q `yyyy.mm.dd`; timestamps are built as `pd.to_datetime(date) + time` (pykx returns timedelta times — string concatenation silently yields NaT) localized `Asia/Kolkata` then converted to UTC; session filter 09:15-15:30 IST inclusive (= 03:45-10:00 UTC in the VPIN engine). The notebook kernelspec must point at an environment with `pykx` (here `git-3.12` = `C:\GIT\.venv`); a generic `python3` kernelspec without `pykx` will fail at connect time. File-based loading remains the fallback (`source="file"`).

---

## 5. Activity-clock construction

`clocks.py` constructs four clock variants. Each output should use a common bucket schema:

```text
symbol
day
clock
bucket_no
bucket_start
bucket_end
open
high
low
close
volume
n_trades
duration_seconds
```

### 5.1 Calendar clock

Trades are grouped into fixed calendar-time intervals.

Purpose:
- establish a conventional time-based baseline;
- preserve the relationship between clock time and observed activity;
- provide a benchmark for activity-time transformations.

Important:
- define interval boundaries explicitly;
- ensure bucket numbering is consistent within symbol-day;
- document whether empty intervals are omitted or retained;
- do not accidentally carry prices across days.

**Multi-interval construction (current design).** Clocks are built at every configured interval — default `("1min", "5min", "15min")` — crossed with all four clock types, giving 12 series keyed `<clock>_<interval>` (e.g. `volume_15min`), each carried independently through BVC, rolling imbalance and Beta calibration. Intervals-per-day are 375/75/25 for a 375-minute NSE session. Transaction/volume targets are derived per symbol and interval from the **first trading day only** (totals ÷ intervals-per-day, the VPIN data-derived method) and that day-1 sizing is then held fixed for the entire run/load unless explicit targets are configured, in which case 1-minute targets are scaled by interval length. The multifractal clock keeps its 1-minute base grid at every interval (so scales 1/5/15 retain their minute meaning) and only its `buckets_per_day` changes (375/75/25).

### 5.2 Transaction clock

Buckets are formed after a configured number of transactions.

Purpose:
- make each bucket contain approximately the same number of trades;
- allow elapsed calendar duration to vary with trading intensity.

Implementation principle:
- do not split an individual trade;
- if the next trade causes a bucket to exceed its target, the bucket may overshoot;
- record actual `n_trades` and duration rather than pretending every bucket has exactly the target count.

### 5.3 Volume clock

Buckets are formed after a configured cumulative traded-volume target.

Purpose:
- make buckets represent approximately equal traded volume;
- this is the clock used for the canonical VPIN-style construction in this project.

Implementation principle:
- do not split a trade;
- a bucket may overshoot the target volume;
- record actual bucket volume;
- do not relabel transaction-clock results as VPIN merely because they use a rolling imbalance formula.

### 5.4 Combined multifractal-inspired clock

The project uses one combined activity clock, not a collection of separately named MF variants.

Intended construction:
1. Start from a regular base-time grid.
2. Calculate activity proxies at multiple trailing scales.
3. Normalise each scale by its within-day mean.
4. Combine the normalised scale measures with equal arithmetic weights.
5. Accumulate the combined activity measure to create activity-time buckets.

The default conceptual scales previously used were `(1, 5, 15)` with a base interval such as `1min`. The exact parameters must remain configurable.

Interpretation:
- this is a multifractal-inspired activity-time transformation;
- it is not a calibrated Mandelbrot multifractal model;
- do not claim multifractal scaling has been empirically established merely because multiple scales are combined.

### Clock validation

For each clock and symbol-day, check:
- bucket ordering and non-overlap;
- no bucket crosses a trading day;
- total bucket volume equals the source trade volume included in that day;
- total `n_trades` equals the included source trade count;
- OHLC values agree with the trades assigned to each bucket;
- `duration_seconds` is non-negative;
- transaction/volume targets are respected up to expected whole-trade overshoot;
- activity-time buckets are monotonic and have sensible durations;
- no accidental duplicate or missing trade assignment.

For a clock transformation, inspect both the bucket sequence and the distribution of elapsed calendar durations. A monotonically increasing bucket number alone does not establish a sensible clock.

---

## 6. Bulk Volume Classification (BVC)

### Purpose

BVC estimates the fraction of a bucket's volume that is buy-side and sell-side using the bucket's price change and an assumed return distribution.

It is a bulk-volume allocation method. It does not identify the aggressor side of each individual trade.

### Return calculation

For bucket \(t\), calculate the close-to-close return within the same symbol and trading day:

\[
r_t = \frac{C_t-C_{t-1}}{C_{t-1}}
\]

The first bucket of each symbol-day has no previous close and therefore has no valid return.

### Past-only volatility standardisation

Standardise the return using a rolling volatility estimate based only on information available before the current bucket:

\[
z_t = \frac{r_t}{\widehat{\sigma}_{t,\mathrm{past}}}
\]

The volatility estimate must be shifted so that the current return is not used to estimate its own scaling volatility. The rolling window and minimum observations must be configurable.

If the volatility estimate is unavailable or not usable, the implementation should use the specified neutral fallback rather than produce an unbounded or invalid classification.

### CDF choices

The project supports two CDF choices:

1. **Normal CDF** — default.
2. **Student-t CDF** — alternative, with configurable degrees of freedom.

The selected CDF is applied to the standardised return:

\[
p_t^{buy}=F(z_t)
\]

\[
p_t^{sell}=1-F(z_t)
\]

For bucket volume \(V_t\):

\[
B_t=V_t p_t^{buy},\qquad S_t=V_t p_t^{sell}
\]

where:
- \(B_t\) is estimated buy volume;
- \(S_t\) is estimated sell volume.

For the first bucket of each symbol-day:

\[
p_t^{buy}=p_t^{sell}=0.5
\]

### BVC outputs

Retain, at minimum:
- return;
- past-only volatility estimate;
- standardised return;
- buy fraction;
- sell fraction;
- estimated buy volume;
- estimated sell volume;
- signed imbalance;
- absolute imbalance;
- selected CDF/method metadata where useful.

Signed imbalance:

\[
OI_t=B_t-S_t
\]

Absolute imbalance:

\[
|OI_t|=|B_t-S_t|
\]

### BVC validation

Check:
- buy fraction is in `[0,1]`;
- sell fraction is in `[0,1]`;
- buy fraction plus sell fraction equals one, within numerical tolerance;
- buy volume plus sell volume equals bucket volume;
- first bucket of each day is neutral;
- CDF method changes only the allocation rule, not the underlying bucket data;
- no future return or volatility information enters the current classification;
- extreme standardised returns produce sensible fractions;
- normal and Student-t alternatives are compared on the same bucket sample.

Do not call BVC estimates “observed buyer-initiated volume” or “actual order flow”.

---

## 7. Rolling imbalance: VPIN and RFOI

`imbalance.py` transforms BVC outputs into rolling imbalance measures.

The principal ratio is:

\[
I_t =
\frac{\sum_{j\in W_t}|B_j-S_j|}
     {\sum_{j\in W_t}V_j}
\]

where \(W_t\) is the configured rolling window.

This is bounded between zero and one when the component volumes are valid.

### Naming convention

- For the fixed-volume clock, label the metric VPIN-style VPIN.
- For calendar, transaction, and multifractal-inspired clocks, label the equivalent metric RFOI or rolling flow-imbalance measure.
- The same algebraic formula does not make every clock's measure canonical VPIN.

### Window and reset rules

The rolling window, minimum periods, and daily reset behaviour must be explicit configuration choices.

If `reset_daily=True`, each symbol-day starts a fresh rolling window. This means a day with fewer observations than `min_periods` may have no valid imbalance observations.

If `reset_daily=False`, the rolling window may continue across day boundaries. This is a different measurement choice and must be documented.

### Validation

Check:
- values are in `[0,1]`;
- numerator and denominator are non-negative;
- denominator is positive for valid outputs;
- rolling windows contain the intended number of observations;
- warm-up NaNs are expected and documented;
- daily reset behaviour matches configuration;
- volume-clock VPIN and non-volume-clock RFOI labels are correct.

Do not fill warm-up NaNs with zero. Zero means no imbalance, whereas NaN means the metric is not yet estimable.

**Stage-8 rolling threshold (additive).** `imbalance.py` emits the VPIN Stage-8B abnormality threshold per symbol (daily-reset behaviour follows the imbalance `reset_daily` setting), thus independently per symbol × clock × interval: `flow_threshold`/`rfoi_threshold` is the configurable quantile (default 0.95) of preceding `flow_imbalance` values over `threshold_window` (default 500, `threshold_min_periods=100`) in `rolling` mode, or all preceding values in `expanding` mode — always causal via `shift(1)`. `high_flow`/`abnormal_rfoi = flow_imbalance > flow_threshold`, and `event_id` numbers contiguous exceedance episodes per group. By construction roughly 5% of valid buckets exceed it; it flags flow extreme *relative to the recent regime*, which is how exogenous volume surges (high absolute volume unrelated to informed flow) are captured without a fixed absolute threshold. It is a distinct concept from the Beta deviation breach (§8.8) and does not by itself define a toxicity candidate. Warm-up is bucket-count based: 500 buckets ≈ 1.3 trading days at 1-min but ~20 days at 15-min, so valid-threshold counts must be reported per series before comparing intervals. The module also emits legacy diagnostics `vpin_mean_oi` (unweighted rolling mean of per-bucket |buy−sell|/volume) and `flow_cdf_normal` (past-only normal CDF of `flow_imbalance` over its own decoupled `cdf_window`, default 50), ported from VPIN Stage 3.

---

## 8. Beta latent-state model

### 8.1 Objective

The Beta state-space model estimates a latent expected level of the observed bounded imbalance series and monitors deviations from that expected level.

It is not designed primarily as a forecasting model. Its main purpose is to identify abnormal deviations relative to a latent baseline.

The observation is:

\[
y_t=\texttt{flow\_imbalance}_t,\qquad 0\leq y_t\leq1
\]

### 8.2 Observation model

Use a Beta distribution with a logistic latent mean:

\[
y_t\mid x_t \sim
\operatorname{Beta}(\phi\mu_t,\phi(1-\mu_t))
\]

\[
\mu_t=\operatorname{logistic}(x_t)
=\frac{1}{1+\exp(-x_t)}
\]

where:
- \(x_t\) is the latent state;
- \(\mu_t\) is the conditional expected imbalance;
- \(\phi>0\) is the concentration parameter.

The Beta parameters are:
- \(\alpha_t=\phi\mu_t\);
- \(\beta_t=\phi(1-\mu_t)\).

Higher concentration implies lower conditional observation variance around the mean, all else equal.

### 8.3 Latent transition model

The latent state follows an AR(1)-type process:

\[
x_t=c+\rho(x_{t-1}-c)+\eta_t
\]

\[
\eta_t\sim N(0,q)
\]

where:
- \(c\) is the long-run latent-state level;
- \(\rho\) controls persistence;
- \(q\) is latent-state innovation variance.

This is a latent AR(1) state model. Do not describe it as an AR(1) model fitted directly to the observed imbalance series.

### 8.4 Filtering approach

The implementation uses an Extended Kalman Filter (EKF) approximation based on a logit transformation of the Beta observation moments, with digamma/trigamma functions used in the transformed observation calculations.

The EKF produces:
- one-step-ahead predicted latent state;
- predicted observation mean;
- filtered latent state;
- filtered observation mean;
- state uncertainty;
- innovation/residual diagnostics.

The Gaussian innovation likelihood is an approximation used for parameter estimation. The resulting standardised innovation is not automatically an exact Beta predictive-tail statistic.

### 8.5 Calibration sample

Calibrate parameters over the inclusive date range:

- `calibration_start_day`;
- `calibration_end_day`.

Use all valid `flow_imbalance` observations in this date range.

**Critical interpretation rule:** configured lower and upper monitoring bounds `[a,b]` are not used to filter the calibration sample. They are monitoring/interpretation boundaries only.

Parameters are calibrated on the calibration sample, then held fixed while the filter is run sequentially over the supplied series. Do not recalibrate at every timestamp. The shipped configs calibrate on the **first 5 trading days** of the load only (`calibration_days_first: 5`, notebook equivalent): the optimiser only ever sees ≤~1,900 buckets per series, and the remaining load (e.g. Feb–Sep) is filtered genuinely out-of-sample with fixed parameters. Calibrating on the full load multiplies optimiser cost by the load/calibration ratio for negligible benefit — do not widen the calibration window without reporting `calibration_observations` per series.

Calibration is **per series**: every clock x interval combination (12 series by default) receives its own parameter set (level, rho, process variance, concentration), calibrated on that series' observations in the calibration window. Within one series, multiple symbols share a parameter set (pooled calibration) — make that explicit in reports, and do not imply per-symbol parameters, or parameters shared across intervals/clocks, unless the implementation has been changed to so.

### 8.6 Exact zero and one

A Beta distribution has support on the open interval `(0,1)`. Exact zero or one observations must be clipped by a small configurable epsilon before Beta/logit calculations.

Record the clipping rule and epsilon. Do not silently treat clipping as a data correction.

### 8.7 Missing observations and time progression

A missing observation is not a zero observation.

The filter should:
1. advance the latent state prediction through the transition model;
2. skip the observation update for that timestamp;
3. retain the predicted state and uncertainty;
4. resume the update when a valid observation appears.

Do not simply remove missing observations and treat the remaining observations as adjacent time steps. That changes the effective transition horizon and can bias persistence/variance interpretation.

When inspecting or modifying `beta_state.py`, specifically verify this behaviour. (Implemented: the filter runs over the full row sequence with prediction-only steps for missing observations; the calibration objective itself still uses the extracted valid calibration values.)

### 8.8 Monitoring rules

Keep these concepts separate.

**Boundary breach**

\[
\text{boundary breach}_t =
\mathbb{1}(y_t<a\ \text{or}\ y_t>b)
\]

This asks whether the observed imbalance is outside the configured acceptable/monitoring interval.

**Deviation breach**

\[
d_t=y_t-\widehat{\mu}_{t|t-1}
\]

\[
\text{deviation breach}_t =
\mathbb{1}(|d_t|>\delta)
\]

where:
- \(\widehat{\mu}_{t|t-1}\) is the one-step-ahead predicted observation mean;
- \(\delta\) is the configured absolute deviation tolerance.

**Toxicity candidate**

The current project definition is based on a deviation breach:

\[
\text{toxicity candidate}_t=\text{deviation breach}_t
\]

It is a candidate flag for further investigation. It is not a confirmed informed-trading event.

**Per-horizon variants.** The same construction is emitted per block-forecast horizon: `deviation_h{h} = y_t − fc_h{h}` (target-aligned), `deviation_breach_h{h}` / `toxicity_candidate_h{h}` against the same tolerance δ, and `toxicity_direction_h{h}` with sign preserved. The un-superseded `deviation`/`toxicity_candidate` columns are the h=1 versions. Longer horizons naturally deviate more, so their candidate counts are expected to be higher under fixed δ — report counts per horizon, never pooled. Block forecasts do not feed back into the 1-step deviation definition.

**Direction**

Preserve the sign:

- positive deviation: observed imbalance is above predicted mean;
- negative deviation: observed imbalance is below predicted mean.

Do not discard the sign by storing only absolute deviation.

**Predictive variance bounds (1-99%)**

For each bucket, alongside the one-step-ahead predicted mean \(\widehat{\mu}_{t|t-1}\), emit lower/upper predictive bounds `pred_q01`/`pred_q99` (configurable quantiles, default 0.01/0.99). They are the logit-normal EKF predictive quantiles

\[
\text{expit}\big(h_t + z_q\sqrt{\text{innovation variance}_t}\big),
\]

where \(h_t\) is the logit-Beta observation mean at the predicted state and the innovation variance combines Beta observation variance (logit scale) with predicted state uncertainty. They are an EKF approximation — not exact Beta posterior-predictive quantiles — and must be labelled as such. A pure Beta quantile at the predicted mean that ignores state uncertainty is not a substitute: it understates uncertainty when calibrated concentration is large.

**Multi-horizon block forecasts.** The one-step-ahead predicted mean tracks the last filtered state closely (high persistence ρ makes it nearly a persistence forecast), so each series also emits block-anchor mean forecasts `fc_h1`/`fc_h5`/`fc_h15` — fixed **period** horizons (1, 5, 15 buckets of the series' own clock) for every clock/interval, not minute-mapped horizons. For horizon $h$, anchors sit at block ends $a = h-1, 2h-1, \dots$ (after $h$ actuals); from the filtered state $x_{a|a}$ the next $h$ buckets are forecast as \(x_{a+j|a} = c + \rho^j(x_{a|a}-c)\), \(\hat\mu=\text{expit}(x_{a+j|a})\), $j=1\dots h$, with predictive variance \(\rho^{2j}P_{a|a} + q(1-\rho^{2j})/(1-\rho^2)\) retained in the data (not plotted). Columns are target-aligned (row $b$ holds the forecast for $b$); the first block per horizon is NaN, and `fc_h1` is identical to the one-step predicted mean. The 15-period forecast therefore resets only after 15 actuals, the 5-period after every 5. Evaluate each horizon as same-row error `fc_h − flow_imbalance` against the constant long-run baseline expit($c$) before claiming forecast skill; origins remain in-sample-calibrated pseudo-forecasts except the final incomplete block per horizon.

### 8.9 Beta-model outputs

Expected outputs include:
- symbol, day, timestamp/bucket identity;
- observed `flow_imbalance`;
- predicted latent state;
- filtered latent state;
- predicted observation mean (one-step-ahead);
- block-anchor multi-horizon forecasts `fc_h1`/`fc_h5`/`fc_h15` (+ variances), 1/5/15 periods for every series;
- predictive variance bounds `pred_q01`/`pred_q99` around the one-step mean;
- filtered observation mean;
- predicted state variance;
- standardised innovation;
- signed deviation;
- absolute deviation;
- tolerance/band information;
- boundary breach;
- deviation breach;
- toxicity candidate;
- toxicity direction.

Use precise names. In particular, do not label the filtered estimate as a one-step-ahead forecast.

### 8.10 Model validation

Calibration and filtering must be assessed separately.

**Calibration diagnostics**
- optimiser convergence and objective value;
- parameter admissibility;
- stability across reasonable starting values;
- plausible \(\rho\), \(q\), and \(\phi\);
- sufficient valid observations;
- sensitivity to calibration-window choice.

**Filter diagnostics**
- no non-finite state or variance values;
- predicted and filtered means remain in `(0,1)`;
- state variance remains non-negative;
- missing observations are handled as prediction-only steps;
- state path is not spuriously reset at day boundaries unless configured;
- no use of current observation in the one-step-ahead predicted mean;
- `pred_q01 <= predicted_mean <= pred_q99` for every finite prediction, and empirical coverage of `[pred_q01, pred_q99]` on valid observations is reported per series (nominal 98% for 1-99% bounds; material under-coverage indicates mis-calibration, not a licence to widen bounds ad hoc);
- parameters are compared across clocks/intervals only with their calibration counts attached (15min series have far fewer observations).

**Innovation diagnostics**
- time-series plot;
- ACF of standardised innovations;
- residual mean and variance;
- residual distribution and tails;
- clustering of large deviations;
- comparison across clocks and CDF choices.

Do not require residual variance to equal exactly one in a nonlinear approximate filter. Interpret diagnostics in light of the EKF approximation.

**Monitoring diagnostics**
- number and proportion of boundary breaches;
- number and proportion of deviation breaches;
- duration and clustering of candidate regions;
- positive versus negative candidate counts;
- sensitivity to `delta`;
- whether candidate events align with known market events or price/volume changes.

Do not select `delta` solely to produce an attractive number of flags.

---

## 9. Price and imbalance visualisation

`plots.py` should make it possible to inspect price behaviour alongside observed imbalance and latent-state deviations.

The main diagnostic figure uses three aligned panels:

1. **Price panel**
   - OHLC candles from the same bucket sequence;
   - mark candidate deviation regions without obscuring price information.

2. **Imbalance panel**
   - actual `flow_imbalance`/VPIN/RFOI;
   - one-step-ahead predicted mean (**mean forecast only** — predictive variance bounds are not shaded, they are excessively wide visually; `pred_q01`/`pred_q99` remain in the data outputs);
   - filtered latent mean;
   - block forecasts `fc_h1`/`fc_h5`/`fc_h15` (stepped paths resetting every 1/5/15 periods) where available — every series figure (each clock × interval) shows its own forecasts and toxicity indicators, calibrated independently per series;
   - rolling q90 `flow_threshold` line and `high_flow` markers where available;
   - `flow_cdf_normal` drawn transparent (low alpha) with the region where CDF > 0.9 shaded — the model-based counterpart of the empirical rolling-q90 threshold (close to it, not identical; label distinctly).

3. **Innovation panel**
   - standardised innovation;
   - positive and negative reference thresholds;
   - candidate regions or markers.

The x-axis is a gapless bucket index: interday/session time is skipped and vertical lines separate trading days (VPIN `_gapless_index_from_df` behaviour). Do not use a datetime axis for these plots — overnight gaps waste space and, for volume/transaction clocks, calendar spacing is not the measurement axis anyway.

`plots.plot_horizon_forecast(df, horizon, ...)` draws **one horizon at a time** (actual + `fc_h{h}` + that horizon's deviation panel with ±δ lines and its toxicity candidates). It is deliberately minimal: the caller passes any single-series slice (by date, `.iloc[...]`, mask) of a Beta output frame; the function only sorts/resets/checks columns and plots — forecasts are precomputed columns, so slicing before plotting is safe and must keep working. Use one figure per horizon per series rather than combining horizons into one panel.

Return-shape diagnostics: `plots.plot_return_kde` (Gaussian-kernel KDE of post-bucketing log returns with histogram, overlaid with the theoretical Normal matched to the series' sample mean/std) and `plots.plot_return_ppqq` (P-P: empirical vs theoretical CDF; Q-Q: standardised empirical vs standard-Normal quantiles; 45-degree line = exact Normal). `plots.summarize_returns` provides the companion moments (mean/std/skew/excess kurtosis/Jarque-Bera). Compute per series (clock × interval independently); use them to compare clock constructions on return shape and to check the Normal assumption behind BVC's CDF allocation — fat tails/skew here are diagnostics, not licence to silently change the BVC CDF.

`plots.plot_legacy_vpin` is the classic VPIN-repo figure: twin axes with Close on the right and legacy mean-OI VPIN plus its past-only CDF (and the rolling q90 threshold / high-flow markers where present) on the left, series broken at day starts. It reuses the Latent volume-clock buckets rather than VPIN's separate legacy bucket sizing — state that when comparing figures across repos. Legacy mean-OI VPIN is not the same quantity as the volume-weighted VPIN/RFOI in §7; never label one with the other's name.

### Plotting interpretation

- The actual series is observed/derived imbalance, not latent truth.
- Predicted mean is the model's one-step-ahead expected observation level.
- Filtered mean incorporates the current observation and is therefore not a forecast.
- Shaded regions indicate candidate deviations according to the configured rule.
- Price co-movement is descriptive. A plot alone does not establish causal price impact.

### Plot validation

Check:
- all panels use identical time/bucket alignment;
- no unintended reindexing or sorting mismatch;
- missing values appear as gaps rather than fabricated zeros;
- candidate shading corresponds exactly to the saved flag;
- axes and legends distinguish predicted from filtered estimates;
- figures are closed by their own handles, not by closing all notebook figures globally.

---

## 10. Pipeline orchestration and outputs

`pipeline.py` should call the modules in this order:

1. Load and standardise trades.
2. Construct all configured clocks.
3. Run BVC on each clock.
4. Calculate VPIN/RFOI on each clock.
5. Select the intended imbalance series for Beta-state modelling.
6. Calibrate and filter the Beta model.
7. Save intermediate and final outputs.
8. Generate plots.
9. Write a run summary and model parameters.

The pipeline should return a structured result object/dictionary so the notebook can inspect every stage.

### Configuration

Keep parameters explicit and centralised. A run configuration should cover:
- input path and file type, or kdb source (host/port, symbols, start/end dates);
- source/exchange and column mapping;
- timestamp unit and timezone;
- session filtering;
- clock intervals (default `1min/5min/15min`), bucket targets or data-derived targets, multifractal base/scales;
- BVC volatility window, minimum observations, CDF choice, and Student-t degrees of freedom;
- imbalance rolling window, minimum periods, daily reset, and rolling-quantile threshold window/quantile/min-periods;
- Beta calibration dates, bounds, tolerance, epsilon, predictive-bound quantiles, and optimiser settings;
- output directory and save/plot switches.

Do not hide research choices in module-level constants.

If modifying a nested configuration dictionary, use a deep copy:

```python
from copy import deepcopy
from pipeline import EXAMPLE_CONFIG

config = deepcopy(EXAMPLE_CONFIG)
```

A shallow `.copy()` does not protect nested dictionaries from mutation.

### Output expectations

The pipeline should save, as configured:
- standardised trade data or a reproducible reference to it;
- bucket data by clock x interval (`<clock>_<interval>` directories);
- BVC outputs;
- VPIN/RFOI outputs;
- Beta-state outputs;
- plots;
- `beta_parameters.json`;
- `run_summary.json`.

Parquet output requires an available engine such as `pyarrow` or `fastparquet`. Report a clear dependency error if none is installed. Do not silently substitute a different format.

---

## 11. End-to-end research validation

The four designed experiments (notebook §6 in the combined and Phase-2 notebooks; CLI CSVs under `output.save_validation`) map onto the checks below:

- **Experiment A — Beta appropriateness:** unconditional fits (Beta vs logistic-normal vs Kumaraswamy: loglik/AIC/KS, tail quantiles, near-boundary frequencies) via `validation.compare_distributions`, plus conditional PIT uniformity/`pit_acf`. Nominal post-fit KS p-values are invalid (parameters estimated from the same sample) — report `validation.bootstrap_ks_pvalue` (parametric bootstrap with refitting) instead. `validation.pit_values` is a **plug-in** diagnostic only (predicted mean + fixed φ, no latent-state uncertainty) and must not be described as the exact predictive PIT; `validation.pit_values_integrated` integrates over the predicted-state distribution by Gauss–Hermite quadrature.
- **Experiment B — persistence vs window overlap:** ACF/PACF of $y_t$ and $\Delta y_t$, ACF after slow-mean removal, and a window sweep recomputing flow at W∈{10,25,50,100,200} (`validation.acf/pacf/window_sweep`). The closed-form $(W-k)/W$ is only the rolling-*mean* benchmark, not the exact null for the rolling *ratio* — judge persistence against `validation.simulated_overlap_benchmark`, which resamples volumes and buy-fractions independently, reconstructs the exact pipeline ratio, and bands its ACF. High $y_t$ autocorrelation inside that band is **not** latent-regime evidence, and ρ must not be read as economic persistence until excess over the simulated null is shown.
- **Experiment C — static vs AR(1):** `validation.one_step_scores` is **in-sample for both models** (static fitted on the full sample; AR(1) predictions from the same run) — diagnostic only, never a model-comparison claim. The comparison of record is chronological out-of-sample (`validation.oos_static_vs_ar1`): static Beta fitted on calibration-window rows only, AR(1) with Phase-1 params, both scored one-step-ahead on the **identical held-out rows** after the calibration end. Plus innovation diagnostics (|z|>2 rate vs nominal ~5%, innovation ACF1).
- **Experiment D — shock vs regime change:** seeded simulations from fitted params refiltered via `validation.filter_series` (existing `_ekf_filter`, fixed params) under four scenarios — isolated shock, repeated temporary shocks, abrupt persistent shift, gradual (ramped) shift — reporting detection delay, pre-event false alarms, recovery/adjustment lags (`validation.scenario_metrics` + `validation.detection_metrics`). Check temporary shocks are not mistaken for regime changes.
- **Coverage:** run A–D across **all 12 series** (clock × interval) for any reported conclusion; representative-series plots alone do not establish robustness. Notebook §6 outputs must actually be executed (tables populated, figures saved) before any A–D result is cited as a finding.

An agent must not declare the project validated until the following tests have been run on representative data.

### A. Data layer
- Load a small known sample.
- Verify schema, timezone, sorting, and row counts.
- Reconcile total volume before and after standardisation.
- Confirm date assignment around midnight and session boundaries.

### B. Clock layer
- Reconcile trade counts and volume for every symbol-day.
- Manually inspect at least one day for every clock.
- Repeat reconciliation per interval: calendar buckets/day must be 375/75/25 for 1/5/15min over a 375-minute session, and total volume/trades must reconcile in all 12 series.
- Confirm no trade is lost or assigned twice.
- Inspect volume/transaction overshoot.
- Inspect multifractal activity and resulting bucket durations.

### C. BVC layer
- Verify the first bucket of each day is 50/50.
- Verify buy plus sell volume equals bucket volume.
- Verify past-only volatility.
- Compare Normal and Student-t outputs on identical buckets.
- Test zero-return and very low-volatility cases.

### D. Imbalance layer
- Independently calculate the rolling ratio for a small hand-checkable example.
- Confirm reset and warm-up behaviour.
- Confirm all valid values lie in `[0,1]`.
- Confirm VPIN/RFOI naming.

### E. Beta layer
- Test synthetic bounded data with a known stable level.
- Test a known upward and downward deviation.
- Test missing observations and warm-up NaNs (prediction-only steps; predicted mean and bounds still emitted, innovations/deviations NaN).
- Test predictive bounds: `pred_q01 <= predicted_mean <= pred_q99`, and synthetic-data coverage near the nominal level.
- Test exact zero and one clipping.
- Test calibration date inclusivity.
- Confirm bounds do not remove calibration observations.
- Confirm parameters remain fixed after calibration.
- Confirm predicted mean is computed before the current observation update.
- Confirm toxicity candidate equals the specified deviation-breach rule.

### F. Plot layer
- Compare plotted values with the output dataframe.
- Check timestamp alignment.
- Check candidate shading against the flags.
- Check figures do not close unrelated notebook figures.

### G. Pipeline layer
- Run a small end-to-end sample.
- Check all expected output files.
- Reload saved Parquet/JSON outputs.
- Compare pipeline outputs with direct module calls.
- Re-run with the same input/configuration and check deterministic parts of the output.

### H. Robustness
Test:
- one symbol and multiple symbols;
- one trading day and multiple trading days;
- short days with fewer buckets than `min_periods`;
- missing timestamps/observations;
- zero-return sequences;
- unusually high volume;
- very low activity;
- timezone and daylight-saving boundaries where applicable;
- invalid configuration values.

---

## 12. Known limitations and items requiring explicit verification

The following items must be treated as known review points until tested or fixed in the implementation.

1. **Beta missing-observation handling:** resolved — the filter now runs over the full row sequence with prediction-only steps for missing observations (see §8.7); verify on each change.
2. **Daily rolling warm-up:** with `reset_daily=True` and a large `min_periods`, some days may contain no valid rolling imbalance values. Confirm enough calibration observations remain.
3. **Calendar bucket numbering:** inspect implementation efficiency and ensure numbering is correct within each symbol-day.
4. **Multifractal bucket mapping:** verify timezone-aware resampling, floor/reindex behaviour, and complete volume reconciliation.
5. **Plot figure lifecycle:** avoid `plt.close("all")`; close only figures created by the plotting function.
6. **Student-t interpretation:** the degrees of freedom are a modelling choice. Do not claim the Student-t alternative is superior without validation.
7. **Pooled Beta calibration:** within one clock x interval series, multiple symbols share a parameter set; across series parameters are separate. Report pooling explicitly and test whether it is appropriate.
11. **Interval sample sizes:** 15min series have 25 buckets/day (75/15/5 over 3 days), so a 50-bucket rolling window leaves few valid calibration observations and concentration estimates may hit bounds. Always report `calibration_observations` per series; do not compare intervals on parameters alone.
12. **Predictive bounds coverage:** `pred_q01/pred_q99` are logit-normal EKF approximations. Report empirical coverage per series; under-coverage (especially where calibrated concentration is very large) is a known approximation failure mode, not evidence about toxicity. Bounds are retained in data outputs but intentionally not shaded in plots (mean forecast only).
13. **Stage-8 threshold:** by construction ~5% of valid buckets are `abnormal_rfoi`; it is a relative-extremeness flag, not a toxicity definition, and must not be merged with the Beta deviation-breach candidate rule without an explicit research change. Its 500-bucket history makes 15-min series threshold-free for the first ~20 trading days — always check valid-threshold counts per series.
8. **EKF approximation:** the transformed Gaussian innovation likelihood and standardised innovation are approximations, not exact Beta predictive inference.
9. **Fixed tolerance:** absolute `delta` is the current candidate rule. Predictive-probability thresholds may be a future comparison, but must not be substituted without an explicit research change.
10. **No causal inference:** contemporaneous price/imbalance plots do not establish permanent or temporary price impact.

An agent must distinguish between:
- implemented and tested;
- implemented but not yet tested;
- known limitation;
- proposed future extension.

Never present a proposed extension as existing functionality.

---

## 13. Agent workflow for modifying the project

When asked to work on this repository:

1. Inspect the existing files and current function signatures before editing.
2. Read this skill and the repository README.
3. Identify the exact stage/module implicated by the request.
4. Preserve existing interfaces unless a change is necessary.
5. Make the smallest coherent change.
6. Add or update focused tests for the changed behaviour.
7. Run syntax/import checks, then functional tests.
8. Run a small end-to-end test if the change affects pipeline integration.
9. Update README/skill documentation when methodology or output semantics change.
10. Report exactly what was changed, what was tested, what passed, and what remains unverified.

### Change-control rules

- Do not change the research definition of `flow_imbalance` without explicit instruction.
- Do not change toxicity-candidate logic from deviation breach to boundary breach without explicit instruction.
- Do not change the Beta calibration sample to exclude values outside `[a,b]`.
- Do not change the clock weighting or add alternative multifractal variants without explicit instruction.
- Do not replace BVC with trade-level aggressor classification and call it the same method.
- Do not add prediction claims to a model whose current purpose is abnormal-deviation monitoring.
- Do not remove intermediate outputs that are useful for validation.
- Keep all parameters configurable and documented.

---

## 14. Minimal notebook usage

The notebook should remain an experiment and inspection interface, not a second implementation of the pipeline.

Example:

```python
import sys
from copy import deepcopy

sys.path.insert(0, "src")

from pipeline import run_pipeline, EXAMPLE_CONFIG

config = deepcopy(EXAMPLE_CONFIG)

# Default EXAMPLE_CONFIG: source="kdb", RELIANCE, Jan-2022, intervals 1/5/15min,
# derived bucket params, continuous rolling (reset_daily=False).
# config["data"]["symbols"] = ["RELIANCE"]; config["data"]["start"] = "03012022"
# config["output"]["root"] = "result/run_001"

results = run_pipeline(config)
```

Inspect returned stages rather than reimplementing calculations:

```python
results.keys()
```

The precise keys depend on the current `pipeline.py` contract. Inspect the implementation rather than assuming undocumented keys.

For exploratory work, call individual module functions directly. For repeatable runs, call `run_pipeline`. The CLI (`src/run.py`, argparse only) loads a YAML/JSON configuration (see `config/nse_kdb.yaml`) or `EXAMPLE_CONFIG`, applies overrides, and calls the same `run_pipeline` function. Multi-stock files use shared `defaults:` (common start/end dates live there) plus a `symbols:` list (VPIN tickers copied verbatim; optional `tickers_file`); `pipeline.load_run_config` deep-merges defaults with per-symbol overrides into one config per stock, and `pipeline.run_for_symbols` runs each stock independently (own Beta calibration, `result/<TICKER>/` outputs) writing a top-level `manifest.json`, continuing past per-symbol failures unless `fail_fast`; `run_pipeline` itself can persist the full notebook output set (state plots, per-horizon forecast plots, legacy VPIN plot, `forecast_evaluation.csv`) via the `output.save_*` switches, and supports `beta_state.calibration_days_first` as an alternative to explicit calibration dates.

The shipped notebooks are three aligned entry points over the same config (`config/nse_kdb.yaml`, loaded via `pipeline.load_run_config`) and the same module functions — differences are compute placement only, never methodology or outputs: `vpin_latent.ipynb` (combined staged demo for one symbol, constants pulled from the YAML defaults), `vpin_latent_phase1_calibrate.ipynb` (remote: `run_for_symbols` with plots disabled, writing per-ticker bundles under `result/<TICKER>/`), and `vpin_latent_phase2_diagnostics.ipynb` (local: loads one Phase-1 bundle into the identical `beta_results`/`imbalance_results`/`bvc_results` objects and re-runs the identical diagnostic cells; no kdb/`pykx`, no recalibration). Phase-1 outputs (parquets + `beta_parameters.json`) are the contract between phases. The combined notebook must execute end-to-end without errors; its saved outputs are part of validation.

---

## 15. Interpretation guide

Use the following language consistently:

| Term | Correct interpretation |
|---|---|
| BVC buy volume | Estimated buy-side bulk volume |
| BVC sell volume | Estimated sell-side bulk volume |
| Signed imbalance | Estimated buy volume minus estimated sell volume |
| Absolute imbalance | Magnitude of the estimated buy/sell difference |
| VPIN | Rolling volume imbalance on the volume clock |
| RFOI | Comparable rolling flow-imbalance measure on another clock |
| Predicted mean | One-step-ahead expected observed imbalance |
| `pred_q01`/`pred_q99` | Approximate 1-99% predictive variance bounds around the predicted mean (logit-normal EKF) |
| Filtered mean | State estimate after incorporating the current observation |
| Boundary breach | Observation outside configured `[a,b]` |
| Deviation breach | Observation differs from predicted mean by more than `delta` |
| Toxicity candidate | A deviation breach flagged for later investigation |
| `flow_threshold` / `high_flow` | Causal rolling-q90 threshold on `flow_imbalance` and its exceedance flag (relative extremeness, incl. exogenous surges); distinct from deviation breach |
| Legacy mean-OI VPIN (`vpin_mean_oi`) | Unweighted rolling mean of per-bucket |buy−sell|/volume; not the volume-weighted VPIN |
| Positive deviation | Observed imbalance above predicted mean |
| Negative deviation | Observed imbalance below predicted mean |

### What a candidate event does and does not say

It says:
- the observed imbalance is unusually far from the model's one-step-ahead expected level under the configured tolerance;
- the event can be investigated alongside price movement, volume, duration, and other market information.

It does not say:
- the flow was certainly informed;
- the event caused a price move;
- the price move is permanent;
- the event is statistically significant under an exact predictive distribution;
- a trading action should automatically be taken.

---

## 16. Future research extensions — only when explicitly requested

Possible extensions include:
- comparing fixed absolute deviation tolerance with predictive-probability thresholds;
- comparing pooled and per-symbol Beta calibration;
- comparing Normal and Student-t BVC allocations using out-of-sample diagnostics;
- testing whether the activity clock improves residual homogeneity;
- studying lagged relationships between imbalance and returns;
- decomposing temporary and permanent price impact with an explicitly specified structural model.

These are research extensions, not assumed parts of the current pipeline. Any extension must state its hypothesis, required data, identification assumptions, validation design, and how it changes the interpretation of existing outputs.

---

## 17. Final acceptance criteria

A successful implementation must satisfy all of the following:

- The same canonical trade schema feeds every downstream module.
- Clock construction is reproducible and volume/trade-count reconciled.
- BVC is past-only and internally consistent.
- Rolling VPIN/RFOI is correctly defined and labelled.
- Beta calibration uses all valid observations in the configured date interval, separately for every clock x interval series.
- The filter distinguishes prediction from update and handles missing observations correctly.
- One-step-ahead predicted means carry 1-99% predictive variance bounds whose ordering and empirical coverage are checked and reported per series.
- Boundary and deviation breaches remain separate.
- Toxicity candidates retain direction and are not described as confirmed informed trading.
- Outputs and plots can be reproduced from the saved configuration.
- Notebook and CLI use the same pipeline functions.
- Validation status is reported honestly, with known limitations visible.

This document is the methodology and agent operating contract for `VPIN_Latent`. When code and this document disagree, do not silently choose one: identify the discrepancy, inspect the implementation and tests, and ask for clarification if the intended research definition is ambiguous.
