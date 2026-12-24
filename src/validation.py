"""Small, simple validation helpers (Experiments A-D).

Each function does one small job on plain arrays/frames so notebook cells
stay tiny and independently runnable. No statsmodels dependency.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as _stats
from scipy.special import expit

try:  # package import (src.validation)
    from .beta_state import _ekf_filter
except ImportError:  # flat import (src/ on sys.path)
    from beta_state import _ekf_filter


def _clean(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


# --------------------------------------------------------------------- ACF/PACF
def acf(values, max_lag: int = 20) -> np.ndarray:
    """Sample autocorrelation at lags 0..max_lag (NaNs dropped first)."""
    x = _clean(values)
    if len(x) < 3:
        return np.full(max_lag + 1, np.nan)
    x = x - x.mean()
    denom = float(x @ x)
    if denom == 0:
        return np.full(max_lag + 1, np.nan)
    return np.array([
        1.0 if k == 0 else float(x[:-k] @ x[k:]) / denom
        for k in range(max_lag + 1)
    ])


def pacf(values, max_lag: int = 10) -> np.ndarray:
    """Partial autocorrelation via per-lag OLS on lagged columns."""
    x = _clean(values)
    out = np.full(max_lag + 1, np.nan)
    out[0] = 1.0
    for k in range(1, max_lag + 1):
        if len(x) <= k + 1:
            break
        target = x[k:]
        cols = [np.ones(len(target))]
        cols += [x[k - lag: len(x) - lag] for lag in range(1, k + 1)]
        design = np.column_stack(cols)
        coef, *_ = np.linalg.lstsq(design, target, rcond=None)
        out[k] = coef[-1]
    return out


def overlap_null_acf(window: int, max_lag: int = 20) -> np.ndarray:
    """ACF of a W-bucket rolling mean of i.i.d. input: max(0, (W-k)/W)."""
    return np.array([max(0.0, (window - k) / window) for k in range(max_lag + 1)])


# ------------------------------------------------------- unconditional distributions
def _clip01(y: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(y, eps, 1.0 - eps)


def fit_beta(y) -> dict:
    vals = _clip01(_clean(y))
    a, b, *_ = _stats.beta.fit(vals, floc=0, fscale=1)
    ll = float(np.sum(_stats.beta.logpdf(vals, a, b)))
    ks = _stats.kstest(vals, _stats.beta.cdf, args=(a, b))
    return {"family": "beta", "params": f"a={a:.3f},b={b:.3f}", "loglik": ll,
            "aic": 4 - 2 * ll, "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
            "q99_fit": float(_stats.beta.ppf(0.99, a, b))}


def fit_logitnormal(y) -> dict:
    vals = _clip01(_clean(y))
    logit = np.log(vals / (1 - vals))
    mu, sd = float(logit.mean()), float(logit.std(ddof=1))
    ll = float(np.sum(_stats.norm.logpdf(logit, mu, sd) - np.log(vals * (1 - vals))))
    ks = _stats.kstest(vals, lambda v: _stats.norm.cdf(np.log(_clip01(v) / (1 - _clip01(v))), mu, sd))
    return {"family": "logitnormal", "params": f"mu={mu:.3f},sigma={sd:.3f}", "loglik": ll,
            "aic": 4 - 2 * ll, "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
            "q99_fit": float(expit(mu + sd * _stats.norm.ppf(0.99)))}


def fit_kumaraswamy(y) -> dict:
    vals = _clip01(_clean(y))
    if not hasattr(_stats, "kumaraswamy"):
        return {"family": "kumaraswamy", "params": "unavailable", "loglik": np.nan,
                "aic": np.nan, "ks_stat": np.nan, "ks_p": np.nan, "q99_fit": np.nan}
    a, b, *_ = _stats.kumaraswamy.fit(vals, floc=0, fscale=1)
    ll = float(np.sum(_stats.kumaraswamy.logpdf(vals, a, b)))
    ks = _stats.kstest(vals, _stats.kumaraswamy.cdf, args=(a, b))
    return {"family": "kumaraswamy", "params": f"a={a:.3f},b={b:.3f}", "loglik": ll,
            "aic": 4 - 2 * ll, "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
            "q99_fit": float(_stats.kumaraswamy.ppf(0.99, a, b))}


def compare_distributions(y) -> pd.DataFrame:
    """Fit Beta / logistic-normal / Kumaraswamy to one imbalance series."""
    vals = _clean(y)
    rows = []
    for fit_fn in (fit_beta, fit_logitnormal, fit_kumaraswamy):
        row = fit_fn(vals)
        row["n"] = int(len(vals))
        row["emp_q01"] = float(np.quantile(vals, 0.01))
        row["emp_q99"] = float(np.quantile(vals, 0.99))
        row["frac_lt_0.01"] = float(np.mean(vals < 0.01))
        row["frac_gt_0.99"] = float(np.mean(vals > 0.99))
        rows.append(row)
    return pd.DataFrame(rows)


def pit_values(frame: pd.DataFrame, phi: float) -> np.ndarray:
    """Plug-in conditional PIT: F_Beta(y_t; phi*mu_pred, phi*(1-mu_pred)).

    Diagnostic only — does NOT integrate latent-state uncertainty, so it is
    not the exact predictive PIT of the state-space model. Use
    pit_values_integrated for that.
    """
    ok = frame["flow_imbalance"].notna() & frame["predicted_mean"].notna()
    sub = frame.loc[ok]
    mu = sub["predicted_mean"].to_numpy(dtype=float)
    return _stats.beta.cdf(sub["flow_imbalance"].to_numpy(dtype=float),
                            phi * mu, phi * (1 - mu))


# --------------------------------------------------------------------- scores
def pit_values_integrated(frame: pd.DataFrame, phi: float,
                            n_nodes: int = 15) -> np.ndarray:
    """Predictive PIT integrating predicted latent-state uncertainty.

    x_{t|t-1} ~ N(logit(mu_pred), P_pred); u_t = E_x[F_Beta(y_t; phi*expit(x),
    phi*(1-expit(x)))] by Gauss-Hermite quadrature (probabilist's HermiteE).
    """
    ok = (frame["flow_imbalance"].notna() & frame["predicted_mean"].notna()
          & frame["predicted_state_variance"].notna())
    sub = frame.loc[ok]
    y = sub["flow_imbalance"].to_numpy(dtype=float)
    mu = np.clip(sub["predicted_mean"].to_numpy(dtype=float), 1e-9, 1 - 1e-9)
    x_mean = np.log(mu / (1 - mu))
    x_sd = np.sqrt(np.maximum(sub["predicted_state_variance"].to_numpy(dtype=float), 0.0))
    nodes, weights = np.polynomial.hermite_e.hermegauss(int(n_nodes))
    xs = x_mean[:, None] + x_sd[:, None] * nodes[None, :]
    mus = expit(xs)
    cdf_vals = _stats.beta.cdf(y[:, None], phi * mus, phi * (1 - mus))
    return (cdf_vals * weights[None, :]).sum(axis=1) / np.sqrt(2 * np.pi)


def _fit_family(name: str, vals: np.ndarray):
    """Return (scipy dist, params tuple, ks_stat) for a fitted family."""
    v = _clip01(vals)
    if name == "beta":
        params = _stats.beta.fit(v, floc=0, fscale=1)
        ks = _stats.kstest(v, _stats.beta.cdf, args=params[:2])
        return _stats.beta, params, float(ks.statistic)
    if name == "logitnormal":
        logit = np.log(v / (1 - v))
        mu, sd = float(logit.mean()), float(logit.std(ddof=1))
        ks = _stats.kstest(v, lambda t: _stats.norm.cdf(
            np.log(_clip01(t) / (1 - _clip01(t))), mu, sd))
        return None, (mu, sd), float(ks.statistic)
    if name == "kumaraswamy" and hasattr(_stats, "kumaraswamy"):
        params = _stats.kumaraswamy.fit(v, floc=0, fscale=1)
        ks = _stats.kstest(v, _stats.kumaraswamy.cdf, args=params[:2])
        return _stats.kumaraswamy, params, float(ks.statistic)
    return None, (), np.nan


def bootstrap_ks_pvalue(y, family: str, B: int = 100, seed: int = 0) -> dict:
    """Parametric-bootstrap KS p-value (refit each replicate).

    Nominal KS p-values are invalid when parameters are estimated from the
    same sample; this bootstrap (iid draws from the fitted distribution,
    refit, recompute KS) gives the appropriate reference distribution.
    """
    vals = _clean(y)
    dist, params, ks_obs = _fit_family(family, vals)
    if dist is None and family == "logitnormal":
        mu, sd = params
        rng = np.random.default_rng(seed)
        count = 0
        for _ in range(int(B)):
            from scipy.special import expit as _expit
            sim = _expit(rng.normal(mu, sd, len(vals)))
            _d, _p, ks_sim = _fit_family(family, sim)
            count += bool(np.isfinite(ks_sim) and ks_sim >= ks_obs)
        return {"ks_stat": ks_obs, "ks_p_boot": (count + 1) / (int(B) + 1), "B": int(B)}
    if dist is None:
        return {"ks_stat": ks_obs, "ks_p_boot": np.nan, "B": int(B)}
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(int(B)):
        sim = dist.rvs(*params[:-2], size=len(vals), random_state=rng)
        _d, _p, ks_sim = _fit_family(family, np.asarray(sim, dtype=float))
        count += bool(np.isfinite(ks_sim) and ks_sim >= ks_obs)
    return {"ks_stat": ks_obs, "ks_p_boot": (count + 1) / (int(B) + 1), "B": int(B)}


def one_step_scores(frame: pd.DataFrame, phi: float) -> dict:
    """Static-Beta vs AR(1) one-step-ahead Beta log-score (same scoring rule)."""
    y = frame["flow_imbalance"].to_numpy(dtype=float)
    ok = np.isfinite(y)
    a, b, *_ = _stats.beta.fit(_clip01(y[ok]), floc=0, fscale=1)
    static_ll = float(np.sum(_stats.beta.logpdf(_clip01(y[ok]), a, b)))
    mu = frame["predicted_mean"].to_numpy(dtype=float)
    ok2 = ok & np.isfinite(mu)
    ar1_ll = float(np.sum(_stats.beta.logpdf(
        _clip01(y[ok2]), phi * mu[ok2], phi * (1 - mu[ok2]))))
    return {"static_logscore": static_ll, "static_mu": float(a / (a + b)),
            "ar1_logscore": ar1_ll, "n_ar1": int(ok2.sum())}


def oos_static_vs_ar1(frame: pd.DataFrame, phi: float, calib_end_day) -> dict:
    """Chronological out-of-sample static-Beta vs AR(1) log-scores.

    Static Beta is fitted ONLY on rows with day <= calib_end_day; both
    models are scored on the identical held-out rows (day > calib_end_day
    with finite y and predicted_mean). Returns total and per-obs scores.
    """
    days = pd.to_datetime(frame["day"])
    cutoff = pd.Timestamp(calib_end_day)
    y = frame["flow_imbalance"].to_numpy(dtype=float)
    mu = frame["predicted_mean"].to_numpy(dtype=float)
    calib = (days <= cutoff).to_numpy() & np.isfinite(y)
    test = (days > cutoff).to_numpy() & np.isfinite(y) & np.isfinite(mu)
    if calib.sum() < 10 or test.sum() < 10:
        return {"n_test": int(test.sum()), "static_logscore_test": np.nan,
                "ar1_logscore_test": np.nan, "diff_mean": np.nan, "diff_std": np.nan,
                "static_mu_calib": np.nan}
    a, b, *_ = _stats.beta.fit(_clip01(y[calib]), floc=0, fscale=1)
    static_ll = _stats.beta.logpdf(_clip01(y[test]), a, b)
    ar1_ll = _stats.beta.logpdf(_clip01(y[test]), phi * mu[test], phi * (1 - mu[test]))
    diff = ar1_ll - static_ll
    return {"n_test": int(test.sum()),
            "static_logscore_test": float(static_ll.sum()),
            "ar1_logscore_test": float(ar1_ll.sum()),
            "diff_mean": float(diff.mean()), "diff_std": float(diff.std(ddof=1)),
            "static_mu_calib": float(a / (a + b))}


def simulated_overlap_benchmark(frame: pd.DataFrame, window: int = 50,
                                n_sim: int = 100, seed: int = 0,
                                max_lag: int = 20) -> pd.DataFrame:
    """Exact rolling-ratio ACF under bucket independence (simulation).

    Volumes and buy-fractions are resampled independently from their
    empirical marginals (breaking volume<->split dependence), buy/sell
    volumes reconstructed, and the pipeline rolling ratio
    sum|B-S|/sumV (min_periods=window) computed per replicate.
    Returns lag, simulated ACF mean/q025/q975, and the analytic
    rolling-mean null (W-k)/W for reference.
    """
    vol = frame["volume"].to_numpy(dtype=float)
    frac = (frame["buy_volume"] / frame["volume"]).to_numpy(dtype=float)
    ok = np.isfinite(vol) & np.isfinite(frac)
    vol, frac = vol[ok], frac[ok]
    rng = np.random.default_rng(seed)
    curves = []
    for _ in range(int(n_sim)):
        v = rng.choice(vol, size=len(vol), replace=True)
        f = rng.choice(frac, size=len(frac), replace=True)
        ratio = pd.Series(np.abs(v * (2 * f - 1))).rolling(
            window, min_periods=window).sum() / pd.Series(v).rolling(
            window, min_periods=window).sum()
        curves.append(acf(ratio.to_numpy(), max_lag))
    curves = np.vstack(curves)
    return pd.DataFrame({
        "lag": np.arange(max_lag + 1),
        "acf_sim_mean": curves.mean(axis=0),
        "acf_sim_q025": np.quantile(curves, 0.025, axis=0),
        "acf_sim_q975": np.quantile(curves, 0.975, axis=0),
        "acf_analytic_null": overlap_null_acf(window, max_lag),
    })


def window_sweep(frame: pd.DataFrame, windows=(10, 25, 50, 100, 200)) -> pd.DataFrame:
    """ACF of flow_imbalance recomputed at several rolling windows (one symbol)."""
    bucket_abs = (frame["buy_volume"] - frame["sell_volume"]).abs()
    rows = []
    for w in windows:
        flow = bucket_abs.rolling(w, min_periods=w).sum() / frame["volume"].rolling(
            w, min_periods=w).sum()
        a = acf(flow.to_numpy(), 5)
        rows.append({"window": w, "acf1": a[1], "acf5": a[5],
                     "overlap_null_acf1": overlap_null_acf(w, 1)[1]})
    return pd.DataFrame(rows)


# ------------------------------------------------------- synthetic scenarios (Exp D)
def simulate_series(level, rho, q, phi, n=300, seed=0,
                    shock_at=None, shock_len=0, shock_size=0.0,
                    shock_every=None,
                    shift_at=None, shift_size=0.0, shift_ramp_len=0) -> np.ndarray:
    """Simulate latent AR(1) + Beta observations; optional obs shock / latent shift.

    shock_every: if set, observation shocks repeat every `shock_every`
    buckets starting at shock_at (each lasting shock_len). shift_ramp_len:
    if >0, the latent shift ramps linearly over that many buckets instead
    of stepping instantly.
    """
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    state = float(level)
    for t in range(n):
        state = level + rho * (state - level) + rng.normal(0, np.sqrt(q))
        x[t] = state
    if shift_at is not None:
        if shift_ramp_len and int(shift_ramp_len) > 0:
            ramp = np.arange(1, int(shift_ramp_len) + 1) / float(shift_ramp_len)
            end = min(n, shift_at + int(shift_ramp_len))
            x[shift_at:end] += shift_size * ramp[:end - shift_at]
            x[end:] += shift_size
        else:
            x[shift_at:] += shift_size
    mu = expit(x)
    y = rng.beta(phi * mu, phi * (1 - mu))
    if shock_at is not None and shock_len > 0:
        starts = [shock_at] if not shock_every else range(
            shock_at, n, int(shock_every))
        for s0 in starts:
            seg = slice(s0, min(n, s0 + shock_len))
            y[seg] = np.clip(y[seg] + shock_size, 0.001, 0.999)
    return y


def filter_series(y, level, rho, q, phi, eps: float = 1e-6) -> pd.DataFrame:
    """Run the existing EKF on a simulated series with fixed parameters."""
    _nll, pred, filt, _pv, zscore, _states, _q1, _q2, _pf = _ekf_filter(
        np.asarray(y, dtype=float), level, rho, q, phi, eps)
    y = np.asarray(y, dtype=float)
    return pd.DataFrame({"y": y, "predicted_mean": pred, "filtered_mean": filt,
                         "deviation": y - pred, "standardised_innovation": zscore})


def detection_metrics(sim: pd.DataFrame, event_at: int, event_len: int = 0,
                      tolerance: float = 0.10) -> dict:
    """Detection delay / false alarms / recovery for a filtered simulation.

    Candidate = |deviation| > tolerance (the h=1 toxicity rule).
    delay: buckets from event start to first candidate (-1 if none).
    false_alarms_pre: candidates before the event.
    recover_lag: buckets after event end until |filtered - pre| < tol*0.2
    (shock) — for persistent shifts this is reported as -1 (no recovery).
    adjust50_lag: buckets to reach halfway from pre-event filtered level
    toward the filtered level 90 buckets after the event (shift scenarios).
    """
    cand = (sim["deviation"].abs() > tolerance).to_numpy()
    pre = float(sim["filtered_mean"].iloc[event_at - 1]) if event_at > 0 else np.nan
    hits = np.flatnonzero(cand[event_at:])
    delay = int(hits[0]) if len(hits) else -1
    end_idx = event_at + max(int(event_len), 1)
    rec = -1
    for i in range(end_idx, len(sim)):
        if abs(float(sim["filtered_mean"].iloc[i]) - pre) < tolerance * 0.2:
            rec = i - end_idx
            break
    asym_idx = min(len(sim) - 1, event_at + 90)
    asym = float(sim["filtered_mean"].iloc[asym_idx])
    target = pre + 0.5 * (asym - pre)
    above = sim["filtered_mean"].to_numpy(dtype=float)[event_at:]
    reached = np.flatnonzero(above >= target) if asym >= pre else \
        np.flatnonzero(above <= target)
    adjust50 = int(reached[0]) if len(reached) else -1
    return {"delay": delay, "false_alarms_pre": int(cand[:event_at].sum()),
            "recover_lag": rec, "adjust50_lag": adjust50,
            "pre_event_filtered": pre, "asymptote_filtered": asym}


def scenario_metrics(sim: pd.DataFrame, event_at: int, event_len: int = 0) -> dict:
    """Simple response metrics around an event index in a filtered simulation."""
    pre = float(sim["filtered_mean"].iloc[event_at - 1]) if event_at > 0 else np.nan
    window = sim.iloc[event_at:event_at + max(event_len, 1)]
    return {
        "pre_event_filtered": pre,
        "max_abs_filtered_move": float((window["filtered_mean"] - pre).abs().max()),
        "max_abs_deviation": float(window["deviation"].abs().max()),
        "n_deviation_breach_0.10": int((window["deviation"].abs() > 0.10).sum()),
        "end_filtered": float(window["filtered_mean"].iloc[-1]),
    }
