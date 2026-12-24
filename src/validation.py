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
    """Conditional PIT: F_Beta(y_t; phi*mu_pred, phi*(1-mu_pred))."""
    ok = frame["flow_imbalance"].notna() & frame["predicted_mean"].notna()
    sub = frame.loc[ok]
    mu = sub["predicted_mean"].to_numpy(dtype=float)
    return _stats.beta.cdf(sub["flow_imbalance"].to_numpy(dtype=float),
                            phi * mu, phi * (1 - mu))


# --------------------------------------------------------------------- scores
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
                    shift_at=None, shift_size=0.0) -> np.ndarray:
    """Simulate latent AR(1) + Beta observations; optional obs shock / latent shift."""
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    state = float(level)
    for t in range(n):
        state = level + rho * (state - level) + rng.normal(0, np.sqrt(q))
        x[t] = state
    if shift_at is not None:
        x[shift_at:] += shift_size
    mu = expit(x)
    y = rng.beta(phi * mu, phi * (1 - mu))
    if shock_at is not None and shock_len > 0:
        y[shock_at:shock_at + shock_len] = np.clip(
            y[shock_at:shock_at + shock_len] + shock_size, 0.001, 0.999)
    return y


def filter_series(y, level, rho, q, phi, eps: float = 1e-6) -> pd.DataFrame:
    """Run the existing EKF on a simulated series with fixed parameters."""
    _nll, pred, filt, _pv, zscore, _states, _q1, _q2, _pf = _ekf_filter(
        np.asarray(y, dtype=float), level, rho, q, phi, eps)
    y = np.asarray(y, dtype=float)
    return pd.DataFrame({"y": y, "predicted_mean": pred, "filtered_mean": filt,
                         "deviation": y - pred, "standardised_innovation": zscore})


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
