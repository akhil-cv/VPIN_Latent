"""
Beta state-space model for bounded VPIN/RFOI observations.

Model
-----
y_t | x_t ~ Beta(phi * mu_t, phi * (1 - mu_t))
mu_t = logistic(x_t)

x_t = level + rho * (x_{t-1} - level) + eta_t
eta_t ~ Normal(0, q)

The Beta observation is transformed with logit(y). Its exact conditional
mean and variance are expressed using digamma/trigamma functions. An
extended Kalman filter (EKF) is used for sequential state filtering.

Calibration
-----------
Parameters are estimated by minimising the EKF Gaussian innovation
negative log-likelihood over the configured inclusive calibration dates.
All valid observations in that date range are used. The monitoring interval
[a, b] is NOT a calibration filter: it only creates a separate boundary flag.

Toxicity
--------
The script marks (but does not remove) observations that breach either:
    1. the configured monitoring boundary [a, b], or
    2. the absolute deviation tolerance from the one-step-ahead predicted
       Beta mean.

These are separate flags. `toxicity_candidate` is the deviation-tolerance
flag by default; the boundary flag is retained independently.

This is an approximate state-space filter, not an exact Bayesian filter.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, digamma, polygamma, ndtri


@dataclass
class BetaStateConfig:
    """Configuration for Beta state-space calibration and filtering."""

    calibration_start_day: str
    calibration_end_day: str
    observation_col: str = "flow_imbalance"
    lower_bound: float = 0.0
    upper_bound: float = 1.0
    tolerance: float = 0.10
    concentration_init: float = 30.0
    rho_init: float = 0.90
    process_var_init: float = 0.05
    min_observations: int = 30
    epsilon: float = 1e-6
    maxiter: int = 500
    predictive_q_low: float = 0.01
    predictive_q_high: float = 0.99
    # Block-anchor forecast horizons in PERIODS (buckets of this series),
    # same for every clock/interval: at the end of each block of h actuals
    # (anchor index h-1, 2h-1, ...), forecast the next h buckets from the
    # filtered state. Columns fc_h1/fc_h5/fc_h15 are target-aligned.
    # Empty tuple disables forecast columns.
    forecast_steps: tuple[int, ...] = (1, 5, 15)


def _validate_config(config: BetaStateConfig) -> None:
    if not (0.0 <= config.lower_bound < config.upper_bound <= 1.0):
        raise ValueError("Require 0 <= lower_bound < upper_bound <= 1.")
    if config.tolerance < 0:
        raise ValueError("tolerance must be non-negative.")
    if not (0.0 < config.epsilon < 0.5):
        raise ValueError("epsilon must lie between 0 and 0.5.")
    if config.concentration_init <= 0:
        raise ValueError("concentration_init must be positive.")
    if not (-0.99 < config.rho_init < 0.99):
        raise ValueError("rho_init must be between -0.99 and 0.99.")
    if config.process_var_init <= 0:
        raise ValueError("process_var_init must be positive.")
    if config.min_observations < 5:
        raise ValueError("min_observations must be at least 5.")
    if not (0.0 < config.predictive_q_low < config.predictive_q_high < 1.0):
        raise ValueError("Require 0 < predictive_q_low < predictive_q_high < 1.")
    steps = tuple(config.forecast_steps)
    if any(int(s) < 1 for s in steps) or len(set(steps)) != len(steps):
        raise ValueError("forecast_steps must be distinct positive integers.")


def _beta_logit_moments(x: float, concentration: float) -> tuple[float, float, float]:
    """Return E[logit(Y)|x], Var[logit(Y)|x], and derivative w.r.t. x."""
    mu = float(expit(x))
    alpha = max(mu * concentration, 1e-8)
    beta = max((1.0 - mu) * concentration, 1e-8)

    mean = float(digamma(alpha) - digamma(beta))
    variance = float(polygamma(1, alpha) + polygamma(1, beta))
    derivative = float(
        concentration * mu * (1.0 - mu)
        * (polygamma(1, alpha) + polygamma(1, beta))
    )
    return mean, max(variance, 1e-10), max(derivative, 1e-10)


def _ekf_filter(
    y: np.ndarray,
    level: float,
    rho: float,
    process_var: float,
    concentration: float,
    epsilon: float,
    q_low: float = 0.01,
    q_high: float = 0.99,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """
    Run EKF on logit-transformed Beta observations.

    Missing (non-finite) observations are prediction-only steps: the state
    transition still advances one bucket, but no measurement update occurs
    and the standardised innovation stays NaN. Returns NLL, predicted
    means, filtered means, predicted state variances, standardised
    innovations, filtered states, and the lower/upper predictive bounds at
    the one-step-ahead predicted mean. The bounds are the logit-normal
    EKF predictive quantiles expit(h + z_q * sqrt(innovation_var)), so they
    integrate both Beta observation variance (on the logit scale) and
    predicted state uncertainty; they are an EKF approximation, not exact
    Beta posterior-predictive quantiles.
    """
    y_raw = np.asarray(y, dtype=float)
    y = np.clip(y_raw, epsilon, 1.0 - epsilon)
    z = np.log(y / (1.0 - y))

    n = len(y)
    predicted_mean = np.full(n, np.nan)
    filtered_mean = np.full(n, np.nan)
    predicted_state_var = np.full(n, np.nan)
    std_innovation = np.full(n, np.nan)
    filtered_state = np.full(n, np.nan)
    filtered_state_var = np.full(n, np.nan)
    logit_mean = np.full(n, np.nan)
    innovation_var_all = np.full(n, np.nan)

    # Initialise at the stationary state mean with a conservative variance.
    x_filt = float(level)
    p_filt = max(process_var / max(1.0 - rho * rho, 1e-3), 0.05)
    nll = 0.0
    failed = False

    for i in range(n):
        if i == 0:
            x_pred = x_filt
            p_pred = p_filt
        else:
            x_pred = level + rho * (x_filt - level)
            p_pred = rho * rho * p_filt + process_var

        predicted_mean[i] = float(expit(x_pred))
        predicted_state_var[i] = p_pred

        h, obs_var, h_prime = _beta_logit_moments(
            x_pred, concentration
        )
        innovation_var = h_prime * h_prime * p_pred + obs_var
        logit_mean[i] = h
        innovation_var_all[i] = innovation_var

        if not np.isfinite(innovation_var) or innovation_var <= 0:
            failed = True
            break

        if not np.isfinite(y_raw[i]):
            x_filt = x_pred
            p_filt = p_pred
            filtered_mean[i] = float(expit(x_filt))
            filtered_state[i] = x_filt
            filtered_state_var[i] = p_filt
            continue

        innovation = z[i] - h

        gain = p_pred * h_prime / innovation_var
        x_filt = x_pred + gain * innovation
        p_filt = max(p_pred - gain * h_prime * p_pred, 1e-10)

        filtered_mean[i] = float(expit(x_filt))
        std_innovation[i] = innovation / np.sqrt(innovation_var)
        filtered_state[i] = x_filt
        filtered_state_var[i] = p_filt

        nll += 0.5 * (
            np.log(2.0 * np.pi * innovation_var)
            + innovation * innovation / innovation_var
        )

    pred_q_low = np.full(n, np.nan)
    pred_q_high = np.full(n, np.nan)
    finite = np.isfinite(logit_mean) & np.isfinite(innovation_var_all)
    if finite.any():
        sd = np.sqrt(innovation_var_all[finite])
        pred_q_low[finite] = expit(logit_mean[finite] + ndtri(q_low) * sd)
        pred_q_high[finite] = expit(logit_mean[finite] + ndtri(q_high) * sd)

    return (
        1e100 if failed else float(nll), predicted_mean, filtered_mean,
        predicted_state_var, std_innovation, filtered_state,
        pred_q_low, pred_q_high, filtered_state_var,
    )


def _calibrate_parameters(
    y: np.ndarray,
    config: BetaStateConfig,
) -> dict[str, float]:
    """Estimate latent level, persistence, process variance and concentration."""
    y = np.clip(np.asarray(y, dtype=float), config.epsilon, 1.0 - config.epsilon)
    if len(y) < config.min_observations:
        raise ValueError(
            f"Only {len(y)} calibration observations; "
            f"need at least {config.min_observations}."
        )

    sample_mean = float(np.clip(y.mean(), 0.02, 0.98))
    level_init = float(np.log(sample_mean / (1.0 - sample_mean)))

    # Optimise unconstrained parameters and map to valid ranges.
    def unpack(theta: np.ndarray) -> tuple[float, float, float, float]:
        level = float(theta[0])
        rho = float(0.995 * np.tanh(theta[1]))
        process_var = float(np.exp(np.clip(theta[2], -12.0, 3.0)))
        concentration = float(np.exp(np.clip(theta[3], np.log(2.0), np.log(5000.0))))
        return level, rho, process_var, concentration

    theta0 = np.array([
        level_init,
        np.arctanh(np.clip(config.rho_init / 0.995, -0.98, 0.98)),
        np.log(config.process_var_init),
        np.log(config.concentration_init),
    ])

    def objective(theta: np.ndarray) -> float:
        level, rho, q, phi = unpack(theta)
        result = _ekf_filter(
            y, level, rho, q, phi, config.epsilon
        )[0]
        return result if np.isfinite(result) else 1e100

    fit = minimize(
        objective,
        theta0,
        method="L-BFGS-B",
        options={"maxiter": config.maxiter},
    )
    if not np.isfinite(fit.fun):
        raise RuntimeError("Beta state-space calibration failed.")

    level, rho, q, phi = unpack(fit.x)
    return {
        "level": level,
        "rho": rho,
        "process_var": q,
        "concentration": phi,
        "calibration_nll": float(fit.fun),
        "optimizer_success": bool(fit.success),
        "optimizer_message": str(fit.message),
        "optimizer_iterations": int(fit.nit),
    }


def fit_beta_state(
    data: pd.DataFrame,
    config: BetaStateConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Calibrate on configured dates and filter the complete supplied series.

    Input
    -----
    One clock's output from imbalance.run_imbalance(), containing at least:
        symbol, day, bucket_start, observation_col

    Calibration date endpoints are inclusive. The date column should contain
    exchange-local trading dates, as produced by data.py/clocks.py.

    Output
    ------
    result:
        Original rows plus predicted/filtered states, deviations, tolerance
        bands, monitoring-boundary flags, and toxicity-candidate flags.
    parameters:
        Fitted parameters and calibration metadata.
    """
    _validate_config(config)
    required = {"symbol", "day", "bucket_start", config.observation_col}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")

    df = data.copy()
    df["day"] = pd.to_datetime(df["day"]).dt.date
    start_day = pd.Timestamp(config.calibration_start_day).date()
    end_day = pd.Timestamp(config.calibration_end_day).date()
    if start_day > end_day:
        raise ValueError("Calibration start date must not exceed end date.")

    df = df.sort_values(
        ["symbol", "day", "bucket_start"], kind="stable"
    ).reset_index(drop=True)

    observation = pd.to_numeric(df[config.observation_col], errors="coerce")
    valid = observation.notna() & np.isfinite(observation)
    if ((observation[valid] < 0) | (observation[valid] > 1)).any():
        raise ValueError("Beta observations must lie in [0, 1].")

    calibration_mask = (
        valid
        & (df["day"] >= start_day)
        & (df["day"] <= end_day)
    )
    calibration_values = observation[calibration_mask].to_numpy(dtype=float)
    params = _calibrate_parameters(calibration_values, config)

    # Filter independently per symbol. The fitted parameters are shared across
    # symbols in this input DataFrame; for single-symbol work this is direct.
    output_parts = []
    for symbol, group in df.groupby("symbol", sort=False, observed=True):
        group = group.copy().reset_index(drop=True)
        y = pd.to_numeric(
            group[config.observation_col], errors="coerce"
        ).to_numpy(dtype=float)
        valid_y = np.isfinite(y)

        group["predicted_mean"] = np.nan
        group["filtered_mean"] = np.nan
        group["predicted_state_variance"] = np.nan
        group["standardised_innovation"] = np.nan
        group["deviation"] = np.nan
        group["tolerance_lower"] = np.nan
        group["tolerance_upper"] = np.nan

        group["pred_q01"] = np.nan
        group["pred_q99"] = np.nan
        for _s in config.forecast_steps:
            group[f"fc_h{int(_s)}"] = np.nan
            group[f"fc_var_h{int(_s)}"] = np.nan
            group[f"deviation_h{int(_s)}"] = np.nan
            group[f"toxicity_candidate_h{int(_s)}"] = False
            group[f"toxicity_direction_h{int(_s)}"] = "none"
        if valid_y.any():
            # Filter the complete row sequence: missing observations are
            # prediction-only steps inside _ekf_filter, so warm-up gaps do
            # not compress the latent transition horizon.
            _, pred, filt, pvar, zscore, states, qlo, qhi, p_filt_arr = _ekf_filter(
                y,
                params["level"],
                params["rho"],
                params["process_var"],
                params["concentration"],
                config.epsilon,
                q_low=config.predictive_q_low,
                q_high=config.predictive_q_high,
            )
            group["predicted_mean"] = pred
            group["filtered_mean"] = filt
            group["predicted_state_variance"] = pvar
            group.loc[valid_y, "standardised_innovation"] = zscore[valid_y]
            group.loc[valid_y, "deviation"] = y[valid_y] - pred[valid_y]
            group["pred_q01"] = qlo
            group["pred_q99"] = qhi
            group["tolerance_lower"] = np.maximum(
                0.0, pred - config.tolerance
            )
            group["tolerance_upper"] = np.minimum(
                1.0, pred + config.tolerance
            )

            # Block-anchor multi-horizon forecasts (target-aligned): for
            # horizon h periods, anchors sit at block ends a = h-1, 2h-1,
            # ... (after h actuals). From the filtered state at a, forecast
            # the next h buckets: x_{a+j|a} = c + rho^j (x_{a|a} - c),
            # Var = rho^{2j} P_{a|a} + q (1 - rho^{2j}) / (1 - rho^2),
            # written into rows a+1..a+h. The first block has no anchor
            # (NaN); fc_h1 therefore equals predicted_mean shifted into
            # target alignment (identical values to predicted_mean).
            level, rho, q_var = (params["level"], params["rho"],
                                 params["process_var"])
            denom = max(1.0 - rho * rho, 1e-10)
            for _s in config.forecast_steps:
                h = int(_s)
                fc = np.full(len(y), np.nan)
                fc_var = np.full(len(y), np.nan)
                for a in range(h - 1, len(y), h):
                    if not np.isfinite(states[a]):
                        continue
                    for j in range(1, h + 1):
                        idx = a + j
                        if idx >= len(y):
                            break
                        rho_j = rho ** j
                        fc[idx] = float(expit(
                            level + rho_j * (states[a] - level)
                        ))
                        fc_var[idx] = float(
                            (rho_j ** 2) * p_filt_arr[a]
                            + q_var * (1.0 - rho_j ** 2) / denom
                        )
                group[f"fc_h{h}"] = fc
                group[f"fc_var_h{h}"] = fc_var
                # Per-horizon deviation vs the same-row block forecast and
                # its tolerance breach (h=1 reproduces `deviation` above).
                dev_h = y - fc
                group[f"deviation_h{h}"] = dev_h
                breach_h = np.isfinite(dev_h) & (np.abs(dev_h) > config.tolerance)
                group[f"toxicity_candidate_h{h}"] = breach_h
                group[f"toxicity_direction_h{h}"] = np.select(
                    [dev_h > config.tolerance, dev_h < -config.tolerance],
                    ["positive", "negative"], default="none",
                )

        group["monitoring_lower"] = config.lower_bound
        group["monitoring_upper"] = config.upper_bound
        group["boundary_breach"] = (
            group[config.observation_col].notna()
            & (
                (group[config.observation_col] < config.lower_bound)
                | (group[config.observation_col] > config.upper_bound)
            )
        )
        group["deviation_breach"] = (
            group["deviation"].abs() > config.tolerance
        )
        group["toxicity_candidate"] = group["deviation_breach"].fillna(False)
        group["toxicity_direction"] = np.select(
            [
                group["deviation"] > config.tolerance,
                group["deviation"] < -config.tolerance,
            ],
            ["positive", "negative"],
            default="none",
        )
        group["model_symbol"] = symbol
        output_parts.append(group)

    result = pd.concat(output_parts, ignore_index=True) if output_parts else df

    params.update({
        "calibration_start_day": str(start_day),
        "calibration_end_day": str(end_day),
        "calibration_observations": int(calibration_mask.sum()),
        "observation_col": config.observation_col,
        "monitoring_lower": config.lower_bound,
        "monitoring_upper": config.upper_bound,
        "tolerance": config.tolerance,
        "predictive_q_low": config.predictive_q_low,
        "predictive_q_high": config.predictive_q_high,
        "forecast_steps": [int(s) for s in config.forecast_steps],
        "forecast_columns": [f"fc_h{int(s)}" for s in config.forecast_steps],
        "filter_method": "EKF on logit-Beta observation moments",
    })
    return result, params
