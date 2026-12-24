"""
Bulk Volume Classification (BVC) for VPIN_Latent.

Supports:
    - Normal CDF (default)
    - Student-t CDF (optional)

Input is a bucket DataFrame produced by clocks.py. BVC estimates the buy/sell
volume split from standardised bucket returns; it does not identify actual
aggressor-side trades.

The volatility scale is estimated using past bucket returns only, grouped by
symbol. The first bucket of each symbol/day has no same-day return and is
assigned a neutral buy fraction of 0.5.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import t as student_t


def _validate_buckets(buckets: pd.DataFrame) -> pd.DataFrame:
    required = {
        "symbol", "day", "bucket_start", "bucket_end",
        "open", "high", "low", "close", "volume", "n_trades",
    }
    missing = required.difference(buckets.columns)
    if missing:
        raise ValueError(f"Missing bucket columns: {sorted(missing)}")

    df = buckets.copy()
    if df.empty:
        return df

    for col in ("bucket_start", "bucket_end"):
        if not isinstance(df[col].dtype, pd.DatetimeTZDtype):
            raise ValueError(f"{col} must contain timezone-aware timestamps.")

    numeric = ["close", "volume", "n_trades"]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[["close", "volume", "n_trades"]].isna().any().any():
        raise ValueError("Null or non-numeric close, volume, or n_trades.")
    if (df["close"] <= 0).any() or (df["volume"] <= 0).any():
        raise ValueError("Bucket close and volume must be positive.")

    sort_cols = ["symbol", "day", "bucket_start"]
    return df.sort_values(sort_cols, kind="stable").reset_index(drop=True)


def _cdf(z: np.ndarray, method: str, student_t_df: float) -> np.ndarray:
    if method == "normal":
        return ndtr(z)
    if method == "student_t":
        if student_t_df <= 0:
            raise ValueError("student_t_df must be positive.")
        return student_t.cdf(z, df=student_t_df)
    raise ValueError("cdf_method must be 'normal' or 'student_t'.")


def classify_buckets(
    buckets: pd.DataFrame,
    cdf_method: str = "normal",
    volatility_window: int = 50,
    volatility_min_periods: int = 5,
    student_t_df: float = 5.0,
    sigma_floor: float = 1e-8,
) -> pd.DataFrame:
    """
    Apply BVC to one clock's bucket DataFrame.

    Parameters
    ----------
    buckets:
        One DataFrame from clocks.py.
    cdf_method:
        'normal' (default) or 'student_t'.
    volatility_window:
        Maximum number of prior bucket returns used for volatility.
    volatility_min_periods:
        Minimum number of prior returns required for a volatility estimate.
        Until available, the bucket receives a neutral BVC split (50/50).
    student_t_df:
        Degrees of freedom for the Student-t CDF.
    sigma_floor:
        Lower bound for a valid estimated volatility.

    Returns
    -------
    DataFrame preserving input columns and adding:
        return, sigma, z_score, buy_fraction, buy_volume, sell_volume,
        signed_imbalance, abs_imbalance, cdf_method.
    """
    if volatility_window <= 0:
        raise ValueError("volatility_window must be positive.")
    if not 1 <= volatility_min_periods <= volatility_window:
        raise ValueError(
            "volatility_min_periods must be between 1 and volatility_window."
        )
    if sigma_floor <= 0:
        raise ValueError("sigma_floor must be positive.")
    if cdf_method not in {"normal", "student_t"}:
        raise ValueError("cdf_method must be 'normal' or 'student_t'.")
    if cdf_method == "student_t" and student_t_df <= 0:
        raise ValueError("student_t_df must be positive.")

    df = _validate_buckets(buckets)
    if df.empty:
        for col in (
            "return", "sigma", "z_score", "buy_fraction", "buy_volume",
            "sell_volume", "signed_imbalance", "abs_imbalance", "cdf_method",
        ):
            df[col] = pd.Series(dtype="object")
        return df

    # Calculate close-to-close log returns within each symbol and trading day.
    # The first bucket of every day is deliberately undefined.
    df["return"] = (
        df.groupby(["symbol", "day"], sort=False)["close"]
        .transform(lambda x: np.log(x / x.shift(1)))
    )

    # Volatility is estimated from prior returns only. The shift prevents the
    # current return from entering its own BVC volatility estimate.
    df["sigma"] = np.nan
    for _, idx in df.groupby("symbol", sort=False).groups.items():
        returns = df.loc[idx, "return"]
        prior_returns = returns.shift(1)
        sigma = prior_returns.rolling(
            window=volatility_window,
            min_periods=volatility_min_periods,
        ).std(ddof=1)
        df.loc[idx, "sigma"] = sigma.to_numpy()

    valid = (
        df["return"].notna()
        & df["sigma"].notna()
        & np.isfinite(df["sigma"])
        & (df["sigma"] > sigma_floor)
    )

    df["z_score"] = np.nan
    df.loc[valid, "z_score"] = (
        df.loc[valid, "return"] / df.loc[valid, "sigma"]
    )

    df["buy_fraction"] = 0.5
    if valid.any():
        cdf_values = _cdf(
            df.loc[valid, "z_score"].to_numpy(dtype=float),
            method=cdf_method,
            student_t_df=student_t_df,
        )
        df.loc[valid, "buy_fraction"] = cdf_values

    # Guard against floating-point excursions beyond [0, 1].
    df["buy_fraction"] = df["buy_fraction"].clip(0.0, 1.0)
    df["buy_volume"] = df["volume"] * df["buy_fraction"]
    df["sell_volume"] = df["volume"] - df["buy_volume"]
    df["signed_imbalance"] = (
        (df["buy_volume"] - df["sell_volume"]) / df["volume"]
    )
    df["abs_imbalance"] = df["signed_imbalance"].abs()
    df["cdf_method"] = cdf_method

    return df


def run_bvc(
    clocks: Mapping[str, pd.DataFrame],
    cdf_method: str = "normal",
    volatility_window: int = 50,
    volatility_min_periods: int = 5,
    student_t_df: float = 5.0,
    sigma_floor: float = 1e-8,
) -> dict[str, pd.DataFrame]:
    """
    Apply the same BVC configuration independently to every clock.

    Parameters mirror classify_buckets().
    """
    return {
        name: classify_buckets(
            buckets,
            cdf_method=cdf_method,
            volatility_window=volatility_window,
            volatility_min_periods=volatility_min_periods,
            student_t_df=student_t_df,
            sigma_floor=sigma_floor,
        )
        for name, buckets in clocks.items()
    }


def compare_bvc_cdfs(
    clocks: Mapping[str, pd.DataFrame],
    volatility_window: int = 50,
    volatility_min_periods: int = 5,
    student_t_df: float = 5.0,
    sigma_floor: float = 1e-8,
) -> dict[str, dict[str, pd.DataFrame]]:
    """
    Run both CDF methods for each clock.

    Returns
    -------
    {
        "normal": {"calendar": DataFrame, ...},
        "student_t": {"calendar": DataFrame, ...}
    }
    """
    settings = {
        "volatility_window": volatility_window,
        "volatility_min_periods": volatility_min_periods,
        "student_t_df": student_t_df,
        "sigma_floor": sigma_floor,
    }
    return {
        method: run_bvc(clocks, cdf_method=method, **settings)
        for method in ("normal", "student_t")
    }
