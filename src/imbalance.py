"""
VPIN and RFOI calculations for VPIN_Latent.

The calculations use BVC-estimated buy/sell volume:
    bucket_imbalance = abs(buy_volume - sell_volume)

For the volume clock, the rolling ratio is labelled VPIN.
For calendar, transaction and multifractal clocks, it is labelled RFOI.

Both use:
    sum(abs(buy_volume - sell_volume)) / sum(total_volume)

This module does not perform BVC itself. Its input is the output of
bvc.classify_buckets() or bvc.run_bvc().

By default, rolling windows reset at each symbol/trading-day boundary to
avoid carrying flow information across sessions. Set reset_daily=False to
allow a continuous rolling window across days for each symbol.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd
from scipy.special import ndtr


REQUIRED_COLUMNS = {
    "symbol",
    "day",
    "bucket_start",
    "volume",
    "buy_volume",
    "sell_volume",
}


def _validate_bvc(bvc: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS.difference(bvc.columns)
    if missing:
        raise ValueError(f"Missing BVC columns: {sorted(missing)}")

    df = bvc.copy()
    if df.empty:
        return df

    for col in ("volume", "buy_volume", "sell_volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[["volume", "buy_volume", "sell_volume"]].isna().any().any():
        raise ValueError("Null or non-numeric BVC volume values found.")
    if (df["volume"] <= 0).any():
        raise ValueError("Bucket volume must be positive.")
    if (df[["buy_volume", "sell_volume"]] < 0).any().any():
        raise ValueError("Buy and sell volumes cannot be negative.")

    # BVC should conserve bucket volume, up to floating-point tolerance.
    total = df["buy_volume"] + df["sell_volume"]
    if not np.allclose(total, df["volume"], rtol=1e-9, atol=1e-8):
        raise ValueError("BVC buy_volume + sell_volume does not equal volume.")

    return df.sort_values(
        ["symbol", "day", "bucket_start"], kind="stable"
    ).reset_index(drop=True)


def calculate_flow_imbalance(
    bvc: pd.DataFrame,
    window: int = 50,
    min_periods: int | None = None,
    clock_name: str | None = None,
    reset_daily: bool = True,
    threshold_window: int = 500,
    threshold_quantile: float = 0.95,
    threshold_min_periods: int = 100,
    threshold_mode: str = "rolling",
    cdf_window: int = 50,
) -> pd.DataFrame:
    """
    Calculate rolling VPIN/RFOI from BVC bucket volumes.

    Parameters
    ----------
    bvc:
        BVC output for one clock.
    window:
        Number of buckets in the rolling window.
    min_periods:
        Minimum observations required. Defaults to `window`, so the measure
        is NaN until a complete window is available.
    clock_name:
        Optional clock label. If omitted, use the input `clock` column when
        available; otherwise infer "volume" if all buckets are volume-clock
        buckets, and "rfoi" for any other clock.
    reset_daily:
        If True, rolling sums restart at each symbol/day boundary.
    threshold_window, threshold_quantile, threshold_min_periods, threshold_mode:
        Causal Stage-8-style exceedance threshold on `flow_imbalance`
        (VPIN `stage8b_detect_abnormal_rfoi`): `flow_threshold` is the
        `threshold_quantile` quantile of preceding flow values only
        (`shift(1)`, current bucket excluded) over the preceding
        `threshold_window` values ("rolling") or all preceding values
        ("expanding"), requiring `threshold_min_periods` valid past
        values. `high_flow`/`abnormal_rfoi` = `flow_imbalance >
        flow_threshold`; `event_id` numbers contiguous exceedance
        episodes per group. Computed independently per symbol (and per
        day when `reset_daily`). By construction roughly
        `1 - threshold_quantile` of valid buckets exceed it; it captures
        flow extreme relative to the recent regime (e.g. exogenous
        volume surges), not absolute toxicity. Note the warm-up scales
        with bucket count: 500 buckets is ~1.3 days at 1-min but ~20
        days at 15-min.
    cdf_window:
        Reference window (past-only, full window required) for
        `flow_cdf_normal`; decoupled from the Stage-8 threshold window
        (VPIN `RFOI_CDF_WINDOW=50`).

    Returns
    -------
    DataFrame with:
        bucket_abs_imbalance, rolling_abs_imbalance, rolling_volume,
        flow_imbalance, flow_measure, flow_window, flow_min_periods,
        flow_threshold/rfoi_threshold, high_flow/abnormal_rfoi, event_id,
        vpin_mean_oi (legacy unweighted mean-OI VPIN on the same buckets),
        flow_cdf_normal (past-only normal CDF of flow_imbalance).
    """
    if window <= 0:
        raise ValueError("window must be positive.")
    if min_periods is None:
        min_periods = window
    if not 1 <= min_periods <= window:
        raise ValueError("min_periods must be between 1 and window.")
    if threshold_window < 2 or not 1 <= threshold_min_periods <= threshold_window:
        raise ValueError("Require threshold_window >= 2 and "
                         "1 <= threshold_min_periods <= threshold_window.")
    if not 0.0 < threshold_quantile < 1.0:
        raise ValueError("threshold_quantile must lie between 0 and 1.")
    if threshold_mode not in {"rolling", "expanding"}:
        raise ValueError("threshold_mode must be 'rolling' or 'expanding'.")
    if cdf_window < 2:
        raise ValueError("cdf_window must be at least 2.")

    df = _validate_bvc(bvc)
    if df.empty:
        for col in (
            "bucket_abs_imbalance",
            "rolling_abs_imbalance",
            "rolling_volume",
            "flow_imbalance",
            "flow_measure",
            "flow_window",
            "flow_min_periods",
            "flow_threshold",
            "rfoi_threshold",
            "high_flow",
            "abnormal_rfoi",
            "event_id",
            "vpin_mean_oi",
            "flow_cdf_normal",
        ):
            df[col] = pd.Series(dtype="object")
        return df

    df["bucket_abs_imbalance"] = (
        df["buy_volume"] - df["sell_volume"]
    ).abs()

    group_cols = ["symbol", "day"] if reset_daily else ["symbol"]
    grouped = df.groupby(group_cols, sort=False, observed=True)

    df["rolling_abs_imbalance"] = grouped[
        "bucket_abs_imbalance"
    ].transform(
        lambda x: x.rolling(window=window, min_periods=min_periods).sum()
    )
    df["rolling_volume"] = grouped["volume"].transform(
        lambda x: x.rolling(window=window, min_periods=min_periods).sum()
    )

    df["flow_imbalance"] = (
        df["rolling_abs_imbalance"] / df["rolling_volume"]
    ).clip(0.0, 1.0)

    # Legacy mean-OI VPIN (VPIN stage3 add_vpin_mean_oi): unweighted rolling
    # mean of per-bucket |buy-sell|/volume on the same buckets.
    bucket_oi = df["bucket_abs_imbalance"] / df["volume"]
    df["vpin_mean_oi"] = bucket_oi.groupby(
        [df[c] for c in group_cols], sort=False, observed=True
    ).transform(
        lambda x: x.rolling(window=window, min_periods=min_periods).mean()
    )

    # Past-only normal CDF of the flow measure (VPIN add_rfoi_cdf_normal):
    # bucket t is scored against the previous `cdf_window` values.
    def _past_cdf(x: pd.Series) -> pd.Series:
        past = x.shift(1)
        mu = past.rolling(window=cdf_window, min_periods=cdf_window).mean()
        sd = past.rolling(window=cdf_window,
                          min_periods=cdf_window).std(ddof=1)
        return pd.Series(ndtr((x - mu) / sd.where(sd > 0)),
                         index=x.index)

    df["flow_cdf_normal"] = df.groupby(
        group_cols, sort=False, observed=True
    )["flow_imbalance"].transform(_past_cdf)

    # Causal Stage-8 threshold on flow_imbalance (VPIN stage8b): past-only
    # rolling/expanding quantile, current bucket excluded.
    def _past_quantile(x: pd.Series) -> pd.Series:
        past = x.shift(1)
        if threshold_mode == "expanding":
            return past.expanding(
                min_periods=threshold_min_periods
            ).quantile(threshold_quantile)
        return past.rolling(
            window=threshold_window, min_periods=threshold_min_periods
        ).quantile(threshold_quantile)

    df["flow_threshold"] = df.groupby(
        group_cols, sort=False, observed=True
    )["flow_imbalance"].transform(_past_quantile)
    df["rfoi_threshold"] = df["flow_threshold"]
    df["high_flow"] = (
        df["flow_imbalance"].notna()
        & df["flow_threshold"].notna()
        & (df["flow_imbalance"] > df["flow_threshold"])
    )
    df["abnormal_rfoi"] = df["high_flow"]

    def _event_ids(flag: pd.Series) -> pd.Series:
        return flag.ne(flag.shift(fill_value=False)).cumsum().where(flag)

    df["event_id"] = df.groupby(
        group_cols, sort=False, observed=True
    )["abnormal_rfoi"].transform(_event_ids)

    if clock_name is None:
        if "clock" in df.columns and df["clock"].nunique() == 1:
            clock_name = str(df["clock"].iloc[0])
        else:
            clock_name = "unspecified"

    measure = "VPIN" if clock_name.split("_")[0] == "volume" else "RFOI"
    df["flow_measure"] = measure
    df["flow_window"] = int(window)
    df["flow_min_periods"] = int(min_periods)

    return df


def run_imbalance(
    bvc_results: Mapping[str, pd.DataFrame],
    window: int = 50,
    min_periods: int | None = None,
    reset_daily: bool = True,
    threshold_window: int = 500,
    threshold_quantile: float = 0.95,
    threshold_min_periods: int = 100,
    threshold_mode: str = "rolling",
    cdf_window: int = 50,
) -> dict[str, pd.DataFrame]:
    """
    Calculate the flow-imbalance measure for every clock's BVC output.

    The volume clock is labelled VPIN; all other clocks are labelled RFOI.
    """
    output = {}
    for clock_name, bvc_df in bvc_results.items():
        output[clock_name] = calculate_flow_imbalance(
            bvc_df,
            window=window,
            min_periods=min_periods,
            clock_name=clock_name,
            reset_daily=reset_daily,
            threshold_window=threshold_window,
            threshold_quantile=threshold_quantile,
            threshold_min_periods=threshold_min_periods,
            threshold_mode=threshold_mode,
            cdf_window=cdf_window,
        )
    return output
