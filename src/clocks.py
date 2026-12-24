"""
Sampling clocks for VPIN_Latent.

Builds four bucket schemes from canonical trade data:
    1. Calendar-time buckets
    2. Fixed transaction-count buckets
    3. Fixed cumulative-volume buckets
    4. One equally weighted multifractal-inspired activity clock

Expected input columns:
    ts, day, symbol, price, vol

`ts` must be timezone-aware. The module contains pure functions and does not
depend on notebooks, so it can be called by a future CLI pipeline.

Volume and transaction buckets never split an individual trade. Consequently,
the realised bucket size can exceed its target by the final trade.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


BUCKET_COLUMNS = [
    "symbol",
    "day",
    "clock",
    "bucket_no",
    "bucket_start",
    "bucket_end",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "n_trades",
    "duration_seconds",
]


def _validate_input(trades: pd.DataFrame) -> pd.DataFrame:
    required = {"ts", "day", "symbol", "price", "vol"}
    missing = required.difference(trades.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")
    if not isinstance(trades["ts"].dtype, pd.DatetimeTZDtype):
        raise ValueError("trades['ts'] must contain timezone-aware timestamps.")
    if trades[["ts", "symbol", "price", "vol"]].isna().any().any():
        raise ValueError("Null values found in required trade columns.")
    if (trades["price"] <= 0).any() or (trades["vol"] <= 0).any():
        raise ValueError("Prices and volumes must be positive.")

    out = trades.copy()
    out = out.sort_values(["symbol", "day", "ts"], kind="stable")
    return out.reset_index(drop=True)


def _aggregate_assigned(
    trades: pd.DataFrame,
    clock: str,
    bucket_key: str,
) -> pd.DataFrame:
    """Aggregate trades carrying an internal bucket assignment."""
    rows = []
    for (symbol, day, bucket_no), group in trades.groupby(
        ["symbol", "day", bucket_key], sort=True, observed=True
    ):
        group = group.sort_values("ts", kind="stable")
        rows.append({
            "symbol": symbol,
            "day": day,
            "clock": clock,
            "bucket_no": int(bucket_no),
            "bucket_start": group["ts"].iloc[0],
            "bucket_end": group["ts"].iloc[-1],
            "open": float(group["price"].iloc[0]),
            "high": float(group["price"].max()),
            "low": float(group["price"].min()),
            "close": float(group["price"].iloc[-1]),
            "volume": float(group["vol"].sum()),
            "n_trades": int(len(group)),
            "duration_seconds": float(
                (group["ts"].iloc[-1] - group["ts"].iloc[0]).total_seconds()
            ),
        })

    if not rows:
        return pd.DataFrame(columns=BUCKET_COLUMNS)
    return pd.DataFrame(rows, columns=BUCKET_COLUMNS)


def calendar_buckets(
    trades: pd.DataFrame,
    interval: str = "1min",
    clock_name: str = "calendar",
) -> pd.DataFrame:
    """
    Aggregate trades into fixed calendar intervals, separately per symbol/day.

    Empty intervals are omitted. `bucket_start` and `bucket_end` are the
    first and last observed trade timestamps in each non-empty interval.
    """
    df = _validate_input(trades)
    rows = []

    for (symbol, day), group in df.groupby(
        ["symbol", "day"], sort=True, observed=True
    ):
        indexed = group.set_index("ts").sort_index()
        for bucket_start, chunk in indexed.groupby(
            pd.Grouper(freq=interval, origin="start_day")
        ):
            if chunk.empty:
                continue
            rows.append({
                "symbol": symbol,
                "day": day,
                "clock": clock_name,
                "bucket_no": len([
                    r for r in rows
                    if r["symbol"] == symbol and r["day"] == day
                ]),
                "bucket_start": chunk.index[0],
                "bucket_end": chunk.index[-1],
                "open": float(chunk["price"].iloc[0]),
                "high": float(chunk["price"].max()),
                "low": float(chunk["price"].min()),
                "close": float(chunk["price"].iloc[-1]),
                "volume": float(chunk["vol"].sum()),
                "n_trades": int(len(chunk)),
                "duration_seconds": float(
                    (chunk.index[-1] - chunk.index[0]).total_seconds()
                ),
            })

    return pd.DataFrame(rows, columns=BUCKET_COLUMNS)


def transaction_buckets(
    trades: pd.DataFrame,
    trades_per_bucket: int = 100,
    clock_name: str = "transaction",
) -> pd.DataFrame:
    """Create fixed-trade-count buckets, separately per symbol/day."""
    if trades_per_bucket <= 0:
        raise ValueError("trades_per_bucket must be positive.")

    df = _validate_input(trades)
    pieces = []
    for _, group in df.groupby(["symbol", "day"], sort=True, observed=True):
        group = group.copy().reset_index(drop=True)
        group["_bucket_no"] = np.arange(len(group)) // trades_per_bucket
        pieces.append(group)

    assigned = pd.concat(pieces, ignore_index=True) if pieces else df.copy()
    if assigned.empty:
        return pd.DataFrame(columns=BUCKET_COLUMNS)
    return _aggregate_assigned(assigned, clock_name, "_bucket_no")


def volume_buckets(
    trades: pd.DataFrame,
    volume_per_bucket: float = 10_000,
    clock_name: str = "volume",
) -> pd.DataFrame:
    """
    Create cumulative-volume buckets, separately per symbol/day.

    Trades are indivisible. The trade that crosses a target boundary remains
    in the current bucket, so realised volume can exceed the target.
    """
    if volume_per_bucket <= 0:
        raise ValueError("volume_per_bucket must be positive.")

    df = _validate_input(trades)
    pieces = []

    for _, group in df.groupby(["symbol", "day"], sort=True, observed=True):
        group = group.copy().reset_index(drop=True)
        cumulative_before = group["vol"].cumsum().shift(fill_value=0)
        group["_bucket_no"] = (
            np.floor(cumulative_before / volume_per_bucket).astype(int)
        )
        pieces.append(group)

    assigned = pd.concat(pieces, ignore_index=True) if pieces else df.copy()
    if assigned.empty:
        return pd.DataFrame(columns=BUCKET_COLUMNS)
    return _aggregate_assigned(assigned, clock_name, "_bucket_no")


def multifractal_buckets(
    trades: pd.DataFrame,
    base_interval: str = "1min",
    scales: Iterable[int] = (1, 5, 15),
    buckets_per_day: int = 50,
    proxy: str = "trade_count",
    clock_name: str = "multifractal",
) -> pd.DataFrame:
    """
    Build one equally weighted multifractal-inspired activity clock.

    Method
    ------
    1. Aggregate activity on a regular base-time grid.
    2. For each scale, calculate a trailing rolling mean of the activity proxy.
    3. Normalize each scale series by its within-day mean.
    4. Take the equally weighted arithmetic mean across scales.
    5. Accumulate this combined activity and split the day into approximately
       `buckets_per_day` equal-activity buckets.

    This is a multifractal-inspired activity-time transformation, not a
    calibrated Mandelbrot multifractal model. The scales are numbers of
    `base_interval` steps.

    Parameters
    ----------
    proxy:
        One of "trade_count", "volume", or "dollar_volume".
    """
    if buckets_per_day <= 0:
        raise ValueError("buckets_per_day must be positive.")
    scales = tuple(int(s) for s in scales)
    if not scales or any(s <= 0 for s in scales):
        raise ValueError("scales must contain positive integers.")
    if proxy not in {"trade_count", "volume", "dollar_volume"}:
        raise ValueError(
            "proxy must be 'trade_count', 'volume', or 'dollar_volume'."
        )

    df = _validate_input(trades)
    rows = []

    for (symbol, day), group in df.groupby(
        ["symbol", "day"], sort=True, observed=True
    ):
        group = group.sort_values("ts", kind="stable").copy()
        indexed = group.set_index("ts")

        if proxy == "trade_count":
            activity = indexed["vol"].resample(
                base_interval, origin="start_day"
            ).size()
        elif proxy == "volume":
            activity = indexed["vol"].resample(
                base_interval, origin="start_day"
            ).sum()
        else:
            activity = (
                indexed["price"] * indexed["vol"]
            ).resample(base_interval, origin="start_day").sum()

        activity = activity.astype(float).fillna(0.0)
        if activity.empty:
            continue

        scale_components = []
        for scale in scales:
            component = activity.rolling(
                window=scale, min_periods=1
            ).mean()
            mean_value = component.mean()
            if not np.isfinite(mean_value) or mean_value <= 0:
                component = pd.Series(0.0, index=activity.index)
            else:
                component = component / mean_value
            scale_components.append(component)

        combined = sum(scale_components) / len(scale_components)
        combined = combined.clip(lower=0.0)

        # Assign each base interval according to cumulative activity time.
        total_activity = float(combined.sum())
        if total_activity <= 0:
            continue

        target = total_activity / buckets_per_day
        cumulative_before = combined.cumsum().shift(fill_value=0.0)
        interval_bucket = np.floor(cumulative_before / target).astype(int)
        interval_bucket = interval_bucket.clip(upper=buckets_per_day - 1)

        interval_map = pd.Series(
            interval_bucket.to_numpy(), index=activity.index
        )
        trade_intervals = indexed.index.floor(base_interval)
        group["_bucket_no"] = interval_map.reindex(
            trade_intervals
        ).to_numpy()

        # Defensive handling if a timestamp falls outside the constructed grid.
        group["_bucket_no"] = (
            pd.to_numeric(group["_bucket_no"], errors="coerce")
            .fillna(0).astype(int)
        )

        for bucket_no, chunk in group.groupby(
            "_bucket_no", sort=True, observed=True
        ):
            chunk = chunk.sort_values("ts", kind="stable")
            rows.append({
                "symbol": symbol,
                "day": day,
                "clock": clock_name,
                "bucket_no": int(bucket_no),
                "bucket_start": chunk["ts"].iloc[0],
                "bucket_end": chunk["ts"].iloc[-1],
                "open": float(chunk["price"].iloc[0]),
                "high": float(chunk["price"].max()),
                "low": float(chunk["price"].min()),
                "close": float(chunk["price"].iloc[-1]),
                "volume": float(chunk["vol"].sum()),
                "n_trades": int(len(chunk)),
                "duration_seconds": float(
                    (chunk["ts"].iloc[-1] - chunk["ts"].iloc[0]).total_seconds()
                ),
            })

    return pd.DataFrame(rows, columns=BUCKET_COLUMNS)


def interval_minutes(label: str) -> int:
    """Parse an interval label such as '1min'/'5min'/'15min' to minutes."""
    text = str(label).strip().lower()
    if text.endswith("min"):
        text = text[:-3]
    minutes = int(text)
    if minutes <= 0:
        raise ValueError(f"Interval must be positive: {label!r}")
    return minutes


def intervals_per_day(label: str, session_minutes_per_day: float = 375) -> int:
    """Buckets per trading day for an interval (375/75/25 for 1/5/15min)."""
    per_day = session_minutes_per_day / interval_minutes(label)
    if not float(per_day).is_integer():
        raise ValueError(
            f"Session of {session_minutes_per_day:g}min is not divisible "
            f"into {label} buckets."
        )
    return int(per_day)


def derive_bucket_params(
    trades: pd.DataFrame,
    intervals: Iterable[str] = ("1min", "5min", "15min"),
    session_minutes_per_day: float = 375,
) -> dict[tuple[str, str], dict[str, float]]:
    """Data-derived bucket targets per symbol and interval (VPIN method).

    For each symbol, take its first trading day in `trades` and set
    trades_per_bucket = round(first_day_trades / intervals_per_day) and
    volume_per_bucket = round(first_day_volume / intervals_per_day).
    Returns {(symbol, interval): {"trades_per_bucket":…, "volume_per_bucket":…}}.
    """
    df = _validate_input(trades)
    params: dict[tuple[str, str], dict[str, float]] = {}
    for symbol, group in df.groupby("symbol", sort=True, observed=True):
        first_day = group.loc[group["day"] == group["day"].min()]
        total_trades = float(len(first_day))
        total_volume = float(first_day["vol"].sum())
        for label in intervals:
            per_day = intervals_per_day(label, session_minutes_per_day)
            params[(str(symbol), str(label))] = {
                "trades_per_bucket": max(1, int(round(total_trades / per_day))),
                "volume_per_bucket": max(1.0, round(total_volume / per_day)),
            }
    return params


def build_clocks(
    trades: pd.DataFrame,
    intervals: Iterable[str] = ("1min", "5min", "15min"),
    trades_per_bucket: int = 100,
    volume_per_bucket: float = 10_000,
    derived_params: dict[tuple[str, str], dict[str, float]] | None = None,
    multifractal_base_interval: str = "1min",
    multifractal_scales: Iterable[int] = (1, 5, 15),
    multifractal_buckets_per_day: int | None = None,
    multifractal_proxy: str = "trade_count",
    session_minutes_per_day: float = 375,
) -> dict[str, pd.DataFrame]:
    """Build every clock at every interval: keys are '<clock>_<interval>'.

    With intervals=('1min','5min','15min') this returns 12 series
    (calendar/transaction/volume/multifractal × 1/5/15min). Transaction and
    volume targets come from `derived_params` when supplied, otherwise the
    scalar 1-minute targets are scaled by the interval length. The
    multifractal clock keeps its base grid (default 1min, so scales retain
    their minute meaning) and only its buckets-per-day changes per interval;
    an explicit `multifractal_buckets_per_day` is treated as the 1-minute
    value and scaled down by interval length.
    """
    labels = [str(x) for x in intervals]
    if not labels:
        raise ValueError("intervals must contain at least one interval.")
    if len(set(labels)) != len(labels):
        raise ValueError(f"Duplicate intervals: {labels}")

    symbols = (
        sorted(_validate_input(trades)["symbol"].astype(str).unique().tolist())
        if not trades.empty else []
    )

    def targets(label: str, symbol: str) -> tuple[int, float]:
        if derived_params:
            entry = derived_params.get((symbol, label)) or derived_params.get(label)
            if entry:
                return int(entry["trades_per_bucket"]), float(entry["volume_per_bucket"])
        minutes = interval_minutes(label)
        return int(trades_per_bucket) * minutes, float(volume_per_bucket) * minutes

    out: dict[str, pd.DataFrame] = {}
    for label in labels:
        per_day = intervals_per_day(label, session_minutes_per_day)
        if multifractal_buckets_per_day is None:
            mf_per_day = per_day
        else:
            mf_per_day = max(1, int(round(multifractal_buckets_per_day / interval_minutes(label))))
        out[f"calendar_{label}"] = calendar_buckets(
            trades, interval=label, clock_name=f"calendar_{label}"
        )
        if derived_params and symbols:
            # Per-symbol targets: build the clock symbol by symbol.
            tx_parts, vol_parts = [], []
            for symbol in symbols:
                sub = trades[trades["symbol"].astype(str) == symbol]
                tpb, vpb = targets(label, symbol)
                tx_parts.append(transaction_buckets(sub, tpb, clock_name=f"transaction_{label}"))
                vol_parts.append(volume_buckets(sub, vpb, clock_name=f"volume_{label}"))
            out[f"transaction_{label}"] = (
                pd.concat(tx_parts, ignore_index=True) if tx_parts
                else pd.DataFrame(columns=BUCKET_COLUMNS)
            )
            out[f"volume_{label}"] = (
                pd.concat(vol_parts, ignore_index=True) if vol_parts
                else pd.DataFrame(columns=BUCKET_COLUMNS)
            )
        else:
            tpb, vpb = targets(label, symbols[0] if symbols else "")
            out[f"transaction_{label}"] = transaction_buckets(trades, tpb, clock_name=f"transaction_{label}")
            out[f"volume_{label}"] = volume_buckets(trades, vpb, clock_name=f"volume_{label}")
        out[f"multifractal_{label}"] = multifractal_buckets(
            trades,
            base_interval=multifractal_base_interval,
            scales=multifractal_scales,
            buckets_per_day=mf_per_day,
            proxy=multifractal_proxy,
            clock_name=f"multifractal_{label}",
        )
    return out
