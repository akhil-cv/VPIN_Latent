"""Exchange-agnostic trade loading for VPIN_Latent.

Canonical columns: ts (UTC), day (exchange-local date), symbol, price,
vol (executed quantity), trade_id, exchange.

The functions are notebook-friendly and can also be called by a future CLI.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd

EXCHANGE_TIMEZONES = {
    "NSE": "Asia/Kolkata",
    "IEX": "America/New_York",
}

DEFAULT_COLUMNS = {
    "NSE": {
        "price": "price", "vol": "qty", "symbol": "sym",
        "trade_id": "tradeID", "ts": None, "date": "date",
        "time": "time", "timestamp_unit": None,
    },
    "IEX": {
        "price": "price", "vol": "size", "symbol": "symbol",
        "trade_id": "trade_id", "ts": "ts", "date": None,
        "time": None, "timestamp_unit": None,
    },
}


def read_raw_data(path: str | Path) -> pd.DataFrame:
    """Read CSV or Parquet data."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError("Supported input formats are CSV and Parquet.")


def _to_utc(values: pd.Series, timezone: str,
            timestamp_unit: str | None = None) -> pd.Series:
    """Convert datetime or explicitly-unit-tagged epoch values to UTC."""
    if pd.api.types.is_numeric_dtype(values):
        if timestamp_unit not in {"s", "ms", "us", "ns"}:
            raise ValueError(
                "Numeric timestamps require timestamp_unit='s', 'ms', 'us', or 'ns'."
            )
        return pd.to_datetime(values, unit=timestamp_unit, utc=True, errors="coerce")

    parsed = pd.to_datetime(values, errors="coerce")
    try:
        tz = parsed.dt.tz
    except (AttributeError, TypeError):
        converted = []
        for value in parsed:
            if pd.isna(value):
                converted.append(pd.NaT)
                continue
            stamp = pd.Timestamp(value)
            if stamp.tzinfo is None:
                stamp = stamp.tz_localize(
                    timezone, ambiguous="NaT", nonexistent="NaT"
                )
            converted.append(stamp.tz_convert("UTC"))
        return pd.Series(pd.to_datetime(converted, utc=True), index=values.index)

    if tz is None:
        parsed = parsed.dt.tz_localize(
            timezone, ambiguous="NaT", nonexistent="NaT"
        )
    return parsed.dt.tz_convert("UTC")


def _build_timestamp(df: pd.DataFrame, mapping: Mapping[str, Any],
                     timezone: str) -> pd.Series:
    ts_col = mapping.get("ts")
    if ts_col:
        if ts_col not in df:
            raise KeyError(f"Timestamp column {ts_col!r} not found.")
        return _to_utc(
            df[ts_col], timezone, mapping.get("timestamp_unit")
        )

    date_col, time_col = mapping.get("date"), mapping.get("time")
    if not date_col or not time_col:
        raise ValueError("Map either 'ts' or both 'date' and 'time'.")
    missing = [c for c in (date_col, time_col) if c not in df]
    if missing:
        raise KeyError(f"Date/time columns not found: {missing}")

    # pykx returns `date` as datetime64 and `time` as timedelta64, so the
    # VPIN form `pd.to_datetime(date) + time` is required there. String
    # concatenation only works for CSV-style columns and silently yields
    # NaT for timedelta values ("2022-01-03 0 days 03:45:00...").
    date_part = pd.to_datetime(df[date_col], errors="coerce")
    time_values = df[time_col]
    if getattr(time_values.dtype, "kind", None) == "m":  # timedelta64
        local = date_part + time_values
    elif pd.api.types.is_datetime64_any_dtype(time_values):
        local = date_part + (time_values - time_values.dt.normalize())
    else:
        as_timedelta = pd.to_timedelta(time_values.astype("string").str.strip(), errors="coerce")
        if as_timedelta.notna().all():
            local = date_part + as_timedelta
        else:
            local = pd.to_datetime(
                df[date_col].astype("string").str.strip() + " "
                + time_values.astype("string").str.strip(),
                errors="coerce",
            )
    if getattr(local.dt, "tz", None) is None:
        local = local.dt.tz_localize(
            timezone, ambiguous="NaT", nonexistent="NaT"
        )
    return local.dt.tz_convert("UTC")


def standardise_trades(
    raw: pd.DataFrame,
    exchange: str,
    columns: Mapping[str, Any] | None = None,
    session_start: str | None = None,
    session_end: str | None = None,
    include_session_end: bool = False,
) -> pd.DataFrame:
    """Map raw trades to the canonical schema and apply optional session filter."""
    exchange = exchange.upper()
    if exchange not in EXCHANGE_TIMEZONES:
        raise ValueError(
            f"Unsupported exchange {exchange!r}; add its timezone and mapping."
        )
    if (session_start is None) != (session_end is None):
        raise ValueError("Provide both session_start and session_end, or neither.")

    mapping = DEFAULT_COLUMNS[exchange].copy()
    if columns:
        mapping.update(dict(columns))

    for key in ("price", "vol", "symbol"):
        col = mapping.get(key)
        if not col or col not in raw.columns:
            raise KeyError(f"Required source column for {key!r} not found: {col!r}")

    df = raw.copy()
    df["ts"] = _build_timestamp(df, mapping, EXCHANGE_TIMEZONES[exchange])
    df["price"] = pd.to_numeric(df[mapping["price"]], errors="coerce")
    df["vol"] = pd.to_numeric(df[mapping["vol"]], errors="coerce")
    df["symbol"] = df[mapping["symbol"]].astype("string").str.strip()

    id_col = mapping.get("trade_id")
    df["trade_id"] = df[id_col] if id_col and id_col in df else pd.NA

    df = df.dropna(subset=["ts", "price", "vol", "symbol"]).copy()
    df = df[(df["price"] > 0) & (df["vol"] > 0)
            & (df["symbol"].str.len() > 0)].copy()

    timezone = EXCHANGE_TIMEZONES[exchange]
    local_ts = df["ts"].dt.tz_convert(timezone)
    df["day"] = local_ts.dt.date

    if session_start is not None:
        start = pd.to_datetime(session_start).time()
        end = pd.to_datetime(session_end).time()
        local_time = local_ts.dt.time
        if start < end:
            mask = (local_time >= start) & (
                local_time <= end if include_session_end else local_time < end
            )
        else:  # overnight session
            mask = (local_time >= start) | (
                local_time <= end if include_session_end else local_time < end
            )
        df = df.loc[mask].copy()

    df["exchange"] = exchange
    return (
        df[["ts", "day", "symbol", "price", "vol", "trade_id", "exchange"]]
        .sort_values(["symbol", "ts"], kind="stable")
        .reset_index(drop=True)
    )


def load_trades(
    path: str | Path,
    exchange: str,
    columns: Mapping[str, Any] | None = None,
    session_start: str | None = None,
    session_end: str | None = None,
    include_session_end: bool = False,
) -> pd.DataFrame:
    """Read a CSV/Parquet file and return canonical trade data."""
    return standardise_trades(
        read_raw_data(path), exchange, columns,
        session_start, session_end, include_session_end,
    )


def validate_trades(df: pd.DataFrame) -> dict[str, Any]:
    """Validate canonical data and return a compact summary."""
    required = {"ts", "day", "symbol", "price", "vol", "trade_id", "exchange"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing canonical columns: {sorted(missing)}")
    if not isinstance(df["ts"].dtype, pd.DatetimeTZDtype):
        raise ValueError("ts must be timezone-aware datetime data.")
    if str(df["ts"].dt.tz) != "UTC":
        raise ValueError("ts must be expressed in UTC.")
    if df[["ts", "symbol", "price", "vol"]].isna().any().any():
        raise ValueError("Null values found in required fields.")
    if (df["price"] <= 0).any() or (df["vol"] <= 0).any():
        raise ValueError("Non-positive prices or volumes found.")
    ordered = df.groupby("symbol", sort=False)["ts"].apply(
        lambda x: x.is_monotonic_increasing
    )
    if not ordered.all():
        raise ValueError("Trades are not chronological within each symbol.")
    return {
        "rows": int(len(df)),
        "symbols": int(df["symbol"].nunique()),
        "days": int(df["day"].nunique()),
        "volume": float(df["vol"].sum()),
        "start_utc": df["ts"].min(),
        "end_utc": df["ts"].max(),
        "exchanges": sorted(df["exchange"].dropna().unique().tolist()),
    }


# ---------------------------------------------------------------------------
# NSE kdb+ loading (ported from C:\GIT\VPIN\NSE_engine\run_nse_analysis.py).
# `pykx` is imported lazily so the file-based loaders above stay usable
# without a kdb installation. Requires a running kdb+ process serving a
# `trades` table with columns date, sym, tradeID, time, price, qty.
# ---------------------------------------------------------------------------

def connect_kdb(host: str = "localhost", port: int = 5002, timeout: float = 0.0):
    """Connect to a local kdb+ process and sanity-check it with `.Q.pf`."""
    import pykx as kx

    q = kx.SyncQConnection(
        host=host, port=int(port), timeout=timeout, large_messages=True
    )
    q(".Q.pf")
    return q


def _safe_q_symbol(ticker: str) -> str:
    import re

    t = str(ticker).strip().strip('"').strip("'")
    if ":" in t:
        t = t.split(":")[-1].strip()
    if t.upper().endswith(".NS"):
        t = t[:-3]
    t = t.upper()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9._&-]*", t):
        raise ValueError(f"Unsafe ticker for q query: {ticker!r}")
    return t


def _q_symbol_literal(ticker: str) -> str:
    """q symbol literal `$"TICKER"`, safe for '-'/'&' tickers (BAJAJ-AUTO, M&M)."""
    return f'`$"{_safe_q_symbol(ticker)}"'


def _q_date(value: str) -> str:
    """Convert 'ddmmyyyy' (VPIN config style) or 'yyyy-mm-dd' to q date 'yyyy.mm.dd'."""
    from datetime import datetime

    value = str(value).strip()
    for fmt in ("%d%m%Y", "%Y-%m-%d", "%Y.%m.%d"):
        try:
            return datetime.strptime(value, fmt).strftime("%Y.%m.%d")
        except ValueError:
            continue
    raise ValueError(f"Unrecognised date {value!r}; use ddmmyyyy or yyyy-mm-dd.")


def get_kdb_trades(qconn, ticker: str, start: str, end: str) -> pd.DataFrame:
    """Fetch raw trades for one ticker/date range from kdb (`trades` table)."""
    query = (
        f"select from trades where sym = {_q_symbol_literal(ticker)}, "
        f"date >= {_q_date(start)}, date <= {_q_date(end)}"
    )
    res = qconn(query)
    return res.pd() if hasattr(res, "pd") else res.to_pandas()


def load_nse_trades_kdb(
    symbols: str | list[str],
    start: str,
    end: str,
    host: str = "localhost",
    port: int = 5002,
    session_start: str | None = "09:15:00",
    session_end: str | None = "15:30:00",
    include_session_end: bool = True,  # matches VPIN's inclusive UTC window
    qconn=None,
) -> pd.DataFrame:
    """Load NSE trades from kdb+ and return canonical trade data.

    `start`/`end` accept VPIN-style `ddmmyyyy` or ISO `yyyy-mm-dd`.
    Session bounds are exchange-local (Asia/Kolkata) wall times; the VPIN
    engine expresses the same window as 03:45-10:00 UTC.
    """
    if isinstance(symbols, str):
        symbols = [symbols]
    own_connection = qconn is None
    q = connect_kdb(host, port) if own_connection else qconn
    try:
        frames = [get_kdb_trades(q, ticker, start, end) for ticker in symbols]
    finally:
        if own_connection:
            q.close()
    raw = pd.concat([f for f in frames if not f.empty], ignore_index=True) \
        if any(not f.empty for f in frames) else pd.DataFrame()
    if raw.empty:
        raise ValueError(
            f"No kdb trades for symbols={symbols} in {start}..{end}."
        )
    return standardise_trades(
        raw, "NSE", session_start=session_start,
        session_end=session_end, include_session_end=include_session_end,
    )
