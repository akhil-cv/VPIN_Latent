"""
Research plots for VPIN_Latent.

Primary figure:
    Panel 1: OHLC candlesticks with toxicity-candidate intervals highlighted.
    Panel 2: Actual flow imbalance, one-step predicted mean (mean forecast
             only - no variance/tolerance band shading), filtered mean, and
             the causal rolling-quantile flow threshold where available.
    Panel 3: Standardised innovation with reference thresholds.

All panels share a gapless bucket-index x-axis (interday/session gaps are
skipped) with vertical lines at day boundaries.

`plot_legacy_vpin` is the classic twin-axis figure (Close vs legacy
mean-OI VPIN + past-only CDF) ported from the VPIN repo.

Return-distribution figures (`plot_return_kde`, `plot_return_ppqq`)
diagnose post-bucketing log-return shape per series against a
mean/std-matched theoretical Normal.

Input is the DataFrame returned by beta_state.fit_beta_state().
The plotting functions are reusable from notebooks and can later be called
from a CLI pipeline.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import stats as _stats


REQUIRED_COLUMNS = {
    "symbol", "bucket_start", "open", "high", "low", "close",
    "flow_imbalance", "predicted_mean", "filtered_mean",
    "tolerance_lower", "tolerance_upper", "standardised_innovation",
    "toxicity_candidate",
}


def _prepare_plot_data(
    data: pd.DataFrame,
    symbol: str | None = None,
) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS.difference(data.columns)
    if missing:
        raise ValueError(f"Missing plotting columns: {sorted(missing)}")

    df = data.copy()
    if symbol is not None:
        df = df.loc[df["symbol"].astype(str) == str(symbol)].copy()
    elif df["symbol"].nunique() > 1:
        raise ValueError(
            "Data contains multiple symbols. Supply symbol='...' to plot "
            "one instrument at a time."
        )

    if df.empty:
        raise ValueError("No observations available for the requested symbol.")

    df["bucket_start"] = pd.to_datetime(df["bucket_start"], utc=True)
    df = df.sort_values("bucket_start", kind="stable").reset_index(drop=True)

    numeric_cols = [
        "open", "high", "low", "close", "flow_imbalance",
        "predicted_mean", "filtered_mean", "tolerance_lower",
        "tolerance_upper", "standardised_innovation",
    ]
    # Optional columns (present on imbalance/beta outputs from current
    # imbalance.py); older frames without them still plot.
    for col in ("flow_threshold", "flow_cdf_normal", "pred_q01", "pred_q99",
                "fc_h1", "fc_h5", "fc_h15", "fc_1", "fc_2", "fc_3"):
        if col in df.columns:
            numeric_cols.append(col)
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def _gapless_axis(df: pd.DataFrame, timezone: str | None = None):
    """Integer bucket index with interday time skipped (VPIN-style).

    Returns (x, day_boundary_indices, tick_positions, tick_labels) where a
    day boundary index is the first bucket of a new trading day; draw the
    separator line at `index - 0.5`.
    """
    display = df["bucket_start"]
    if timezone:
        display = display.dt.tz_convert(timezone)
    day = display.dt.date
    new_day = day.ne(day.shift()).fillna(True).to_numpy()
    boundaries = np.flatnonzero(new_day)[1:]
    sample = np.linspace(0, len(df) - 1, min(12, max(2, len(df)))).astype(int) \
        if len(df) else np.array([], dtype=int)
    tick_pos = np.unique(np.concatenate([boundaries, sample])) if len(df) \
        else np.array([], dtype=int)
    tick_labels = [display.iloc[int(i)].strftime("%d-%m %H:%M") for i in tick_pos]
    return np.arange(len(df), dtype=float), boundaries, tick_pos, tick_labels


def _draw_day_lines(axes, boundaries) -> None:
    for ax in axes:
        for b in boundaries:
            ax.axvline(float(b) - 0.5, color="0.55", linewidth=0.8,
                       linestyle="--", alpha=0.7, zorder=0)


def _draw_candles(ax, df: pd.DataFrame, x: np.ndarray, width: float = 0.65) -> None:
    """Draw OHLC candles on the gapless bucket-index axis."""
    for xpos, row in zip(x, df.itertuples(index=False)):
        o = getattr(row, "open")
        h = getattr(row, "high")
        l = getattr(row, "low")
        c = getattr(row, "close")

        if not np.all(np.isfinite([o, h, l, c])):
            continue

        up = c >= o
        body_bottom = min(o, c)
        body_height = abs(c - o)

        # Wicks and candle bodies use conventional up/down colours.
        candle_color = "tab:green" if up else "tab:red"
        ax.vlines(xpos, l, h, color=candle_color, linewidth=0.8, alpha=0.9)

        # Ensure doji candles remain visible.
        if body_height == 0:
            ax.hlines(o, xpos - width / 2, xpos + width / 2,
                      color=candle_color, linewidth=1.2)
        else:
            ax.add_patch(Rectangle(
                (xpos - width / 2, body_bottom),
                width,
                body_height,
                facecolor=candle_color,
                edgecolor=candle_color,
                linewidth=0.5,
                alpha=0.8,
            ))


def plot_state_price(
    data: pd.DataFrame,
    symbol: str | None = None,
    output_path: str | Path | None = None,
    title: str | None = None,
    tolerance_threshold: float = 2.0,
    timezone: str | None = None,
    figsize: tuple[float, float] = (16, 11),
    dpi: int = 150,
    show: bool = False,
) -> tuple[plt.Figure, np.ndarray]:
    """
    Plot price candles against actual/predicted flow imbalance and innovations.

    Parameters
    ----------
    data:
        Output DataFrame from fit_beta_state().
    symbol:
        Required if data contains more than one symbol.
    output_path:
        Optional PNG/PDF/SVG path. Parent directories are created.
    title:
        Optional figure title.
    tolerance_threshold:
        Horizontal reference levels (+/-) for standardised innovations.
    timezone:
        Optional display timezone, e.g. 'America/New_York' or 'Asia/Kolkata'.
        Input timestamps remain UTC in the DataFrame.
    figsize, dpi:
        Figure dimensions and save resolution.
    show:
        If True, call plt.show(). Default False for CLI-friendly use.

    Returns
    -------
    (figure, axes)
    """
    df = _prepare_plot_data(data, symbol=symbol)

    # Gapless bucket-index axis: interday/session time is skipped and day
    # boundaries are drawn as vertical lines.
    x, boundaries, tick_pos, tick_labels = _gapless_axis(df, timezone)
    width = 0.65

    fig, axes = plt.subplots(
        3, 1, figsize=figsize, sharex=True,
        gridspec_kw={"height_ratios": [2.2, 2.0, 1.0]},
        constrained_layout=True,
    )
    price_ax, flow_ax, innovation_ax = axes

    # Panel 1: price candles.
    _draw_candles(price_ax, df, x, width)
    price_ax.set_ylabel("Price")
    price_ax.set_title("Price (OHLC)")
    price_ax.grid(True, alpha=0.2)

    _draw_day_lines(axes, boundaries)

    # Highlight candidate intervals consistently across all panels.
    toxic = df["toxicity_candidate"].fillna(False).astype(bool).to_numpy()
    for i in np.flatnonzero(toxic):
        left = x[i] - width / 2
        right = x[i] + width / 2
        for ax in axes:
            ax.axvspan(left, right, alpha=0.12, color="tab:orange", lw=0)

    # Panel 2: actual flow, predicted mean (mean forecast only - variance
    # bounds are intentionally not shaded; see pred_q01/pred_q99 columns
    # in the data outputs), filtered mean, rolling flow threshold.
    actual = df["flow_imbalance"].to_numpy(dtype=float)
    predicted = df["predicted_mean"].to_numpy(dtype=float)
    filtered = df["filtered_mean"].to_numpy(dtype=float)

    if "flow_cdf_normal" in df.columns:
        cdf_vals = df["flow_cdf_normal"].to_numpy(dtype=float)
        above = np.isfinite(cdf_vals) & (cdf_vals > 0.9)
        if above.any():
            flow_ax.fill_between(
                x, 0, 1, where=above, step="mid",
                color="orange", alpha=0.12, label="Flow CDF > 0.9",
            )
        flow_ax.plot(
            x, cdf_vals, color="tab:purple", linestyle="--",
            linewidth=1.0, alpha=0.35, label="Flow CDF (past-only)",
        )
    if "flow_threshold" in df.columns:
        flow_ax.plot(
            x, df["flow_threshold"].to_numpy(dtype=float),
            color="tab:green", linestyle="--", linewidth=1.1,
            label="Stage-8 rolling threshold (q95)",
        )
    if "high_flow" in df.columns:
        high = df["high_flow"].fillna(False).astype(bool).to_numpy()
        if high.any():
            flow_ax.scatter(
                x[high], actual[high], s=26, marker="^",
                facecolors="none", edgecolors="tab:green", linewidths=0.9,
                label="Abnormal RFOI (above Stage-8 threshold)", zorder=5,
            )
    flow_ax.plot(
        x, actual, color="0.35", linewidth=0.8, alpha=0.42,
        label="Actual VPIN/RFOI",
    )
    flow_ax.plot(
        x, predicted, color="tab:blue", linewidth=1.25,
        label="One-step predicted mean",
    )
    # Block-anchor period forecasts (target-aligned, stepped paths).
    for _h, _style in ((1, "-"), (5, "--"), (15, ":")):
        _col = f"fc_h{_h}"
        if _col in df.columns:
            flow_ax.plot(
                x, df[_col].to_numpy(dtype=float), color="tab:red",
                linestyle=_style, linewidth=1.2,
                label=f"Block forecast {_h}p",
            )
    flow_ax.plot(
        x, filtered, color="tab:orange", linewidth=1.1, alpha=0.9,
        label="Filtered latent mean",
    )

    if toxic.any():
        flow_ax.scatter(
            x[toxic], actual[toxic], s=22, marker="o",
            facecolors="none", edgecolors="tab:red", linewidths=0.9,
            label="Toxicity candidate",
            zorder=5,
        )

    flow_ax.set_ylabel("Flow imbalance")
    flow_ax.set_ylim(-0.03, 1.03)
    flow_ax.set_title("Actual and latent expected imbalance")
    flow_ax.grid(True, alpha=0.2)
    flow_ax.legend(loc="best", ncol=2, fontsize=8)

    # Panel 3: standardised innovation.
    innovation = df["standardised_innovation"].to_numpy(dtype=float)
    innovation_ax.axhline(0.0, color="black", linewidth=0.8)
    innovation_ax.axhline(
        tolerance_threshold, color="tab:red", linestyle="--",
        linewidth=0.9, label=f"+/- {tolerance_threshold:g}",
    )
    innovation_ax.axhline(
        -tolerance_threshold, color="tab:red", linestyle="--",
        linewidth=0.9,
    )
    innovation_ax.plot(
        x, innovation, color="tab:purple", linewidth=0.8, alpha=0.85,
        label="Standardised innovation",
    )
    innovation_ax.scatter(
        x[toxic], innovation[toxic], color="tab:red", s=16,
        label="Toxicity candidate", zorder=4,
    )
    innovation_ax.set_ylabel("Std. innovation")
    innovation_ax.set_xlabel(
        f"Bucket ({timezone}, session gaps omitted)" if timezone
        else "Bucket (UTC, session gaps omitted)"
    )
    innovation_ax.set_title("One-step-ahead forecast innovation")
    innovation_ax.grid(True, alpha=0.2)
    innovation_ax.legend(loc="best", fontsize=8)

    innovation_ax.set_xticks(tick_pos)
    innovation_ax.set_xticklabels(tick_labels, rotation=30, ha="right", fontsize=8)
    innovation_ax.set_xlim(-0.5, len(df) - 0.5)

    symbol_label = str(df["symbol"].iloc[0])
    if title is None:
        title = f"{symbol_label}: price and flow-imbalance state"
    fig.suptitle(title, fontsize=14)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")

    if show:
        plt.show()

    return fig, axes


def _clean_returns(df: pd.DataFrame) -> np.ndarray:
    """Finite log returns from a post-BVC bucket frame (`return` column)."""
    if "return" not in df.columns:
        raise ValueError("Return plotting requires a 'return' column (BVC output).")
    vals = pd.to_numeric(df["return"], errors="coerce").to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 10:
        raise ValueError(f"Only {len(vals)} finite returns; need at least 10.")
    return vals


def summarize_returns(df: pd.DataFrame) -> dict[str, float]:
    """Moment + Jarque-Bera summary of a series' bucket log returns."""
    vals = _clean_returns(df)
    jb_stat, jb_p = _stats.jarque_bera(vals)
    return {
        "n": int(len(vals)),
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1)),
        "skew": float(_stats.skew(vals)),
        "excess_kurtosis": float(_stats.kurtosis(vals)),
        "jarque_bera_stat": float(jb_stat),
        "jarque_bera_p": float(jb_p),
    }


def plot_return_kde(
    df: pd.DataFrame,
    output_path: str | Path | None = None,
    title: str | None = None,
    clip_quantiles: tuple[float, float] = (0.001, 0.999),
    bins: int = 60,
    figsize: tuple[float, float] = (10, 5),
    dpi: int = 150,
    show: bool = False,
) -> tuple[plt.Figure, plt.Axes]:
    """KDE of bucket log returns vs mean/std-matched theoretical Normal."""
    vals = _clean_returns(df)
    mu, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
    lo, hi = np.quantile(vals, clip_quantiles)
    x = np.linspace(lo, hi, 400)
    kde = _stats.gaussian_kde(vals)
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(x, kde.pdf(x), linewidth=1.8, label="KDE (Gaussian kernel)")
    ax.plot(x, _stats.norm.pdf(x, mu, sd), linewidth=1.4, ls="--",
            label=f"Theoretical Normal (mean={mu:.2e}, std={sd:.2e})")
    ax.hist(vals, bins=bins, density=True, alpha=0.25, color="0.6",
            label="Empirical histogram")
    ax.set_xlabel("Log return")
    ax.set_ylabel("Density")
    ax.grid(alpha=0.2)
    ax.legend(loc="best", fontsize=8)
    ax.set_title(title or f"Return distribution: KDE vs Normal (n={len(vals)})")
    fig.tight_layout()
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    return fig, ax


def plot_return_ppqq(
    df: pd.DataFrame,
    output_path: str | Path | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (11, 5),
    dpi: int = 150,
    show: bool = False,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """P-P and Q-Q plots of bucket log returns vs theoretical Normal.

    The Normal is matched to the sample mean/std. P-P: empirical CDF vs
    theoretical CDF. Q-Q: standardised empirical quantiles vs standard
    Normal quantiles. The 45-degree line is exact agreement.
    """
    vals = _clean_returns(df)
    mu, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
    ordered = np.sort(vals)
    n = len(vals)
    probs = (np.arange(1, n + 1) - 0.5) / n

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    pp_ax, qq_ax = axes
    pp_ax.plot(_stats.norm.cdf(ordered, mu, sd), probs, ".", ms=3,
               label="Empirical vs theoretical")
    pp_ax.plot([0, 1], [0, 1], color="black", lw=1.0, ls="--",
               label="45-degree (exact Normal)")
    pp_ax.set_xlim(0, 1); pp_ax.set_ylim(0, 1)
    pp_ax.set_xlabel("Theoretical Normal CDF")
    pp_ax.set_ylabel("Empirical CDF")
    pp_ax.set_title("P-P plot")
    pp_ax.grid(alpha=0.2); pp_ax.legend(loc="best", fontsize=8)

    std_empirical = (ordered - mu) / sd
    std_theoretical = _stats.norm.ppf(probs)
    qq_ax.plot(std_theoretical, std_empirical, ".", ms=3,
               label="Empirical quantiles")
    lim = max(float(np.max(np.abs(std_theoretical))),
              float(np.max(np.abs(std_empirical)))) * 1.05
    qq_ax.plot([-lim, lim], [-lim, lim], color="black", lw=1.0, ls="--",
               label="45-degree (exact Normal)")
    qq_ax.set_xlim(-lim, lim); qq_ax.set_ylim(-lim, lim)
    qq_ax.set_aspect("equal")
    qq_ax.set_xlabel("Standard Normal quantile")
    qq_ax.set_ylabel("Standardised empirical quantile")
    qq_ax.set_title("Q-Q plot (standardised)")
    qq_ax.grid(alpha=0.2); qq_ax.legend(loc="best", fontsize=8)

    fig.suptitle(title or f"Return PP/QQ vs Normal (mean={mu:.2e}, std={sd:.2e}, n={n})")
    fig.tight_layout()
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    return fig, (pp_ax, qq_ax)


def plot_horizon_forecast(
    df: pd.DataFrame,
    horizon: int,
    symbol: str | None = None,
    output_path: str | Path | None = None,
    title: str | None = None,
    tolerance: float = 0.10,
    timezone: str | None = "Asia/Kolkata",
    figsize: tuple[float, float] = (16, 7),
    dpi: int = 150,
    show: bool = False,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """One-horizon forecast plot for a single series slice.

    Deliberately simple: the caller passes any sliced frame (by date,
    ``.iloc[...]``, boolean mask) holding one series; the function only
    sorts, resets the index, checks the horizon's columns, and plots:
    panel 1 = actual flow + `fc_h{horizon}` block forecast (+ predicted
    mean / rolling-q90 threshold when present) with that horizon's
    toxicity candidates shaded/markered; panel 2 = `deviation_h{horizon}`
    with ±tolerance lines. Gapless bucket axis with day-boundary lines.
    """
    h = int(horizon)
    required = {
        "bucket_start", "flow_imbalance",
        f"fc_h{h}", f"deviation_h{h}", f"toxicity_candidate_h{h}",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"plot_horizon_forecast(h={h}) missing columns {sorted(missing)}; "
            "pass a beta_state output frame for a single series."
        )
    out = df.copy()
    if symbol is not None and "symbol" in out.columns:
        out = out.loc[out["symbol"].astype(str) == str(symbol)].copy()
    if out.empty:
        raise ValueError("No observations available for the requested slice.")
    out["bucket_start"] = pd.to_datetime(out["bucket_start"], utc=True)
    out = out.sort_values("bucket_start", kind="stable").reset_index(drop=True)
    for col in (f"fc_h{h}", f"deviation_h{h}", "predicted_mean", "flow_threshold"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    x, boundaries, tick_pos, tick_labels = _gapless_axis(out, timezone)
    toxic = out[f"toxicity_candidate_h{h}"].fillna(False).astype(bool).to_numpy()

    fig, axes = plt.subplots(
        2, 1, figsize=figsize, sharex=True,
        gridspec_kw={"height_ratios": [3, 2]}, constrained_layout=True,
    )
    ax, dev_ax = axes
    _draw_day_lines(axes, boundaries)
    for i in np.flatnonzero(toxic):
        for a in axes:
            a.axvspan(i - 0.5, i + 0.5, alpha=0.12, color="tab:orange", lw=0)

    ax.plot(x, out["flow_imbalance"], color="0.35", lw=0.9, alpha=0.6,
            label="Actual flow")
    if "predicted_mean" in out.columns:
        ax.plot(x, out["predicted_mean"], color="tab:blue", lw=1.0, alpha=0.6,
                label="1-step predicted mean")
    ax.plot(x, out[f"fc_h{h}"], color="tab:red", lw=1.4,
            label=f"Block forecast {h}p")
    if "flow_threshold" in out.columns:
        ax.plot(x, out["flow_threshold"], color="tab:green", ls="--", lw=1.0,
                label="Stage-8 rolling threshold (q95)")
    if toxic.any():
        ax.scatter(x[toxic], out["flow_imbalance"].to_numpy(dtype=float)[toxic],
                   s=30, marker="o", facecolors="none", edgecolors="tab:red",
                   linewidths=0.9, label=f"Toxicity candidate ({h}p)", zorder=5)
    ax.set_ylim(-0.03, 1.03); ax.grid(alpha=0.2)
    ax.legend(loc="best", ncol=3, fontsize=8)
    ax.set_ylabel("Flow imbalance")
    if title is None:
        _sym = str(out["symbol"].iloc[0]) if "symbol" in out.columns else ""
        title = f"{_sym}: {h}-period block forecast + toxicity candidates"
    ax.set_title(title)

    dev_ax.axhline(tolerance, color="tab:red", ls="--", lw=1.0,
                   label=f"+/- tolerance ({tolerance:g})")
    dev_ax.axhline(-tolerance, color="tab:red", ls="--", lw=1.0)
    dev_ax.axhline(0.0, color="black", lw=0.8)
    dev_ax.plot(x, out[f"deviation_h{h}"], color="tab:purple", lw=1.0,
                label=f"Deviation vs fc_h{h}")
    if toxic.any():
        dev_ax.scatter(x[toxic], out[f"deviation_h{h}"].to_numpy(dtype=float)[toxic],
                       color="tab:red", s=20, label=f"Toxicity candidate ({h}p)")
    dev_ax.grid(alpha=0.2); dev_ax.legend(loc="best", fontsize=8)
    dev_ax.set_ylabel(f"Deviation (h={h})")
    dev_ax.set_xlabel(f"Bucket ({timezone}, session gaps omitted)" if timezone
                      else "Bucket (UTC, session gaps omitted)")
    dev_ax.set_xticks(tick_pos)
    dev_ax.set_xticklabels(tick_labels, rotation=30, ha="right", fontsize=8)
    dev_ax.set_xlim(-0.5, len(out) - 0.5)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    return fig, (ax, dev_ax)


def plot_legacy_vpin(
    data: pd.DataFrame,
    symbol: str | None = None,
    output_path: str | Path | None = None,
    title: str | None = None,
    timezone: str | None = None,
    figsize: tuple[float, float] = (14, 6),
    dpi: int = 150,
    show: bool = False,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """Classic legacy-VPIN figure (VPIN repo `plot_legacy_vpin` port).

    Twin axes on a gapless bucket index with day-boundary lines: left axis
    legacy mean-OI VPIN (`vpin_mean_oi`) plus its past-only normal CDF
    (`flow_cdf_normal`) dashed and the rolling-q90 `flow_threshold` where
    present; right axis Close. Series are broken at day starts, matching
    the VPIN implementation. Input is one clock's imbalance output (use a
    volume-clock series for the canonical legacy VPIN).
    """
    required = {"symbol", "bucket_start", "close", "vpin_mean_oi", "flow_cdf_normal"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing legacy-VPIN plotting columns: {sorted(missing)}")

    df = data.copy()
    if symbol is not None:
        df = df.loc[df["symbol"].astype(str) == str(symbol)].copy()
    elif df["symbol"].nunique() > 1:
        raise ValueError("Multiple symbols supplied; pass symbol=... to plot one.")
    if df.empty:
        raise ValueError("No observations available for the requested symbol.")
    df["bucket_start"] = pd.to_datetime(df["bucket_start"], utc=True)
    df = df.sort_values("bucket_start", kind="stable").reset_index(drop=True)
    for col in ("close", "vpin_mean_oi", "flow_cdf_normal", "flow_threshold"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    x, boundaries, tick_pos, tick_labels = _gapless_axis(df, timezone)

    # Break the lines at each day start (VPIN legacy behaviour).
    legacy = df["vpin_mean_oi"].to_numpy(dtype=float).copy()
    cdf = df["flow_cdf_normal"].to_numpy(dtype=float).copy()
    close = df["close"].to_numpy(dtype=float).copy()
    day_starts = np.concatenate([[0], boundaries]).astype(int)
    legacy[day_starts] = np.nan
    cdf[day_starts] = np.nan
    close[day_starts] = np.nan

    fig, ax = plt.subplots(figsize=figsize)
    ax.grid(alpha=0.3)
    above = np.isfinite(cdf) & (cdf > 0.9)
    if above.any():
        ax.fill_between(x, 0, 1, where=above, step="mid",
                        color="orange", alpha=0.12, label="CDF > 0.9")
    ax.plot(x, legacy, color="red", label="VPIN (legacy mean-OI)")
    ax.plot(x, cdf, "--", color="red", alpha=0.35,
            label="VPIN CDF (normal, past-only)")
    if "flow_threshold" in df.columns:
        ax.plot(x, df["flow_threshold"].to_numpy(dtype=float),
                color="tab:green", linestyle=":", linewidth=1.1,
                label="Stage-8 rolling threshold (q95)")
    if "high_flow" in df.columns:
        high = df["high_flow"].fillna(False).astype(bool).to_numpy()
        if high.any():
            ax.scatter(x[high], legacy[high], s=26, marker="^",
                       facecolors="none", edgecolors="tab:green",
                       linewidths=0.9, label="Abnormal RFOI (above Stage-8 threshold)",
                       zorder=5)
    ax.set_ylabel("Legacy VPIN / CDF / threshold")
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"Bucket ({timezone}, session gaps omitted)" if timezone
                  else "Bucket (UTC, session gaps omitted)")
    ax2 = ax.twinx()
    ax2.plot(x, close, color="black", alpha=0.7, label="Close")
    ax2.set_ylabel("Close Price")
    _draw_day_lines([ax], boundaries)
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_labels, rotation=30, ha="right", fontsize=8)
    ax.set_xlim(-0.5, len(df) - 0.5)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    by = {lab: h for h, lab in zip(h1 + h2, l1 + l2) if not lab.startswith("_")}
    ax.legend(by.values(), by.keys(), loc="upper left")
    if title is None:
        title = f"{df['symbol'].iloc[0]}: Close, legacy VPIN and past-only CDF"
    ax.set_title(title)
    fig.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    return fig, (ax, ax2)


def plot_all_symbols(
    data: pd.DataFrame,
    output_dir: str | Path,
    file_prefix: str = "state_price",
    timezone: str | None = None,
    dpi: int = 150,
) -> dict[str, Path]:
    """Save one primary figure per symbol and return symbol-to-path mapping."""
    if "symbol" not in data:
        raise ValueError("data must contain a symbol column.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = {}
    for symbol in sorted(data["symbol"].dropna().astype(str).unique()):
        safe_symbol = "".join(
            ch if ch.isalnum() or ch in "-_." else "_" for ch in symbol
        )
        path = output_dir / f"{file_prefix}_{safe_symbol}.png"
        fig, _axes = plot_state_price(
            data,
            symbol=symbol,
            output_path=path,
            timezone=timezone,
            dpi=dpi,
            show=False,
        )
        plt.close(fig)
        saved[symbol] = path

    return saved
