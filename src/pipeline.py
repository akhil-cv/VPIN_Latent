"""
End-to-end orchestration for VPIN_Latent.

This module connects:
    data -> clocks -> BVC -> VPIN/RFOI -> Beta state-space -> plots

It exposes `run_pipeline(config)` for notebooks and future CLI entry points.
There is deliberately no argparse code here; a small run.py can parse CLI
arguments later and pass a configuration dictionary to this same function.

Expected config structure is documented in README.md and in the example below.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import pandas as pd

try:
    # Package import: ``from src.pipeline import ...`` (notebooks).
    from .data import load_trades, load_nse_trades_kdb, validate_trades
    from .clocks import build_clocks, derive_bucket_params
    from .bvc import run_bvc
    from .imbalance import run_imbalance
    from .beta_state import BetaStateConfig, fit_beta_state
    from .plots import (
        plot_all_symbols,
        plot_horizon_forecast,
        plot_legacy_vpin,
        plot_return_kde,
        plot_return_ppqq,
        summarize_returns,
    )
    from .validation import (
        acf as _vacf,
        bootstrap_ks_pvalue,
        compare_distributions,
        detection_metrics,
        filter_series,
        one_step_scores,
        oos_static_vs_ar1,
        pacf as _vpacf,
        scenario_metrics,
        simulate_series,
        simulated_overlap_benchmark,
        window_sweep,
    )
except ImportError:  # Flat import: src/ on sys.path (CLI: python src/run.py).
    from data import load_trades, load_nse_trades_kdb, validate_trades
    from clocks import build_clocks, derive_bucket_params
    from bvc import run_bvc
    from imbalance import run_imbalance
    from beta_state import BetaStateConfig, fit_beta_state
    from plots import (
        plot_all_symbols,
        plot_horizon_forecast,
        plot_legacy_vpin,
        plot_return_kde,
        plot_return_ppqq,
        summarize_returns,
    )
    from validation import (
        acf as _vacf,
        bootstrap_ks_pvalue,
        compare_distributions,
        detection_metrics,
        filter_series,
        one_step_scores,
        oos_static_vs_ar1,
        pacf as _vpacf,
        scenario_metrics,
        simulate_series,
        simulated_overlap_benchmark,
        window_sweep,
    )


def _json_default(value: Any):
    """Convert common NumPy/Pandas values for JSON metadata."""
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _save_frame(df: pd.DataFrame, path: Path) -> Path:
    """Save a DataFrame as Parquet, falling back only if configured by caller."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def _beta_config_from_dict(settings: Mapping[str, Any]) -> BetaStateConfig:
    allowed = set(BetaStateConfig.__dataclass_fields__)
    unknown = set(settings).difference(allowed)
    if unknown:
        raise ValueError(f"Unknown beta_state settings: {sorted(unknown)}")
    return BetaStateConfig(**dict(settings))


def run_pipeline(config: Mapping[str, Any]) -> dict[str, Any]:
    """
    Run the complete VPIN_Latent workflow and save outputs.

    Required config keys
    --------------------
    data:
        path, exchange; optional columns, session_start, session_end,
        include_session_end.
    clocks:
        Optional keyword arguments accepted by clocks.build_clocks().
    bvc:
        Optional cdf_method (normal default), volatility_window,
        volatility_min_periods, student_t_df, sigma_floor.
    imbalance:
        Optional window, min_periods, reset_daily.
    beta_state:
        Required calibration_start_day and calibration_end_day; other
        BetaStateConfig fields are optional.
    output:
        root; optional save_plots, save_intermediate, display_timezone.

    Returns
    -------
    Dictionary containing standardised trades, clock buckets, BVC results,
    imbalance results, Beta results/parameters, and output paths.
    """
    config = dict(config)
    for section in ("data", "beta_state", "output"):
        if section not in config:
            raise ValueError(f"Missing required config section: {section}")

    output_root = Path(config["output"]["root"]).expanduser()
    output_root.mkdir(parents=True, exist_ok=True)

    # 1. Read and standardise trades.
    data_settings = dict(config["data"])
    if data_settings.get("source") == "kdb":
        symbols = data_settings.get("symbols") or data_settings.get("symbol") \
            or data_settings.get("tickers")
        if not symbols or "start" not in data_settings or "end" not in data_settings:
            raise ValueError(
                "KDB data requires symbols, start and end "
                "(dates as ddmmyyyy or yyyy-mm-dd)."
            )
        trades = load_nse_trades_kdb(
            symbols=symbols,
            start=data_settings["start"],
            end=data_settings["end"],
            host=data_settings.get("host", "localhost"),
            port=data_settings.get("port", 5002),
            session_start=data_settings.get("session_start", "09:15:00"),
            session_end=data_settings.get("session_end", "15:30:00"),
            include_session_end=data_settings.get("include_session_end", True),
        )
    else:
        if "path" not in data_settings or "exchange" not in data_settings:
            raise ValueError("data.path and data.exchange are required.")
        trades = load_trades(
            path=data_settings["path"],
            exchange=data_settings["exchange"],
            columns=data_settings.get("columns"),
            session_start=data_settings.get("session_start"),
            session_end=data_settings.get("session_end"),
            include_session_end=data_settings.get("include_session_end", False),
        )
    data_summary = validate_trades(trades)

    # 2. Construct clocks at every configured interval.
    clock_settings = dict(config.get("clocks", {}))
    derive = bool(clock_settings.pop("derive_bucket_params", False))
    if derive:
        clock_settings["derived_params"] = derive_bucket_params(
            trades,
            intervals=clock_settings.get("intervals", ("1min", "5min", "15min")),
            session_minutes_per_day=clock_settings.get(
                "session_minutes_per_day", 375
            ),
        )
    clocks = build_clocks(trades, **clock_settings)

    # 3. Apply BVC with the configured CDF.
    bvc_settings = dict(config.get("bvc", {}))
    bvc_results = run_bvc(clocks, **bvc_settings)

    # 3b. Return-distribution diagnostics per series (KDE/PP/QQ vs Normal).
    _return_stats: list[dict[str, Any]] = []
    _return_plot_paths: dict[str, dict[str, str]] = {}
    _save_return_plots = config.get("output", {}).get(
        "save_return_plots", config.get("output", {}).get("save_plots", True)
    )
    if _save_return_plots:
        _ret_dir = output_root / "plots" / "returns"
        for _name, _frame in bvc_results.items():
            _stats_row = summarize_returns(_frame)
            _return_stats.append({"series": _name, **_stats_row})
            _kde_fig, _ax = plot_return_kde(
                _frame, title=f"{_name}: KDE vs Normal",
                output_path=_ret_dir / f"{_name}_kde.png", show=False,
            )
            plt.close(_kde_fig)
            _ppqq_fig, _axes = plot_return_ppqq(
                _frame, title=f"{_name}: PP/QQ vs Normal",
                output_path=_ret_dir / f"{_name}_ppqq.png", show=False,
            )
            plt.close(_ppqq_fig)
            _return_plot_paths[_name] = {
                "kde": str(_ret_dir / f"{_name}_kde.png"),
                "ppqq": str(_ret_dir / f"{_name}_ppqq.png"),
            }
        _ret_stats_path = output_root / "return_distribution_stats.csv"
        _ret_stats_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(_return_stats).to_csv(_ret_stats_path, index=False)

    # 4. Calculate VPIN/RFOI.
    imbalance_settings = dict(config.get("imbalance", {}))
    imbalance_results = run_imbalance(
        bvc_results, **imbalance_settings
    )

    # 5. Calibrate and filter Beta state separately for each clock.
    # Block-anchor forecasts use fixed period horizons (1, 5, 15) for every
    # series unless config["beta_state"]["forecast_steps"] overrides them.
    beta_settings = dict(config["beta_state"])
    _cal_first = beta_settings.pop("calibration_days_first", None)
    if _cal_first is not None and "calibration_start_day" not in beta_settings:
        _days = sorted(trades["day"].dropna().unique().tolist())
        if not _days:
            raise ValueError("No trading days in loaded trades for calibration_days_first.")
        beta_settings["calibration_start_day"] = str(_days[0])
        beta_settings["calibration_end_day"] = str(
            _days[min(int(_cal_first) - 1, len(_days) - 1)]
        )
    beta_config = _beta_config_from_dict(beta_settings)
    if not beta_config.forecast_steps:
        from dataclasses import replace as _dc_replace

        beta_config = _dc_replace(beta_config, forecast_steps=(1, 5, 15))
    beta_results: dict[str, pd.DataFrame] = {}
    beta_parameters: dict[str, dict[str, Any]] = {}

    for clock_name, frame in imbalance_results.items():
        result, params = fit_beta_state(frame, beta_config)
        params["forecast_horizon_labels"] = [
            f"{int(s)} periods" for s in beta_config.forecast_steps
        ]
        beta_results[clock_name] = result
        beta_parameters[clock_name] = params

    # 6. Persist outputs.
    saved: dict[str, Any] = {
        "trades": None,
        "clocks": {},
        "bvc": {},
        "imbalance": {},
        "beta_state": {},
        "plots": {},
    }

    save_intermediate = bool(
        config.get("output", {}).get("save_intermediate", True)
    )
    if save_intermediate:
        saved["trades"] = str(
            _save_frame(trades, output_root / "data" / "trades.parquet")
        )

    for clock_name in clocks:
        clock_dir = output_root / clock_name
        if save_intermediate:
            saved["clocks"][clock_name] = str(
                _save_frame(
                    clocks[clock_name],
                    clock_dir / "buckets.parquet",
                )
            )
            saved["bvc"][clock_name] = str(
                _save_frame(
                    bvc_results[clock_name],
                    clock_dir / "bvc.parquet",
                )
            )
            saved["imbalance"][clock_name] = str(
                _save_frame(
                    imbalance_results[clock_name],
                    clock_dir / "imbalance.parquet",
                )
            )

        saved["beta_state"][clock_name] = str(
            _save_frame(
                beta_results[clock_name],
                clock_dir / "beta_state.parquet",
            )
        )

    parameter_path = output_root / "beta_parameters.json"
    parameter_path.parent.mkdir(parents=True, exist_ok=True)
    parameter_path.write_text(
        json.dumps(beta_parameters, indent=2, default=_json_default),
        encoding="utf-8",
    )
    saved["beta_parameters"] = str(parameter_path)
    if _return_plot_paths:
        saved["return_plots"] = _return_plot_paths
        saved["return_distribution_stats"] = str(
            output_root / "return_distribution_stats.csv"
        )

    # 6b. Forecast evaluation (target-aligned block forecasts vs realised
    # flow on the same row, vs constant long-run baseline expit(level)).
    _eval_rows = []
    for _name, _res in beta_results.items():
        _level = float(beta_parameters[_name]["level"])
        _long_run = 1.0 / (1.0 + math.exp(-_level))
        for _s in beta_parameters[_name].get("forecast_steps", []):
            _col = f"fc_h{int(_s)}"
            if _col not in _res.columns:
                continue
            _err = (_res[_col] - _res["flow_imbalance"]).dropna()
            _base = (_long_run - _res["flow_imbalance"]).loc[_err.index]
            _eval_rows.append({
                "series": _name, "horizon_periods": int(_s), "n": int(len(_err)),
                "rmse": float(((_err ** 2).mean()) ** 0.5) if len(_err) else float("nan"),
                "mae": float(_err.abs().mean()) if len(_err) else float("nan"),
                "rmse_longrun_baseline": float(((_base ** 2).mean()) ** 0.5) if len(_err) else float("nan"),
            })
    _eval_frame = pd.DataFrame(_eval_rows)
    _eval_path = output_root / "forecast_evaluation.csv"
    _eval_path.parent.mkdir(parents=True, exist_ok=True)
    _eval_frame.to_csv(_eval_path, index=False)
    saved["forecast_evaluation"] = str(_eval_path)

    # 6c. Optional validation experiments A-D (CSV tables only; figures in notebooks).
    if config.get("output", {}).get("save_validation", False):
        _val_dir = output_root / "validation"
        _val_dir.mkdir(parents=True, exist_ok=True)
        _rows_a, _rows_b, _rows_c, _rows_d, _rows_sweep = [], [], [], [], []
        _flow_window = int(imbalance_settings.get("window", 50))
        for _name, _res in beta_results.items():
            _y = _res["flow_imbalance"]
            _comp = compare_distributions(_y)
            _comp.insert(0, "series", _name)
            _n_boot = int(config.get("output", {}).get("validation_bootstrap_B", 100))
            _comp["ks_p_boot"] = [
                bootstrap_ks_pvalue(_y, fam, B=_n_boot, seed=0)["ks_p_boot"]
                for fam in _comp["family"]
            ]
            _rows_a.append(_comp)
            _a = _vacf(_y.to_numpy(), 10)
            _ad = _vacf(np.diff(_y.dropna().to_numpy()), 10)
            _rows_b.append({
                "series": _name, "acf1": _a[1], "acf5": _a[5], "acf10": _a[10],
                "acf1_diff": _ad[1], "pacf1": _vpacf(_y.to_numpy(), 1)[1],
                "overlap_null_acf1": max(0.0, (_flow_window - 1) / _flow_window),
            })
            if _name in bvc_results:
                _sw = window_sweep(bvc_results[_name])
                _sw.insert(0, "series", _name)
                _rows_sweep.append(_sw)
            _phi = float(beta_parameters[_name]["concentration"])
            _scores = oos_static_vs_ar1(
                _res, _phi, beta_parameters[_name]["calibration_end_day"])
            _insample = one_step_scores(_res, _phi)
            _z = _res["standardised_innovation"].dropna()
            _rows_c.append({
                "series": _name, **_scores,
                "static_logscore_insample_leaked": _insample["static_logscore"],
                "ar1_logscore_insample": _insample["ar1_logscore"],
                "frac_abs_std_innov_gt2": float((_z.abs() > 2).mean()) if len(_z) else float("nan"),
                "innov_acf1": float(_vacf(_z.to_numpy(), 1)[1]) if len(_z) > 2 else float("nan"),
            })
            _p = beta_parameters[_name]
            for _scen, _kw, _elen in (
                ("isolated_shock", dict(shock_at=100, shock_len=1, shock_size=0.30), 1),
                ("repeated_shocks", dict(shock_at=100, shock_len=2, shock_size=0.30, shock_every=10), 50),
                ("abrupt_shift", dict(shift_at=100, shift_size=0.40), 90),
                ("gradual_shift", dict(shift_at=100, shift_size=0.40, shift_ramp_len=30), 90),
            ):
                _sim_y = simulate_series(_p["level"], _p["rho"], _p["process_var"],
                                         _p["concentration"], n=300, seed=42, **_kw)
                _sim_f = filter_series(_sim_y, _p["level"], _p["rho"],
                                       _p["process_var"], _p["concentration"])
                _rows_d.append({"series": _name, "scenario": _scen,
                                **scenario_metrics(_sim_f, 100, _elen),
                                **detection_metrics(_sim_f, 100, _elen)})
        if "volume_1min" in bvc_results:
            _bench = simulated_overlap_benchmark(
                bvc_results["volume_1min"],
                window=int(imbalance_settings.get("window", 50)),
                n_sim=int(config.get("output", {}).get("validation_n_sim", 100)),
            )
            _bench.insert(0, "series", "volume_1min")
            _bench.to_csv(_val_dir / "expB_simulated_null.csv", index=False)
        saved["validation"] = {}
        if "volume_1min" in bvc_results:
            saved["validation"]["expB_simulated_null.csv"] = str(
                _val_dir / "expB_simulated_null.csv")
        for _fname, _rows in (
            ("expA_distributions.csv", _rows_a),
            ("expB_persistence.csv", _rows_b),
            ("expB_window_sweep.csv", _rows_sweep),
            ("expC_static_vs_ar1.csv", _rows_c),
            ("expD_scenarios.csv", _rows_d),
        ):
            if _rows:
                _vpath = _val_dir / _fname
                pd.concat(_rows, ignore_index=True).to_csv(_vpath, index=False)
                saved["validation"][_fname] = str(_vpath)

    # 7. Save primary figures, one per symbol and clock.
    if config.get("output", {}).get("save_plots", True):
        display_timezone = config["output"].get("display_timezone")
        for clock_name, frame in beta_results.items():
            paths = plot_all_symbols(
                frame,
                output_dir=output_root / "plots" / clock_name,
                file_prefix=f"{clock_name}_state_price",
                timezone=display_timezone,
            )
            saved["plots"][clock_name] = {
                symbol: str(path) for symbol, path in paths.items()
            }

        # 7b. Per-horizon forecast plots (one figure per series x horizon).
        if config.get("output", {}).get("save_horizon_plots", True):
            saved["horizon_plots"] = {}
            for clock_name, frame in beta_results.items():
                saved["horizon_plots"][clock_name] = {}
                for _s in beta_parameters[clock_name].get("forecast_steps", []):
                    _fig, _axes = plot_horizon_forecast(
                        frame, horizon=int(_s),
                        output_path=output_root / "plots" / clock_name
                        / f"{clock_name}_h{int(_s)}_forecast.png",
                        tolerance=beta_config.tolerance,
                        timezone=display_timezone, show=False,
                    )
                    plt.close(_fig)
                    saved["horizon_plots"][clock_name][f"h{int(_s)}"] = str(
                        output_root / "plots" / clock_name
                        / f"{clock_name}_h{int(_s)}_forecast.png"
                    )

        # 7c. Classic legacy VPIN figure (volume 1-min series).
        if config.get("output", {}).get("save_legacy_plot", True) \
                and "volume_1min" in imbalance_results:
            _sym = str(trades["symbol"].iloc[0]) if len(trades) else "series"
            _fig, _axes = plot_legacy_vpin(
                imbalance_results["volume_1min"], symbol=_sym, show=False,
                output_path=output_root / "plots" / f"{_sym}_legacy_vpin.png",
                timezone=display_timezone,
            )
            plt.close(_fig)
            saved["legacy_plot"] = str(
                output_root / "plots" / f"{_sym}_legacy_vpin.png"
            )

    summary = {
        "data_summary": data_summary,
        "bvc_cdf_method": bvc_settings.get("cdf_method", "normal"),
        "clock_names": list(clocks),
        "beta_parameters": beta_parameters,
        "saved": saved,
    }
    summary_path = output_root / "run_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, default=_json_default),
        encoding="utf-8",
    )

    return {
        "trades": trades,
        "clocks": clocks,
        "bvc": bvc_results,
        "imbalance": imbalance_results,
        "beta_state": beta_results,
        "beta_parameters": beta_parameters,
        "data_summary": data_summary,
        "saved": saved,
        "summary_path": summary_path,
    }


def _deep_merge(base: dict, override: Mapping[str, Any]) -> dict:
    out = dict(base)
    for key, value in dict(override).items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _deep_merge(dict(out[key]), value)
        else:
            out[key] = value
    return out


def _parse_tickers_file(path: Path) -> list[dict[str, Any]]:
    """VPIN-style tickers file: one ticker per line, optional ,start,end fields."""
    entries: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.replace("\t", ",").split(",") if p.strip()]
        if not parts or parts[0].lower() in {"ticker", "tickers"}:
            continue
        entry: dict[str, Any] = {"ticker": parts[0].upper()}
        if len(parts) > 1:
            entry["start"] = parts[1]
        if len(parts) > 2:
            entry["end"] = parts[2]
        entries.append(entry)
    return entries


def load_run_config(path: str | Path) -> list[dict[str, Any]]:
    """Load a multi-stock run config into one full config per symbol.

    File schema (YAML or JSON):
        defaults:   # shared sections (data incl. common start/end, clocks,
                    # bvc, imbalance, beta_state, output); deep-copied.
        symbols:    # [RELIANCE, TCS, ...] or [{ticker: X, start:..., ...}]
        # tickers_file: optional alternative to `symbols:` (VPIN-style)

    Per-symbol entries may override any nested key (e.g. start/end,
    calibration_days_first). When more than one symbol is listed, each
    config's output root gets the ticker appended (``result/<TICKER>``)
    unless already suffixed. A config without `symbols` yields one config.
    """
    from copy import deepcopy

    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise ValueError(
                "YAML config requires PyYAML (pip install pyyaml); use JSON instead."
            ) from exc
        raw = yaml.safe_load(text) or {}
    else:
        raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping: {path}")

    defaults = deepcopy(raw.get("defaults") or {k: v for k, v in raw.items()
                                                 if k not in ("symbols", "tickers_file")})
    symbols = raw.get("symbols")
    if symbols is None and raw.get("tickers_file"):
        symbols = _parse_tickers_file(Path(raw["tickers_file"]))
    if not symbols:
        return [deepcopy(defaults)]

    entries: list[dict[str, Any]] = []
    for item in symbols:
        if isinstance(item, str):
            entries.append({"ticker": item})
        elif isinstance(item, Mapping) and item.get("ticker"):
            entries.append(dict(item))
        else:
            raise ValueError(f"Invalid symbols entry: {item!r}")

    configs: list[dict[str, Any]] = []
    for entry in entries:
        ticker = str(entry.pop("ticker")).upper()
        cfg = _deep_merge(deepcopy(defaults), entry)
        data = cfg.setdefault("data", {})
        data["symbols"] = [ticker]
        if len(entries) > 1:
            output = cfg.setdefault("output", {})
            root = str(output.get("root", "result"))
            if Path(root).name != ticker:
                output["root"] = str(Path(root) / ticker)
        configs.append(cfg)
    return configs


def run_for_symbols(
    configs: list[dict[str, Any]], fail_fast: bool = False
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Run one independent pipeline per symbol config; write a manifest.

    Returns (results_by_symbol, manifest_entries). Per-symbol failures are
    recorded in the manifest and the loop continues unless `fail_fast`.
    Manifest is written as manifest.json next to the output roots (parent
    of the first config's root, or the root itself for a single symbol).
    """
    results: dict[str, dict[str, Any]] = {}
    manifest: list[dict[str, Any]] = []
    for cfg in configs:
        data = cfg.get("data", {})
        symbols = data.get("symbols") or data.get("symbol") or []
        symbol = str(symbols[0]) if symbols else "unknown"
        root = str(cfg.get("output", {}).get("root", "result"))
        try:
            res = run_pipeline(cfg)
        except Exception as exc:  # noqa: BLE001 - recorded in manifest
            manifest.append({
                "symbol": symbol, "status": "error", "output_root": root,
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(f"[{symbol}] ERROR {type(exc).__name__}: {exc}")
            if fail_fast:
                break
            continue
        results[symbol] = res
        manifest.append({
            "symbol": symbol, "status": "ok", "output_root": root,
            "n_series": len(res["beta_state"]),
            "run_summary": str(res["summary_path"]),
        })
        print(f"[{symbol}] ok -> {root} ({len(res['beta_state'])} series)")

    if configs:
        first_root = Path(str(configs[0].get("output", {}).get("root", "result")))
        manifest_dir = first_root.parent if len(configs) > 1 else first_root
        manifest_dir.mkdir(parents=True, exist_ok=True)
        (manifest_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=_json_default),
            encoding="utf-8",
        )
    return results, manifest


EXAMPLE_CONFIG = {
    "data": {
        "source": "kdb",
        "symbols": ["RELIANCE"],
        "start": "03012022",
        "end": "07092022",
        "host": "localhost",
        "port": 5002,
        "session_start": "09:15:00",
        "session_end": "15:30:00",
        "include_session_end": True,
    },
    "clocks": {
        "intervals": ("1min", "5min", "15min"),
        "derive_bucket_params": True,
        "session_minutes_per_day": 375,
        "multifractal_base_interval": "1min",
        "multifractal_scales": (1, 5, 15),
        "multifractal_proxy": "trade_count",
    },
    "bvc": {
        "cdf_method": "normal",
        "volatility_window": 50,
        "volatility_min_periods": 20,
        "student_t_df": 5.0,
    },
    "imbalance": {
        "window": 50,
        "min_periods": 50,
        "reset_daily": False,
        "threshold_window": 500,
        "threshold_quantile": 0.95,
        "threshold_min_periods": 100,
        "threshold_mode": "rolling",
        "cdf_window": 50,
    },
    "beta_state": {
        "calibration_days_first": 5,
        "observation_col": "flow_imbalance",
        "lower_bound": 0.05,
        "upper_bound": 0.95,
        "tolerance": 0.10,
        "predictive_q_low": 0.01,
        "predictive_q_high": 0.99,
    },
    "output": {
        "root": "result",
        "save_intermediate": True,
        "save_plots": True,
        "display_timezone": "Asia/Kolkata",
    },
}
