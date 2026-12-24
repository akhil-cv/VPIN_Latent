"""CLI entry point for VPIN_Latent (thin wrapper over pipeline.run_pipeline).

Usage:
    python src/run.py --config config/nse_kdb.yaml
    python src/run.py --symbols RELIANCE --start 03012022 --end 20012022 --out result/cli_run
    python src/run.py --config config/nse_kdb.json --symbols RELIANCE,TCS --no-horizon-plots

Config file may be YAML (.yaml/.yml, needs PyYAML) or JSON (.json).
Without --config, EXAMPLE_CONFIG from pipeline.py is used as the base.
Command-line options override the corresponding config values.
"""
from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import EXAMPLE_CONFIG, load_run_config, run_for_symbols, run_pipeline  # noqa: E402


def _load_config_file(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover
            raise SystemExit(
                "YAML config requires PyYAML (pip install pyyaml), "
                "or use a .json config instead."
            ) from exc
        cfg = yaml.safe_load(text) or {}
    else:
        cfg = json.loads(text)
    if not isinstance(cfg, dict):
        raise SystemExit(f"Config root must be a mapping: {path}")
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the VPIN_Latent pipeline (same code path as the notebook)."
    )
    parser.add_argument("--config", type=Path, default=None,
                        help="YAML/JSON run configuration")
    parser.add_argument("--symbols", type=str, default=None,
                        help="Comma-separated NSE symbols (kdb source), e.g. RELIANCE,TCS")
    parser.add_argument("--start", type=str, default=None,
                        help="Start date ddmmyyyy or yyyy-mm-dd")
    parser.add_argument("--end", type=str, default=None,
                        help="End date ddmmyyyy or yyyy-mm-dd")
    parser.add_argument("--out", type=str, default=None,
                        help="Output root directory")
    parser.add_argument("--intervals", type=str, default=None,
                        help="Comma-separated clock intervals, e.g. 1min,5min,15min")
    parser.add_argument("--no-plots", action="store_true", help="Skip all figures")
    parser.add_argument("--no-horizon-plots", action="store_true",
                        help="Skip per-horizon forecast figures")
    parser.add_argument("--no-return-plots", action="store_true",
                        help="Skip return-distribution KDE/PP/QQ figures")
    parser.add_argument("--no-intermediate", action="store_true",
                        help="Do not save intermediate parquet stages")
    args = parser.parse_args(argv)

    def _apply_overrides(config: dict, ticker: str | None) -> dict:
        data = config.setdefault("data", {})
        if args.start:
            data["start"] = args.start
        if args.end:
            data["end"] = args.end
        if args.intervals:
            config.setdefault("clocks", {})["intervals"] = tuple(
                s.strip() for s in args.intervals.split(",") if s.strip()
            )
        output = config.setdefault("output", {})
        if args.out:
            output["root"] = (
                str(Path(args.out) / ticker) if ticker else args.out
            )
        if args.no_plots:
            output["save_plots"] = False
        if args.no_horizon_plots:
            output["save_horizon_plots"] = False
        if args.no_return_plots:
            output["save_return_plots"] = False
        if args.no_intermediate:
            output["save_intermediate"] = False
        return config

    if args.config:
        # Multi-stock aware path: one independent run per listed symbol.
        configs = load_run_config(args.config)
        if args.symbols:
            wanted = {s.strip().upper() for s in args.symbols.split(",") if s.strip()}
            configs = [
                c for c in configs
                if str((c.get("data", {}).get("symbols") or [""])[0]).upper() in wanted
            ]
            if not configs:
                raise SystemExit(f"No configured symbols match --symbols {sorted(wanted)}")
        configs = [
            _apply_overrides(
                c,
                str((c.get("data", {}).get("symbols") or [None])[0])
                if len(configs) > 1 else None,
            )
            for c in configs
        ]
        _results, manifest = run_for_symbols(configs)
        print("manifest:", manifest)
        return 0

    config = deepcopy(EXAMPLE_CONFIG)
    data = config.setdefault("data", {})
    if args.symbols:
        data["source"] = "kdb"
        data["symbols"] = [s.strip() for s in args.symbols.split(",") if s.strip()]
    config = _apply_overrides(config, ticker=None)

    results = run_pipeline(config)

    print("data:", results["data_summary"])
    print("series:", {k: len(v) for k, v in results["beta_state"].items()})
    print("beta_parameters:", results["saved"].get("beta_parameters"))
    print("forecast_evaluation:", results["saved"].get("forecast_evaluation"))
    print("run_summary:", results["summary_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
