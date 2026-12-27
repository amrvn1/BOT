"""One-command walk-forward evaluation harness.

Runs expanding walk-forward validation for every symbol CSV in a data folder
and stresses execution costs at 1x / 2x / 3x spread and slippage.

Expected data files (MT5 export format: time,open,high,low,close,tick_volume):
    <SYMBOL>_M15.csv   (or the configured base timeframe)
    <SYMBOL>_H1.csv    (optional; if missing, H1 is resampled from M15)

Example:
    python evaluate.py --data-dir data --output reports/increment5_evaluation.json
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from backtester import evaluate_strategy_modules, load_ohlcv_csv, run_cost_stress
from session_analysis import describe_trade_sessions


def _parse_symbols(symbols: Optional[Sequence[str]]) -> Optional[List[str]]:
    if not symbols:
        return None
    return [s.strip().upper() for s in symbols if str(s).strip()]


def discover_symbols(data_dir: Path, timeframe: str = "M15",
                     symbols: Optional[Sequence[str]] = None) -> Dict[str, Path]:
    """Find <SYMBOL>_<timeframe>*.csv files in data_dir."""
    wanted = _parse_symbols(symbols)
    suffix = f"_{timeframe.upper()}"
    found: Dict[str, Path] = {}
    for path in sorted(data_dir.glob("*.csv")):
        stem = path.stem
        upper = stem.upper()
        marker = f"_{timeframe.upper()}_"
        if marker in upper:
            symbol = upper.split(marker)[0]
        elif upper.endswith(suffix):
            symbol = upper[: -len(suffix)]
        else:
            continue
        if "_H1" in upper or "_H4" in upper:
            continue
        if wanted is not None and symbol not in wanted:
            continue
        found.setdefault(symbol, path)
    if not found:
        raise FileNotFoundError(
            f"No *_{timeframe.upper()}.csv files found in {data_dir}"
        )
    return found


def _find_htf_file(data_dir: Path, symbol: str, htf_timeframe: str) -> Optional[Path]:
    candidates = sorted(data_dir.glob(f"{symbol}_*{htf_timeframe.upper()}*.csv"))
    for path in candidates:
        stem = path.stem.upper()
        if stem.startswith(f"{symbol}_") and htf_timeframe.upper() in stem:
            return path
    return None


def _fold_summary(folds: List[Dict[str, Any]]) -> Dict[str, Any]:
    positive = sum(
        1 for f in folds
        if float(f.get("profit_factor", 0.0)) > 1.0 and float(f.get("expectancy_r", 0.0)) > 0.0
    )
    return {"positive_folds": positive, "total_folds": len(folds)}


def run_evaluation(
    data_dir: str | Path,
    config: Optional[Dict[str, Any]] = None,
    symbols: Optional[Sequence[str]] = None,
    cost_multipliers: Sequence[float] = (1.0, 2.0, 3.0),
    output: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Evaluate every symbol file in data_dir and build a compact report."""
    root = Path(data_dir)
    cfg = dict(config or {})
    timeframe = str(cfg.get("timeframe", "M15"))
    htf_timeframe = str(cfg.get("mtf_confirmation_timeframe", "H1"))
    files = discover_symbols(root, timeframe, symbols)
    per_symbol: Dict[str, Any] = {}
    summary: List[Dict[str, Any]] = []
    for symbol, path in files.items():
        df = load_ohlcv_csv(path)
        htf_path = _find_htf_file(root, symbol, htf_timeframe)
        htf_df = load_ohlcv_csv(htf_path) if htf_path is not None else None
        result = run_cost_stress(
            df, symbol, cfg, cost_multipliers=cost_multipliers, htf_df=htf_df,
        )
        dates = {
            "start": str(df["time"].iloc[0]),
            "end": str(df["time"].iloc[-1]),
            "rows": int(len(df)),
        }
        per_symbol[symbol] = {
            "file": str(path),
            "htf_file": str(htf_path) if htf_path is not None else None,
            "htf_source": "csv" if htf_path is not None else "resampled_from_base",
            "dates": dates,
            "rows_evaluated": result["rows_evaluated"],
            "levels": result["levels"],
            "session_tables": {
                label: describe_trade_sessions(trades, cfg.get("broker_timezone", "UTC")).to_dict("records")
                for label, trades in result["trades_by_cost"].items()
            },
        }
        for label, level in result["levels"].items():
            agg = level["aggregate"]
            folds_info = _fold_summary(level["folds"])
            summary.append({
                "symbol": symbol,
                "cost": label,
                "multiplier": level["multiplier"],
                "effective_spread_pips": level["effective_costs"]["spread_cost_pips_estimate"],
                "effective_slippage_pips": level["effective_costs"]["slippage_pips"],
                "trades": agg["trades"],
                "win_rate_pct": agg["win_rate_pct"],
                "trades_per_day": agg["trades_per_day"],
                "average_cost_fraction_of_stop": agg["average_cost_fraction_of_stop"],
                "break_even_win_rate": agg["break_even_win_rate"],
                "profit_factor": agg["profit_factor"],
                "expectancy_r": agg["expectancy_r"],
                "max_drawdown_pct": agg["max_drawdown_pct"],
                "mean_macro_f1": agg.get("mean_macro_f1", 0.0),
                **folds_info,
            })
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(root),
        "timeframe": timeframe,
        "htf_timeframe": htf_timeframe,
        "base_costs": {
            "spread_cost_pips_estimate": float(cfg.get("spread_cost_pips_estimate", 1.5)),
            "slippage_pips": float(cfg.get("slippage_pips", 0.0)),
        },
        "cost_multipliers": [float(m) for m in cost_multipliers],
        "symbols": list(files.keys()),
        "per_symbol": per_symbol,
        "summary": summary,
    }
    if output is not None:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        if value == float("inf"):
            return "inf"
        return f"{value:.4f}"
    return str(value)


def print_report(report: Dict[str, Any]) -> None:
    print(f"Symbols: {', '.join(report['symbols'])}")
    print(f"Base costs: spread={report['base_costs']['spread_cost_pips_estimate']} pips, "
          f"slippage={report['base_costs']['slippage_pips']} pips")
    print()
    header = f"{'symbol':<8} {'cost':<4} {'trades':>6} {'PF':>8} {'exp_R':>8} {'maxDD%':>8} {'pos_folds':>9}"
    print(header)
    print("-" * len(header))
    for row in report["summary"]:
        print(
            f"{row['symbol']:<8} {row['cost']:<4} {row['trades']:>6} "
            f"{_fmt(row['profit_factor']):>8} {_fmt(row['expectancy_r']):>8} "
            f"{_fmt(row['max_drawdown_pct']):>8} "
            f"{row['positive_folds']}/{row['total_folds']:>1}      "
        )
    print()
    print("Per fold (PF / exp_R / maxDD% / trades):")
    for symbol, sym_data in report["per_symbol"].items():
        for label, level in sym_data["levels"].items():
            parts = []
            for fold in level["folds"]:
                parts.append(
                    f"F{fold['fold']}: {_fmt(fold['profit_factor'])}/"
                    f"{_fmt(fold['expectancy_r'])}/"
                    f"{_fmt(fold['max_drawdown_pct'])}%/{fold['trades']}t"
                )
            print(f"  {symbol} {label}: " + "  ".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-symbol walk-forward evaluation with 1x/2x/3x cost stress"
    )
    parser.add_argument("--data-dir", default="data", help="Folder with <SYMBOL>_M15.csv files")
    parser.add_argument("--config", default="config.json", help="Config JSON path (optional)")
    parser.add_argument("--symbols", default=None, help="Comma-separated symbols (default: all found)")
    parser.add_argument("--costs", default="1,2,3", help="Comma-separated cost multipliers")
    parser.add_argument("--output", default="reports/increment5_evaluation.json")
    parser.add_argument("--modules", action="store_true",
                        help="Also evaluate canonical strategy modules separately")
    args = parser.parse_args()

    config: Dict[str, Any] = {}
    cfg_path = Path(args.config)
    if cfg_path.is_file():
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
    config["live_trading"] = False
    symbols = args.symbols.split(",") if args.symbols else None
    multipliers = [float(x) for x in args.costs.split(",") if x.strip()]
    report = run_evaluation(
        args.data_dir, config=config, symbols=symbols,
        cost_multipliers=multipliers, output=args.output,
    )
    if args.modules:
        module_reports = {}
        root = Path(args.data_dir)
        for symbol, path in discover_symbols(root, timeframe=str(config.get("timeframe", "M15")), symbols=symbols).items():
            df = load_ohlcv_csv(path)
            htf_path = _find_htf_file(root, symbol, str(config.get("mtf_confirmation_timeframe", "H1")))
            htf_df = load_ohlcv_csv(htf_path) if htf_path is not None else None
            module_reports[symbol] = evaluate_strategy_modules(
                df, symbol, config, htf_df, cost_multipliers=multipliers
            )
        module_path = Path(args.output).with_name("increment4_strategy_modules.json")
        module_path.parent.mkdir(parents=True, exist_ok=True)
        module_path.write_text(json.dumps(module_reports, indent=2), encoding="utf-8")
        print(f"\nSaved module table: {module_path}")
    print_report(report)
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
