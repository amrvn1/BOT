"""Reproducible backtest run records and replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from backtester import load_ohlcv_csv, run_cost_stress


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(config: Mapping) -> str:
    return hashlib.sha256(canonical_json(dict(config)).encode("utf-8")).hexdigest()


def code_version() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _cost_model(config: Mapping) -> dict:
    keys = (
        "fill_mode",
        "spread_cost_pips_estimate",
        "slippage_pips",
        "rollover_spread_multiplier",
        "quiet_session_spread_pips",
        "news_spread_widening_pips",
        "commission_pips_round_trip",
        "swap_long_pips_per_day",
        "swap_short_pips_per_day",
        "entry_latency_bars",
    )
    return {key: config.get(key) for key in keys}


def _apply_seeds(seeds: Mapping) -> None:
    random.seed(int(seeds.get("python", 42)))
    np.random.seed(int(seeds.get("numpy", 42)))


def create_run_record(output_dir: str | Path, data_path: str | Path,
                      symbol: str, config: Mapping,
                      cost_multipliers: Iterable[float] = (1.0, 2.0, 3.0),
                      seeds: Mapping | None = None,
                      run_name: str | None = None) -> dict:
    source = Path(data_path)
    if not source.is_file():
        raise FileNotFoundError(source)

    base_config = dict(config)
    cost_values = [float(value) for value in cost_multipliers]
    seed_values = dict(seeds or {"python": 42, "numpy": 42})
    cfg_hash = config_hash(base_config)
    run_name = run_name or f"{symbol.lower()}-{cfg_hash[:12]}"

    record_dir = Path(output_dir) / run_name
    record_dir.mkdir(parents=True, exist_ok=True)
    frozen = record_dir / "input.csv"
    shutil.copy2(source, frozen)
    if sha256_file(source) != sha256_file(frozen):
        raise RuntimeError("Frozen input copy hash mismatch")

    _apply_seeds(seed_values)
    df = load_ohlcv_csv(frozen)
    htf_path = source.parent / f"{symbol.upper()}_H1.csv"
    htf_df = load_ohlcv_csv(htf_path) if htf_path.is_file() else None
    raw = run_cost_stress(
        df,
        symbol,
        base_config,
        cost_multipliers=cost_values,
        htf_df=htf_df,
    )

    trades = []
    for label, trade_list in raw["trades_by_cost"].items():
        for trade in trade_list:
            base_spread = float(base_config.get("spread_cost_pips_estimate", 0.0) or 0.0)
            spread_pips = base_spread * float(label.rstrip("x")) * 2.0
            slippage_pips = float(base_config.get("slippage_pips", 0.0) or 0.0) * float(label.rstrip("x"))
            trades.append({
                "cost_level": label,
                "spread_pips": float(trade.get("spread_pips", spread_pips) or spread_pips),
                "slippage_pips": float(trade.get("slippage_pips", slippage_pips) or slippage_pips),
                "commission_pips": float(base_config.get("commission_pips_round_trip", 0.0) or 0.0),
                "swap_pips": float(base_config.get("swap_long_pips_per_day", 0.0) or 0.0),
                **trade,
            })

    metrics = {
        label: level["aggregate"]
        for label, level in raw["levels"].items()
    }
    record = {
        "run_name": run_name,
        "symbol": symbol,
        "input": {
            "sha256": sha256_file(frozen),
            "frozen_copy": str(frozen.resolve()),
            "original_path": str(source.resolve()),
        },
        "config": base_config,
        "config_hash": cfg_hash,
        "cost_model": _cost_model(base_config),
        "cost_multipliers": cost_values,
        "code_version": code_version(),
        "seeds": seed_values,
        "metrics": metrics,
        "trades": trades,
    }
    record_path = record_dir / "run_record.json"
    record["_record_path"] = str(record_path.resolve())
    record["record_path"] = str(record_path.resolve())
    record["raw"] = raw
    record_path.write_text(
        json.dumps(
            {key: value for key, value in record.items() if key not in {"_record_path", "raw"}},
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    return record


def replay_run_record(record_path: str | Path) -> dict:
    path = Path(record_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    record = json.loads(path.read_text(encoding="utf-8"))

    frozen = Path(record["input"]["frozen_copy"])
    if not frozen.is_file():
        raise FileNotFoundError(f"Frozen input is missing: {frozen}")
    if sha256_file(frozen) != record["input"]["sha256"]:
        raise RuntimeError("Frozen input SHA256 mismatch")

    _apply_seeds(record["seeds"])
    df = load_ohlcv_csv(frozen)
    symbol = record["symbol"]
    htf_path = frozen.parent / f"{symbol.upper()}_H1.csv"
    htf_df = load_ohlcv_csv(htf_path) if htf_path.is_file() else None
    raw = run_cost_stress(
        df,
        symbol,
        record["config"],
        cost_multipliers=record["cost_multipliers"],
        htf_df=htf_df,
    )

    trades = []
    for label, trade_list in raw["trades_by_cost"].items():
        for trade in trade_list:
            base_spread = float(record["config"].get("spread_cost_pips_estimate", 0.0) or 0.0)
            spread_pips = base_spread * float(label.rstrip("x")) * 2.0
            slippage_pips = float(record["config"].get("slippage_pips", 0.0) or 0.0) * float(label.rstrip("x"))
            trades.append({
                "cost_level": label,
                "spread_pips": spread_pips,
                "slippage_pips": slippage_pips,
                "commission_pips": float(record["config"].get("commission_pips_round_trip", 0.0) or 0.0),
                "swap_pips": float(record["config"].get("swap_long_pips_per_day", 0.0) or 0.0),
                **trade,
            })
    metrics = {
        label: level["aggregate"]
        for label, level in raw["levels"].items()
    }
    replay_record = {
        "metrics": metrics,
        "trades": trades,
        "raw": raw,
        "_record_path": str(path.resolve()),
    }
    return replay_record


def main() -> int:
    parser = argparse.ArgumentParser(description="Create or replay reproducible backtest records")
    sub = parser.add_subparsers(dest="command", required=True)

    create = sub.add_parser("create")
    create.add_argument("--data", required=True)
    create.add_argument("--symbol", default="EURUSD")
    create.add_argument("--config", default="config.json")
    create.add_argument("--output", default="reports/runs")
    create.add_argument("--name", default=None)
    create.add_argument("--costs", default="1,2,3")

    replay = sub.add_parser("replay")
    replay.add_argument("--record", required=True)
    args = parser.parse_args()

    if args.command == "create":
        config = json.loads(Path(args.config).read_text(encoding="utf-8")) if Path(args.config).is_file() else {}
        costs = [float(value) for value in args.costs.split(",") if value.strip()]
        record = create_run_record(
            args.output,
            args.data,
            args.symbol,
            config,
            cost_multipliers=costs,
            run_name=args.name,
        )
        print(record["record_path"])
        return 0

    replayed = replay_run_record(args.record)
    print(json.dumps(replayed["metrics"], indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
