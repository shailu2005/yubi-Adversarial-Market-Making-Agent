"""Command-line entry point: ``python -m mm <benchmark|tournament>``."""
from __future__ import annotations

import argparse
import importlib

from .agents.base import MarketMaker
from .benchmark import default_lineup, run_benchmark, run_episode
from .scenarios import SCENARIOS


def _load(spec: str) -> MarketMaker:
    mod, _, cls = spec.partition(":")
    return getattr(importlib.import_module(mod), cls)()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="mm")
    sub = p.add_subparsers(dest="cmd")
    b = sub.add_parser("benchmark", help="full benchmark (default)")
    b.add_argument("--quick", action="store_true")
    b.add_argument("--out", default="results")
    t = sub.add_parser("tournament", help="one scenario; optionally add external agents (module:Class)")
    t.add_argument("--scenario", default="adversarial", choices=sorted(SCENARIOS))
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--agent", action="append", default=[], help="external agent as module:Class")
    a = p.parse_args(argv)

    if a.cmd == "tournament":
        lineup = default_lineup() + [(lambda s=s: _load(s)) for s in a.agent]
        _, res = run_episode(SCENARIOS[a.scenario], a.seed, lineup)
        print(f"{'agent':<12}{'PnL':>9}{'Sharpe':>8}{'max|inv|':>9}{'informed%':>10}")
        for n, m in sorted(res.items(), key=lambda kv: -kv[1]["pnl"]):
            print(f"{n:<12}{m['pnl']:>9.0f}{m['sharpe']:>8.3f}{m['max_abs_inv']:>9.0f}{100*m['informed_share']:>10.1f}")
    else:
        run_benchmark(quick=getattr(a, "quick", False), out_dir=getattr(a, "out", "results"))
