"""Benchmark harness: head-to-head tournament across stress scenarios + OOS random regimes."""
from __future__ import annotations

import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Callable, Dict, List

from .agents import FixedSpreadMM, MMConfig, ToxicityAwareMM
from .agents.base import MarketMaker
from .metrics import percentile, summarize
from .orderbook import OrderBook
from .risk import RiskLimits
from .scenarios import SCENARIOS, random_scenario
from .sim import SimConfig, Simulation
from .types import BUY, SELL

DEV_SEEDS = list(range(100, 106))  # used while hand-tuning parameters
EVAL_SEEDS = list(range(2000, 2008))  # disjoint, never used for tuning
OOS_SEEDS = list(range(5000, 5016))  # random unseen regimes

AgentFactory = Callable[[], MarketMaker]


def default_lineup() -> List[AgentFactory]:
    plain = MMConfig(k_imb=0.0, c_flow=0.0, k_mo=0.0)  # ablation: Avellaneda-Stoikov only
    return [
        lambda: ToxicityAwareMM(name="ToxAware"),
        lambda: ToxicityAwareMM(plain, name="AS-Plain"),
        lambda: FixedSpreadMM("Fixed-2", 2.0, 3),
        lambda: FixedSpreadMM("Tight-1", 1.0, 5),
    ]


def run_episode(cfg: SimConfig, seed: int, lineup: List[AgentFactory], limits: RiskLimits = RiskLimits()):
    sim = Simulation(cfg, [f() for f in lineup], limits, seed).run()
    return sim, summarize(sim)


def _mean_se(xs: List[float]):
    m = statistics.fmean(xs)
    se = statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0
    return m, se


def evaluate(cfgs: Dict[str, SimConfig], seeds: List[int], lineup: List[AgentFactory]):
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for sc_name, cfg in cfgs.items():
        per_agent: Dict[str, Dict[str, List[float]]] = {}
        wins: Dict[str, int] = {}
        for s in seeds:
            _, res = run_episode(cfg, s, lineup)
            best = max(res, key=lambda n: res[n]["pnl"])
            wins[best] = wins.get(best, 0) + 1
            for n, m in res.items():
                for k, v in m.items():
                    per_agent.setdefault(n, {}).setdefault(k, []).append(v)
        out[sc_name] = {}
        for n, ms in per_agent.items():
            pm, pse = _mean_se(ms["pnl"])
            out[sc_name][n] = {
                "pnl_mean": pm, "pnl_se": pse,
                "sharpe": statistics.fmean(ms["sharpe"]),
                "max_dd": statistics.fmean(ms["max_drawdown"]),
                "max_abs_inv": max(ms["max_abs_inv"]),
                "informed_share": statistics.fmean(ms["informed_share"]),
                "markout": statistics.fmean(ms["markout_per_unit"]),
                "fills": statistics.fmean(ms["fills"]),
                "lat_p99_us": max(ms["lat_p99_us"]),
                "win_rate": wins.get(n, 0) / len(seeds),
                "halted": sum(ms["halted"]),
            }
    return out


def book_throughput(n_ops: int = 200_000, seed: int = 1) -> Dict[str, float]:
    """Raw matching-engine throughput (mixed add/cancel/market flow)."""
    rng = random.Random(seed)
    book = OrderBook()
    live: List[int] = []
    t0 = time.perf_counter()
    for i in range(n_ops):
        r = rng.random()
        if r < 0.55:
            side = rng.choice((BUY, SELL))
            px = 10_000 + (-1 if side == BUY else 1) * rng.randint(1, 30)
            o, _ = book.add_limit("x", side, px, rng.randint(1, 5), i, post_only=True)
            if o:
                live.append(o.id)
        elif r < 0.85 and live:
            book.cancel(live.pop(rng.randrange(len(live))))
        else:
            book.ioc(f"t{i % 3}", rng.choice((BUY, SELL)), rng.randint(1, 8), i)
    dt = time.perf_counter() - t0
    return {"ops": n_ops, "seconds": dt, "ops_per_sec": n_ops / dt}


def _fmt_table(title: str, data: Dict[str, Dict[str, Dict[str, float]]]) -> str:
    lines = [f"\n### {title}", "",
             "| scenario | agent | PnL (mean ± se) | Sharpe | max DD | max|inv| | informed fill % | markout/unit | win % |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for sc, agents in data.items():
        for n, m in agents.items():
            lines.append(
                f"| {sc} | {n} | {m['pnl_mean']:.0f} ± {m['pnl_se']:.0f} | {m['sharpe']:.3f} | {m['max_dd']:.0f} | "
                f"{m['max_abs_inv']:.0f} | {100*m['informed_share']:.1f} | {m['markout']:.2f} | {100*m['win_rate']:.0f} |"
            )
    return "\n".join(lines)


def run_benchmark(quick: bool = False, out_dir: str = "results") -> Dict:
    t0 = time.time()
    seeds = EVAL_SEEDS[:3] if quick else EVAL_SEEDS
    oos = OOS_SEEDS[:4] if quick else OOS_SEEDS
    lineup = default_lineup()
    report: Dict = {"environment": {"limits": RiskLimits().__dict__, "steps": SimConfig().steps,
                                    "eval_seeds": seeds, "oos_seeds": oos, "lineup": [f().name for f in lineup]}}

    print("== Head-to-head tournament on named scenarios (disjoint eval seeds) ==", flush=True)
    named = evaluate(SCENARIOS, seeds, lineup)
    report["named_scenarios"] = named
    print(_fmt_table("Named scenarios", named), flush=True)

    print("\n== Out-of-sample: randomly drawn market regimes ==", flush=True)
    oos_cfgs = {f"oos-{s}": random_scenario(s) for s in oos}
    oos_res = evaluate(oos_cfgs, [OOS_SEEDS[0]], lineup)
    report["oos"] = oos_res
    names = [f().name for f in lineup]
    pnls = {n: [oos_res[k][n]["pnl_mean"] for k in oos_res] for n in names}
    ranks = {n: 0.0 for n in names}
    for k in oos_res:
        order = sorted(names, key=lambda n: -oos_res[k][n]["pnl_mean"])
        for r, n in enumerate(order, 1):
            ranks[n] += r / len(oos_res)
    inv_ok = all(oos_res[k][n]["max_abs_inv"] <= RiskLimits().max_inventory for k in oos_res for n in names)
    summ = {n: {"mean_pnl": statistics.fmean(pnls[n]), "median_pnl": statistics.median(pnls[n]),
                "pct_profitable": 100 * sum(p > 0 for p in pnls[n]) / len(pnls[n]), "mean_rank": ranks[n]}
            for n in names}
    report["oos_summary"] = summ
    report["oos_inventory_limit_respected"] = inv_ok
    print("\n| agent | mean PnL | median PnL | % regimes profitable | mean rank (1=best) |\n|---|---:|---:|---:|---:|")
    for n, m in summ.items():
        print(f"| {n} | {m['mean_pnl']:.0f} | {m['median_pnl']:.0f} | {m['pct_profitable']:.0f} | {m['mean_rank']:.2f} |")
    print(f"\nInventory limit respected in every OOS regime by every agent: {inv_ok}")

    print("\n== Engineering benchmarks ==")
    tp = book_throughput(60_000 if quick else 200_000)
    report["matching_engine"] = tp
    lat = {n: max(named[sc][n]["lat_p99_us"] for sc in named) for n in names}
    report["decision_latency_p99_us"] = lat
    print(f"Matching engine: {tp['ops_per_sec']:,.0f} ops/s ({tp['ops']:,} mixed ops in {tp['seconds']:.2f}s)")
    print("Agent decision latency p99 (quote+risk gate, microseconds): "
          + ", ".join(f"{n}={v:.0f}" for n, v in lat.items()))

    report["wall_seconds"] = time.time() - t0
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "benchmark.json").write_text(json.dumps(report, indent=2))
    print(f"\nWrote {out_dir}/benchmark.json  (total {report['wall_seconds']:.0f}s)")
    return report
