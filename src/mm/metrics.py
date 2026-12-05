"""Post-run analytics. Markouts are computed against the TRUE latent value (ground truth)."""
from __future__ import annotations

import math
import statistics
from typing import Dict, List

from .sim import Account, Simulation

MARKOUT_H = 12


def percentile(xs: List[float], p: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, math.ceil(p / 100 * len(xs)) - 1))
    return xs[k]


def max_drawdown(eq: List[float]) -> float:
    peak, dd = float("-inf"), 0.0
    for x in eq:
        peak = max(peak, x)
        dd = max(dd, peak - x)
    return dd


def summarize_account(sim: Simulation, a: Account) -> Dict[str, float]:
    eq = a.equity
    inc = [b - x for x, b in zip(eq, eq[1:])]
    sd = statistics.pstdev(inc) if len(inc) > 1 else 0.0
    vol = sum(f[3] for f in a.fills)
    informed_vol = sum(f[3] for f in a.fills if f[4] in ("informed", "manip"))
    last = len(sim.v_hist) - 1
    mo = sum(f[1] * (sim.v_hist[min(last, f[0] + MARKOUT_H)] - f[2]) * f[3] for f in a.fills)
    lat = [x / 1000.0 for x in a.latencies_ns]
    return {
        "pnl": eq[-1],
        "sharpe": (statistics.fmean(inc) / sd) if sd > 0 else 0.0,
        "max_drawdown": max_drawdown(eq),
        "max_abs_inv": a.max_abs_inv,
        "fills": len(a.fills),
        "volume": vol,
        "informed_share": informed_vol / vol if vol else 0.0,
        "markout_per_unit": mo / vol if vol else 0.0,
        "msgs_per_fill": a.msgs / max(1, len(a.fills)),
        "halted": float(a.gate.halted),
        "lat_p50_us": percentile(lat, 50),
        "lat_p99_us": percentile(lat, 99),
    }


def summarize(sim: Simulation) -> Dict[str, Dict[str, float]]:
    return {n: summarize_account(sim, a) for n, a in sim.accts.items()}
