"""Coordinate-descent tuner for ``MMConfig``.

Uses ONLY the development seeds (``benchmark.DEV_SEEDS``); the reported
benchmark uses disjoint evaluation seeds and unseen random regimes.

    PYTHONPATH=src python -m mm.tune --params base_half k_vol --seeds 3
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from .agents import FixedSpreadMM, MMConfig, ToxicityAwareMM
from .benchmark import DEV_SEEDS, run_episode
from .scenarios import SCENARIOS

GRID = {
    "base_half": [0.75, 1.0, 1.25, 1.5, 2.0],
    "k_vol": [0.0, 0.25, 0.5, 1.0],
    "skew": [0.05, 0.1, 0.2, 0.3],
    "base_size": [4, 5, 7, 9],
    "imb_dead": [0.2, 0.3, 0.4, 0.5],
    "k_imb": [7.0, 10.0, 14.0, 20.0, 28.0],
    "c_flow": [1.5, 3.0, 4.0, 5.0, 7.0],
    "m_min": [0.25, 0.5, 0.75, 1.0],
    "k_mo": [0.5, 1.0, 1.5, 2.5],
    "pull_ticks": [3.0, 5.0, 7.0, 99.0],
    "flow_decay": [0.7, 0.8, 0.85, 0.9],
    "horizon": [8, 12, 16],
    "max_extra": [6.0, 10.0, 14.0],
    "size_tox_k": [0.1, 0.2, 0.35, 0.6],
}


def objective(cfg: MMConfig, seeds) -> float:
    total = 0.0
    for sc in SCENARIOS.values():
        for s in seeds:
            lineup = [lambda: ToxicityAwareMM(cfg, name="ToxAware"),
                      lambda: ToxicityAwareMM(dataclasses.replace(cfg, k_imb=0.0, c_flow=0.0, k_mo=0.0), name="AS-Plain"),
                      lambda: FixedSpreadMM("Fixed-2", 2.0, 3), lambda: FixedSpreadMM("Tight-1", 1.0, 5)]
            _, res = run_episode(sc, s, lineup)
            total += res["ToxAware"]["pnl"]
    return total / (len(SCENARIOS) * len(seeds))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", nargs="+", default=list(GRID))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--state", default="/tmp/tune_state.json")
    a = ap.parse_args()
    st = Path(a.state)
    cfg = MMConfig(**json.loads(st.read_text())) if st.exists() else MMConfig()
    seeds = DEV_SEEDS[: a.seeds]
    best = objective(cfg, seeds)
    print(f"start objective {best:.0f}", flush=True)
    for p in a.params:
        for v in GRID[p]:
            if v == getattr(cfg, p):
                continue
            cand = dataclasses.replace(cfg, **{p: v})
            o = objective(cand, seeds)
            print(f"  {p}={v}: {o:.0f}", flush=True)
            if o > best:
                best, cfg = o, cand
        print(f"-> {p}={getattr(cfg, p)} (obj {best:.0f})", flush=True)
        st.write_text(json.dumps(dataclasses.asdict(cfg)))
    print(json.dumps(dataclasses.asdict(cfg), indent=1))


if __name__ == "__main__":
    main()
