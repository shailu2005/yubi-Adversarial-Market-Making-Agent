"""Discrete-time market simulator with adversarial order flow.

World model
-----------
* Latent fair value ``v`` follows a diffusion with Poisson jumps. Agents never see it.
* Agents see a *public reference price* = v lagged by ``ref_lag`` steps plus noise
  (think benchmark curve / another venue). It is stale right after a jump,
  which is exactly when informed traders pick off quotes -> adverse selection.
* Flow per step (after all agents have (re)quoted, agent order randomised each step):
    - noise traders: Poisson arrivals of random-side market orders (uninformed)
    - informed trader: sees ``v`` and sends marketable IOC orders only when a
      resting quote is mispriced by at least ``informed_edge`` ticks (toxic flow)
    - manipulator: one-sided momentum-ignition burst with NO information,
      followed by a reversal trade (targets agents that chase order flow)
    - background LP: slow, wide, stale liquidity provider (backstop depth)
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from time import perf_counter_ns
from typing import Deque, Dict, List, Optional, Tuple

from .agents.base import MarketMaker
from .orderbook import OrderBook
from .risk import RiskGate, RiskLimits
from .types import BUY, SELL, Fill, Observation, Order, Quote


@dataclass(frozen=True)
class SimConfig:
    steps: int = 4000
    start_price: int = 10_000
    sigma: float = 0.5  # diffusion, ticks / step
    jump_prob: float = 0.001
    jump_size: float = 10.0  # mean |jump| in ticks
    ref_lag: int = 8
    ref_noise: float = 0.3
    noise_rate: float = 0.8  # mean noise arrivals / step
    noise_max_size: int = 3
    informed_prob: float = 0.2  # prob. informed trader is active in a step
    informed_size: int = 4
    informed_edge: float = 1.0
    manip_prob: float = 0.0  # per-step prob. of starting a manipulation episode
    manip_len: int = 6
    manip_size: int = 3
    bg_half_spread: int = 6
    bg_size: int = 15
    bg_refresh: int = 25
    equity_every: int = 20


@dataclass
class Account:
    name: str
    agent: MarketMaker
    gate: RiskGate
    cash: int = 0
    inv: int = 0
    orders: Dict[int, Optional[Order]] = field(default_factory=lambda: {BUY: None, SELL: None})
    fills: List[Tuple[int, int, int, int, str]] = field(default_factory=list)  # ts, side, px, qty, taker
    equity: List[float] = field(default_factory=list)
    msgs: int = 0
    rejects: int = 0
    latencies_ns: List[int] = field(default_factory=list)
    max_abs_inv: int = 0


def _poisson(rng: random.Random, lam: float) -> int:
    L, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= L:
            return k
        k += 1


class Simulation:
    def __init__(
        self,
        cfg: SimConfig,
        agents: List[MarketMaker],
        limits: RiskLimits = RiskLimits(),
        seed: int = 0,
    ) -> None:
        names = [a.name for a in agents]
        if len(set(names)) != len(names) or {"noise", "informed", "manip", "bg"} & set(names):
            raise ValueError("agent names must be unique and not reserved")
        self.cfg = cfg
        self.book = OrderBook()
        self.rng = random.Random(seed)
        self.order_rng = random.Random(seed * 7919 + 13)
        self.v = float(cfg.start_price)
        self.v_hist: List[float] = [self.v]
        self.t = 0
        self.accts: Dict[str, Account] = {a.name: Account(a.name, a, RiskGate(limits)) for a in agents}
        self.limits = limits
        self._tape: Tuple[Tuple[int, int, int], ...] = ()
        self._bg: Dict[int, Optional[Order]] = {BUY: None, SELL: None}
        self._manip_left = 0
        self._manip_dir = 1
        self._manip_reverse = 0
        self.total_volume = 0
        self.volume_by_taker: Dict[str, int] = {}
        self.ref_hist: List[float] = []

    # --------------------------------------------------------------- main loop
    def run(self) -> "Simulation":
        for _ in range(self.cfg.steps):
            self.step()
        for acct in self.accts.values():
            acct.equity.append(acct.cash + acct.inv * self.v)
        return self

    def step(self) -> None:
        cfg, t = self.cfg, self.t
        self._evolve_value()
        ref = self.v_hist[max(0, t - cfg.ref_lag)] + self.rng.gauss(0.0, cfg.ref_noise)
        self.ref_hist.append(ref)
        step_fills: List[Fill] = []
        if t % cfg.bg_refresh == 0:
            self._refresh_bg(step_fills)

        names = list(self.accts)
        self.order_rng.shuffle(names)  # no latency advantage for any agent
        for name in names:
            acct = self.accts[name]
            obs = self._observe(acct, ref)
            t0 = perf_counter_ns()
            raw = acct.agent.quote(obs)
            q = acct.gate.apply(raw, obs)
            acct.latencies_ns.append(perf_counter_ns() - t0)
            self._apply_side(acct, BUY, q.bid_px, q.bid_qty)
            self._apply_side(acct, SELL, q.ask_px, q.ask_qty)

        self._generate_flow(step_fills)
        self._tape = tuple((f.price, f.qty, f.taker_side) for f in step_fills)
        if t % cfg.equity_every == 0:
            for acct in self.accts.values():
                acct.equity.append(acct.cash + acct.inv * self.v)
        self.t += 1

    # ---------------------------------------------------------------- dynamics
    def _evolve_value(self) -> None:
        cfg = self.cfg
        self.v += self.rng.gauss(0.0, cfg.sigma)
        if self.rng.random() < cfg.jump_prob:
            self.v += self.rng.choice((-1, 1)) * self.rng.expovariate(1.0 / cfg.jump_size)
        self.v_hist.append(self.v)

    def _observe(self, acct: Account, ref: float) -> Observation:
        def view(o: Optional[Order]) -> Optional[Tuple[int, int]]:
            return (o.price, o.remaining) if o is not None and self.book.is_live(o.id) else None

        return Observation(
            ts=self.t,
            ref_price=ref,
            best_bid=self.book.best_bid(exclude=acct.name),
            best_ask=self.book.best_ask(exclude=acct.name),
            own_bid=view(acct.orders[BUY]),
            own_ask=view(acct.orders[SELL]),
            inventory=acct.inv,
            cash=acct.cash,
            tape=self._tape,
        )

    def _apply_side(self, acct: Account, side: int, px: Optional[int], qty: int) -> None:
        cur = acct.orders[side]
        if cur is not None and not self.book.is_live(cur.id):
            cur = acct.orders[side] = None
        if cur is not None:
            if qty > 0 and px == cur.price and qty == cur.remaining:
                return  # unchanged: keep queue priority
            self.book.cancel(cur.id)
            acct.msgs += 1
            acct.orders[side] = None
        if qty > 0 and px is not None:
            order, fills = self.book.add_limit(acct.name, side, px, qty, self.t, post_only=True)
            acct.msgs += 1
            if order is None:
                acct.rejects += 1
            acct.orders[side] = order
            assert not fills  # post-only can never trade on entry

    def _refresh_bg(self, step_fills: List[Fill]) -> None:
        cfg = self.cfg
        for side in (BUY, SELL):
            o = self._bg[side]
            if o is not None:
                self.book.cancel(o.id)
        centre = round(self.v)
        for side in (BUY, SELL):
            px = centre - cfg.bg_half_spread if side == BUY else centre + cfg.bg_half_spread
            order, fills = self.book.add_limit("bg", side, max(1, px), cfg.bg_size, self.t)
            self._bg[side] = order
            self._dispatch(fills, step_fills)

    def _generate_flow(self, step_fills: List[Fill]) -> None:
        cfg, rng = self.cfg, self.rng
        flow: List[Tuple[str, int, int]] = []
        for _ in range(_poisson(rng, cfg.noise_rate)):
            flow.append(("noise", rng.choice((BUY, SELL)), rng.randint(1, cfg.noise_max_size)))
        if rng.random() < cfg.informed_prob:
            flow.append(("informed", 0, cfg.informed_size))
        if self._manip_left == 0 and self._manip_reverse == 0 and rng.random() < cfg.manip_prob:
            self._manip_left, self._manip_dir = cfg.manip_len, rng.choice((BUY, SELL))
        if self._manip_left > 0:
            flow.append(("manip", self._manip_dir, cfg.manip_size))
            self._manip_left -= 1
            if self._manip_left == 0:
                self._manip_reverse = 1
        elif self._manip_reverse:
            flow.append(("manip", -self._manip_dir, cfg.manip_size * cfg.manip_len // 2))
            self._manip_reverse = 0
        rng.shuffle(flow)

        for kind, side, qty in flow:
            limit: Optional[int] = None
            if kind == "informed":
                ba, bb = self.book.best_ask(), self.book.best_bid()
                if ba is not None and self.v - ba >= cfg.informed_edge:
                    side, limit = BUY, math.floor(self.v - cfg.informed_edge)
                elif bb is not None and bb - self.v >= cfg.informed_edge:
                    side, limit = SELL, math.ceil(self.v + cfg.informed_edge)
                else:
                    continue
            self._dispatch(self.book.ioc(kind, side, qty, self.t, limit), step_fills)

    def _dispatch(self, fills: List[Fill], step_fills: List[Fill]) -> None:
        for f in fills:
            step_fills.append(f)
            self.total_volume += f.qty
            self.volume_by_taker[f.taker] = self.volume_by_taker.get(f.taker, 0) + f.qty
            acct = self.accts.get(f.maker)
            if acct is None:
                continue
            side = -f.taker_side
            acct.inv += side * f.qty
            acct.cash -= side * f.price * f.qty
            acct.max_abs_inv = max(acct.max_abs_inv, abs(acct.inv))
            acct.fills.append((f.ts, side, f.price, f.qty, f.taker))
            acct.agent.on_fill(side, f.price, f.qty, f.ts)
