"""Toxicity-aware inventory-skewed market maker (the submitted agent).

Formulation
-----------
Reservation price (Avellaneda-Stoikov style, linearised in inventory)::

    fair = ref + c_flow * clip(imbalance, -cap, cap)
    r    = fair - skew * inventory

Per-side half-spread (ticks)::

    half_side = base + k_vol * sigma_ewma + k_imb * max(0, |imb| - dead)   (attacked side only)
                     + k_mo  * max(0, m_min - markout_ewma[side])

where the *attacked side* is the one informed flow would hit (ask when buy-flow
dominates, bid when sell-flow dominates) and ``markout_ewma[side]`` is the
realised post-fill markout of OUR fills on that side, measured against the
public reference price ``horizon`` steps later. Widening a side by exactly its
observed markout shortfall restores the target expected edge m_min.

Size shrinks with inventory and with side toxicity; a side is pulled entirely
when its extra widening exceeds ``pull_ticks``. Hard limits are NOT enforced
here but in :class:`mm.risk.RiskGate`.

Everything is a function of observables only (tape, own fills, reference feed);
there is no scenario-specific logic, price-level constants or lookup tables.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Tuple

from ..types import Observation, Quote
from .base import MarketMaker


@dataclass(frozen=True)
class MMConfig:
    base_half: float = 2.0
    k_vol: float = 1.0
    sigma_alpha: float = 0.05
    sigma_init: float = 0.6
    skew: float = 0.05  # ticks of reservation-price shift per unit inventory
    base_size: int = 5
    max_inventory_hint: int = 40  # only used to scale size down near the cap
    # order-flow toxicity (tape imbalance)
    flow_decay: float = 0.85
    imb_eps: float = 4.0
    imb_dead: float = 0.2
    k_imb: float = 20.0
    c_flow: float = 4.0
    imb_cap: float = 0.8
    # realised markout feedback
    horizon: int = 12
    mo_alpha: float = 0.2
    mo_decay: float = 0.01
    m_min: float = 0.5
    k_mo: float = 0.5
    max_extra: float = 14.0
    pull_ticks: float = 99.0
    size_tox_k: float = 0.35


class ToxicityAwareMM(MarketMaker):
    def __init__(self, cfg: MMConfig = MMConfig(), name: str = "ToxAware") -> None:
        self.cfg = cfg
        self.name = name
        self.sigma = cfg.sigma_init
        self.flow = 0.0
        self.vol = 0.0
        self.mo: Dict[int, float] = {1: cfg.m_min, -1: cfg.m_min}
        self._prev_ref: float | None = None
        self._pending: Deque[Tuple[int, int, int]] = deque()  # (due_ts, side, price)

    # ------------------------------------------------------------------ events
    def on_fill(self, side: int, price: int, qty: int, ts: int) -> None:
        self._pending.append((ts + self.cfg.horizon, side, price))

    # ------------------------------------------------------------------- quote
    def quote(self, obs: Observation) -> Quote:
        c = self.cfg
        ref = obs.ref_price

        # 1) volatility of the reference feed
        if self._prev_ref is not None:
            self.sigma += c.sigma_alpha * (abs(ref - self._prev_ref) - self.sigma)
        self._prev_ref = ref

        # 2) order-flow imbalance from the public tape
        signed = absvol = 0
        for _px, qty, taker_side in obs.tape:
            signed += qty * taker_side
            absvol += qty
        self.flow = self.flow * c.flow_decay + signed
        self.vol = self.vol * c.flow_decay + absvol
        imb = self.flow / (self.vol + c.imb_eps)  # in (-1, 1)

        # 3) realised markout feedback on our own fills
        while self._pending and self._pending[0][0] <= obs.ts:
            _due, side, px = self._pending.popleft()
            m = side * (ref - px)
            self.mo[side] += c.mo_alpha * (m - self.mo[side])
        for s in (1, -1):  # forgive slowly when that side is not being filled
            self.mo[s] += c.mo_decay * (c.m_min - self.mo[s])

        # 4) reservation price and per-side spreads
        imb_c = max(-c.imb_cap, min(c.imb_cap, imb))
        fair = ref + c.c_flow * imb_c
        r = fair - c.skew * obs.inventory
        half = c.base_half + c.k_vol * self.sigma

        attack_bid = c.k_imb * max(0.0, -imb - c.imb_dead)  # sell-flow hits our bid
        attack_ask = c.k_imb * max(0.0, imb - c.imb_dead)  # buy-flow lifts our ask
        mo_bid = c.k_mo * max(0.0, c.m_min - self.mo[1])  # we BOUGHT on the bid
        mo_ask = c.k_mo * max(0.0, c.m_min - self.mo[-1])
        extra_bid = min(c.max_extra, attack_bid + mo_bid)
        extra_ask = min(c.max_extra, attack_ask + mo_ask)

        bid_px = math.floor(r - half - extra_bid)
        ask_px = math.ceil(r + half + extra_ask)

        # 5) sizes: inventory-aware, shrink with toxicity, pull when very toxic
        inv_ratio = obs.inventory / max(1, c.max_inventory_hint)
        bid_qty = c.base_size * (1.0 - max(0.0, inv_ratio)) / (1.0 + c.size_tox_k * extra_bid)
        ask_qty = c.base_size * (1.0 - max(0.0, -inv_ratio)) / (1.0 + c.size_tox_k * extra_ask)
        bq = 0 if extra_bid >= c.pull_ticks else max(1, round(bid_qty)) if bid_qty > 0.5 else 0
        aq = 0 if extra_ask >= c.pull_ticks else max(1, round(ask_qty)) if ask_qty > 0.5 else 0
        return Quote(bid_px, bq, ask_px, aq)
