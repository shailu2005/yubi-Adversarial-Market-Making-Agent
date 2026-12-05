"""Pre-trade risk gate that sits between any strategy and the exchange.

The gate is the single place where hard guarantees are enforced, independent of
how clever (or buggy) the strategy is:

I1  |inventory| <= max_inventory at all times. Because every resting order is
    sized so that inventory + resting_buy_qty <= max_inventory (and symmetric
    for sells), even a complete fill of all resting orders cannot breach it.
I2  quotes never cross the market (post-only compatible) and never self-cross.
I3  per-order size <= max_order_qty; all values are sanitized ints.
I4  drawdown kill-switch: once equity falls ``max_drawdown`` below its peak the
    gate latches into reduce-only mode (never adds to |inventory| again).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .types import Observation, Quote


@dataclass(frozen=True)
class RiskLimits:
    max_inventory: int = 40
    max_order_qty: int = 10
    max_drawdown: float = 1500.0  # in tick*units, measured on the public reference price


class RiskGate:
    def __init__(self, limits: RiskLimits) -> None:
        self.limits = limits
        self.peak = 0.0
        self.halted = False
        self.halt_ts: Optional[int] = None

    def apply(self, q: Quote, obs: Observation) -> Quote:
        lim = self.limits
        inv = obs.inventory

        # --- I4: drawdown kill-switch (latching)
        equity = obs.cash + inv * obs.ref_price
        if equity > self.peak:
            self.peak = equity
        if not self.halted and self.peak - equity > lim.max_drawdown:
            self.halted = True
            self.halt_ts = obs.ts

        # --- I1 / I3: sanitize and clamp sizes
        bid_qty = _as_int(q.bid_qty) if q.bid_px is not None else 0
        ask_qty = _as_int(q.ask_qty) if q.ask_px is not None else 0
        bid_qty = max(0, min(bid_qty, lim.max_order_qty, lim.max_inventory - inv))
        ask_qty = max(0, min(ask_qty, lim.max_order_qty, lim.max_inventory + inv))
        if self.halted:  # reduce-only
            bid_qty = min(bid_qty, max(0, -inv))
            ask_qty = min(ask_qty, max(0, inv))

        bid_px = int(q.bid_px) if bid_qty > 0 else None
        ask_px = int(q.ask_px) if ask_qty > 0 else None

        # --- I2: never cross the market or ourselves
        if bid_px is not None and obs.best_ask is not None:
            bid_px = min(bid_px, obs.best_ask - 1)
        if ask_px is not None:
            if obs.best_bid is not None:
                ask_px = max(ask_px, obs.best_bid + 1)
            if bid_px is not None:
                ask_px = max(ask_px, bid_px + 1)
        if bid_px is not None and bid_px < 1:
            bid_px, bid_qty = None, 0
        if ask_px is not None and ask_px < 2:
            ask_px, ask_qty = None, 0
        return Quote(bid_px, bid_qty if bid_px is not None else 0, ask_px, ask_qty if ask_px is not None else 0)


def _as_int(x) -> int:
    try:
        return int(x)
    except (TypeError, ValueError, OverflowError):
        return 0
