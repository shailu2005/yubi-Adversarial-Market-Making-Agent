"""Core data types shared across the package.

Conventions
-----------
* Prices are integer ticks (no floating point in the matching engine).
* Quantities are integer units.
* ``side``: +1 = BUY, -1 = SELL.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

BUY = 1
SELL = -1


@dataclass(slots=True, eq=False)
class Order:
    id: int
    owner: str
    side: int
    price: int
    qty: int
    remaining: int
    ts: int


@dataclass(frozen=True, slots=True)
class Fill:
    ts: int
    price: int
    qty: int
    taker_side: int
    taker: str
    maker: str
    maker_order_id: int


@dataclass(frozen=True, slots=True)
class Quote:
    """Desired two-sided resting quote. ``qty == 0`` (or ``px is None``) means no quote on that side."""

    bid_px: Optional[int] = None
    bid_qty: int = 0
    ask_px: Optional[int] = None
    ask_qty: int = 0


@dataclass(frozen=True, slots=True)
class Observation:
    """Everything an agent may see. The latent fair value is deliberately NOT exposed."""

    ts: int
    ref_price: float  # public, lagged + noisy reference feed (e.g. benchmark / other venue)
    best_bid: Optional[int]  # best bid in the book EXCLUDING the agent's own orders
    best_ask: Optional[int]
    own_bid: Optional[Tuple[int, int]]  # (price, remaining) of the agent's resting bid
    own_ask: Optional[Tuple[int, int]]
    inventory: int
    cash: int
    tape: Tuple[Tuple[int, int, int], ...]  # (price, qty, taker_side) of all trades last step
