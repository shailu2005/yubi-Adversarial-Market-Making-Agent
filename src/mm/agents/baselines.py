"""Simple rival strategies used as benchmark opponents."""
from __future__ import annotations

import math

from ..types import Observation, Quote
from .base import MarketMaker


class FixedSpreadMM(MarketMaker):
    """Quotes ``ref +/- half_spread`` with constant size. No skew, no toxicity logic."""

    def __init__(self, name: str, half_spread: float, size: int) -> None:
        self.name = name
        self.half = half_spread
        self.size = size

    def quote(self, obs: Observation) -> Quote:
        ref = obs.ref_price
        return Quote(
            bid_px=math.floor(ref - self.half), bid_qty=self.size,
            ask_px=math.ceil(ref + self.half), ask_qty=self.size,
        )
