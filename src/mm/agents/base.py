"""Agent interface. Any competing submission only needs to implement these two methods."""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..types import Observation, Quote


class MarketMaker(ABC):
    name: str = "agent"

    @abstractmethod
    def quote(self, obs: Observation) -> Quote:
        """Return the desired two-sided resting quote for this step."""

    def on_fill(self, side: int, price: int, qty: int, ts: int) -> None:  # noqa: B027
        """Called when one of this agent's resting orders trades (side=+1: we bought)."""
