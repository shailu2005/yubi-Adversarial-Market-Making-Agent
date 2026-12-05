"""Price-time priority limit order book with integer ticks.

Guarantees (verified in ``tests/test_orderbook.py``):
* a resting order can never be filled for more than its quantity (no double fills);
* strict price-then-time priority;
* the book is never crossed after any operation;
* self-trade prevention (cancel-resting) so an owner never trades with itself.
"""
from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

from .types import BUY, SELL, Fill, Order


class OrderBook:
    def __init__(self) -> None:
        self._bids: Dict[int, Deque[Order]] = {}
        self._asks: Dict[int, Deque[Order]] = {}
        self._bid_prices: List[int] = []  # ascending; best bid = last
        self._ask_prices: List[int] = []  # ascending; best ask = first
        self._orders: Dict[int, Order] = {}
        self._next_id = 1
        self.stp_cancels = 0

    # ------------------------------------------------------------------ queries
    def is_live(self, order_id: int) -> bool:
        return order_id in self._orders

    def best_bid(self, exclude: Optional[str] = None) -> Optional[int]:
        for px in reversed(self._bid_prices):
            if exclude is None or any(o.owner != exclude for o in self._bids[px]):
                return px
        return None

    def best_ask(self, exclude: Optional[str] = None) -> Optional[int]:
        for px in self._ask_prices:
            if exclude is None or any(o.owner != exclude for o in self._asks[px]):
                return px
        return None

    def depth(self, side: int, price: int) -> int:
        lvl = (self._bids if side == BUY else self._asks).get(price)
        return sum(o.remaining for o in lvl) if lvl else 0

    # ----------------------------------------------------------------- mutation
    def cancel(self, order_id: int) -> bool:
        order = self._orders.pop(order_id, None)
        if order is None:
            return False
        self._remove_from_level(order)
        return True

    def add_limit(
        self, owner: str, side: int, price: int, qty: int, ts: int, post_only: bool = False
    ) -> Tuple[Optional[Order], List[Fill]]:
        """Submit a limit order. Returns (resting order or None, fills).

        With ``post_only`` the order is rejected (None, []) if it would cross.
        """
        if qty <= 0 or price <= 0:
            raise ValueError("qty and price must be positive")
        if post_only and self._would_cross(side, price):
            return None, []
        fills, remaining = self._match(owner, side, qty, price, ts)
        order = None
        if remaining > 0:
            order = Order(self._next_id, owner, side, price, qty, remaining, ts)
            self._next_id += 1
            self._rest(order)
        return order, fills

    def ioc(
        self, owner: str, side: int, qty: int, ts: int, limit_price: Optional[int] = None
    ) -> List[Fill]:
        """Immediate-or-cancel order; ``limit_price=None`` is a pure market order."""
        if qty <= 0:
            return []
        fills, _ = self._match(owner, side, qty, limit_price, ts)
        return fills

    # ---------------------------------------------------------------- internals
    def _would_cross(self, side: int, price: int) -> bool:
        if side == BUY:
            return bool(self._ask_prices) and price >= self._ask_prices[0]
        return bool(self._bid_prices) and price <= self._bid_prices[-1]

    def _match(
        self, owner: str, side: int, qty: int, limit_price: Optional[int], ts: int
    ) -> Tuple[List[Fill], int]:
        fills: List[Fill] = []
        remaining = qty
        if side == BUY:
            levels, prices = self._asks, self._ask_prices
        else:
            levels, prices = self._bids, self._bid_prices
        while remaining > 0 and prices:
            px = prices[0] if side == BUY else prices[-1]
            if limit_price is not None and (
                (side == BUY and px > limit_price) or (side == SELL and px < limit_price)
            ):
                break
            level = levels[px]
            while level and remaining > 0:
                maker = level[0]
                if maker.owner == owner:  # self-trade prevention: cancel resting
                    level.popleft()
                    del self._orders[maker.id]
                    self.stp_cancels += 1
                    continue
                q = min(remaining, maker.remaining)
                maker.remaining -= q
                remaining -= q
                fills.append(Fill(ts, px, q, side, owner, maker.owner, maker.id))
                if maker.remaining == 0:
                    level.popleft()
                    del self._orders[maker.id]
            if not level:
                self._drop_level(side=-side, price=px)  # side of the *resting* book
        return fills, remaining

    def _rest(self, order: Order) -> None:
        levels, prices = (self._bids, self._bid_prices) if order.side == BUY else (self._asks, self._ask_prices)
        lvl = levels.get(order.price)
        if lvl is None:
            lvl = levels[order.price] = deque()
            insort(prices, order.price)
        lvl.append(order)
        self._orders[order.id] = order

    def _remove_from_level(self, order: Order) -> None:
        levels = self._bids if order.side == BUY else self._asks
        lvl = levels[order.price]
        lvl.remove(order)
        if not lvl:
            self._drop_level(order.side, order.price)

    def _drop_level(self, side: int, price: int) -> None:
        levels, prices = (self._bids, self._bid_prices) if side == BUY else (self._asks, self._ask_prices)
        del levels[price]
        del prices[bisect_left(prices, price)]

    # -------------------------------------------------------------- test helper
    def check_invariants(self) -> None:
        """Raise AssertionError if any structural invariant is violated."""
        assert self._bid_prices == sorted(self._bid_prices) and len(set(self._bid_prices)) == len(self._bid_prices)
        assert self._ask_prices == sorted(self._ask_prices) and len(set(self._ask_prices)) == len(self._ask_prices)
        assert set(self._bid_prices) == set(self._bids) and set(self._ask_prices) == set(self._asks)
        if self._bid_prices and self._ask_prices:
            assert self._bid_prices[-1] < self._ask_prices[0], "book is crossed"
        seen = 0
        for levels in (self._bids, self._asks):
            for px, lvl in levels.items():
                assert lvl, "empty level left behind"
                last_id = 0
                for o in lvl:
                    assert o.price == px and 0 < o.remaining <= o.qty
                    assert o.id > last_id, "time priority violated"
                    last_id = o.id
                    assert self._orders[o.id] is o
                    seen += 1
        assert seen == len(self._orders)
