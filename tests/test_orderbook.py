"""Matching-engine invariants: no double fills, price-time priority, never crossed, STP."""
import random
import unittest

from mm.orderbook import OrderBook
from mm.types import BUY, SELL


class TestPriority(unittest.TestCase):
    def test_price_then_time_priority(self):
        b = OrderBook()
        o1, _ = b.add_limit("a", SELL, 101, 5, 0)
        o2, _ = b.add_limit("b", SELL, 100, 5, 1)
        o3, _ = b.add_limit("c", SELL, 100, 5, 2)
        fills = b.ioc("t", BUY, 12, 3)
        self.assertEqual([(f.maker, f.price, f.qty) for f in fills], [("b", 100, 5), ("c", 100, 5), ("a", 101, 2)])
        b.check_invariants()

    def test_partial_fill_leaves_remainder_at_front(self):
        b = OrderBook()
        o, _ = b.add_limit("a", BUY, 100, 10, 0)
        b.ioc("t", SELL, 4, 1)
        self.assertEqual(o.remaining, 6)
        self.assertEqual(b.depth(BUY, 100), 6)

    def test_limit_price_respected_by_ioc(self):
        b = OrderBook()
        b.add_limit("a", SELL, 105, 5, 0)
        self.assertEqual(b.ioc("t", BUY, 5, 1, limit_price=104), [])
        self.assertEqual(len(b.ioc("t", BUY, 5, 2, limit_price=105)), 1)

    def test_post_only_rejects_crossing(self):
        b = OrderBook()
        b.add_limit("a", SELL, 100, 5, 0)
        o, fills = b.add_limit("m", BUY, 100, 5, 1, post_only=True)
        self.assertIsNone(o)
        self.assertEqual(fills, [])
        o, _ = b.add_limit("m", BUY, 99, 5, 1, post_only=True)
        self.assertIsNotNone(o)

    def test_self_trade_prevention_cancels_resting(self):
        b = OrderBook()
        b.add_limit("m", SELL, 100, 5, 0)
        b.add_limit("x", SELL, 101, 5, 1)
        fills = b.ioc("m", BUY, 5, 2)
        self.assertTrue(all(f.maker != "m" for f in fills))
        self.assertEqual(b.stp_cancels, 1)

    def test_cancel_semantics(self):
        b = OrderBook()
        o, _ = b.add_limit("a", BUY, 100, 5, 0)
        self.assertTrue(b.cancel(o.id))
        self.assertFalse(b.cancel(o.id))  # double cancel is a no-op
        self.assertIsNone(b.best_bid())
        o2, _ = b.add_limit("a", BUY, 100, 5, 1)
        b.ioc("t", SELL, 5, 2)
        self.assertFalse(b.cancel(o2.id))  # filled orders cannot be cancelled
        b.check_invariants()

    def test_best_excluding_owner(self):
        b = OrderBook()
        b.add_limit("m", BUY, 101, 5, 0)
        b.add_limit("x", BUY, 100, 5, 1)
        self.assertEqual(b.best_bid(), 101)
        self.assertEqual(b.best_bid(exclude="m"), 100)

    def test_invalid_orders_rejected(self):
        b = OrderBook()
        with self.assertRaises(ValueError):
            b.add_limit("a", BUY, 100, 0, 0)
        with self.assertRaises(ValueError):
            b.add_limit("a", BUY, 0, 5, 0)


class TestFuzzInvariants(unittest.TestCase):
    def test_no_double_fill_and_conservation_under_fuzz(self):
        for seed in range(5):
            rng = random.Random(seed)
            b = OrderBook()
            qty_of, filled_of, live = {}, {}, []
            taker_total = maker_total = 0
            for i in range(4000):
                r = rng.random()
                if r < 0.45:
                    side = rng.choice((BUY, SELL))
                    px = 1000 + rng.randint(-15, 15)
                    q = rng.randint(1, 9)
                    o, fills = b.add_limit(f"o{rng.randint(0, 3)}", side, px, q, i, post_only=rng.random() < 0.5)
                    for f in fills:
                        filled_of[f.maker_order_id] = filled_of.get(f.maker_order_id, 0) + f.qty
                        taker_total += f.qty
                    if o:
                        qty_of[o.id] = o.remaining  # quantity at rest (entry fills were taken as taker)
                        live.append(o)
                elif r < 0.7 and live:
                    b.cancel(live.pop(rng.randrange(len(live))).id)
                else:
                    q = rng.randint(1, 15)
                    lim = rng.choice([None, 1000 + rng.randint(-10, 10)])
                    for f in b.ioc(f"t{rng.randint(0, 2)}", rng.choice((BUY, SELL)), q, i, lim):
                        filled_of[f.maker_order_id] = filled_of.get(f.maker_order_id, 0) + f.qty
                        taker_total += f.qty
                        self.assertGreater(f.qty, 0)
                if i % 50 == 0:
                    b.check_invariants()
            b.check_invariants()
            for oid, f in filled_of.items():
                if oid in qty_of:
                    self.assertLessEqual(f, qty_of[oid], "order filled for more than its size")
            for o in live:
                if b.is_live(o.id):
                    self.assertEqual(o.remaining, qty_of[o.id] - filled_of.get(o.id, 0))
