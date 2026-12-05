"""Risk-gate invariants: inventory ceiling, no crossing, kill-switch, garbage-in safety."""
import random
import unittest

from mm.risk import RiskGate, RiskLimits
from mm.types import Observation, Quote


def obs(inv=0, cash=0, ref=100.0, bb=None, ba=None, ts=0):
    return Observation(ts=ts, ref_price=ref, best_bid=bb, best_ask=ba, own_bid=None, own_ask=None,
                       inventory=inv, cash=cash, tape=())


class TestGate(unittest.TestCase):
    def setUp(self):
        self.lim = RiskLimits(max_inventory=20, max_order_qty=8, max_drawdown=100.0)

    def test_inventory_ceiling_clamps_sizes(self):
        g = RiskGate(self.lim)
        q = g.apply(Quote(99, 50, 101, 50), obs(inv=15))
        self.assertEqual(q.bid_qty, 5)  # 20 - 15
        self.assertEqual(q.ask_qty, 8)  # per-order cap
        q = g.apply(Quote(99, 50, 101, 50), obs(inv=20))
        self.assertEqual(q.bid_qty, 0)
        self.assertIsNone(q.bid_px)
        q = g.apply(Quote(99, 50, 101, 50), obs(inv=-20))
        self.assertEqual(q.ask_qty, 0)

    def test_never_crosses_market_or_self(self):
        g = RiskGate(self.lim)
        q = g.apply(Quote(105, 3, 95, 3), obs(bb=99, ba=101))
        self.assertLess(q.bid_px, 101)
        self.assertGreater(q.ask_px, 99)
        self.assertLess(q.bid_px, q.ask_px)

    def test_kill_switch_latches_reduce_only(self):
        g = RiskGate(self.lim)
        g.apply(Quote(99, 3, 101, 3), obs(inv=10, cash=0, ref=100.0, ts=1))
        q = g.apply(Quote(99, 3, 101, 3), obs(inv=10, cash=0, ref=80.0, ts=2))  # equity -200 < -100
        self.assertTrue(g.halted)
        self.assertEqual(g.halt_ts, 2)
        self.assertEqual(q.bid_qty, 0)  # long -> can only sell
        self.assertGreater(q.ask_qty, 0)
        q = g.apply(Quote(99, 3, 101, 3), obs(inv=10, cash=0, ref=200.0, ts=3))  # recovery does not un-latch
        self.assertTrue(g.halted)
        self.assertEqual(q.bid_qty, 0)
        q = g.apply(Quote(99, 3, 101, 3), obs(inv=0, ts=4))
        self.assertEqual((q.bid_qty, q.ask_qty), (0, 0))  # flat and halted -> no quotes

    def test_garbage_input_is_sanitised(self):
        g = RiskGate(self.lim)
        rng = random.Random(0)
        for i in range(2000):
            inv = rng.randint(-20, 20)
            bb = rng.choice([None, rng.randint(90, 110)])
            ba = rng.choice([None, (bb or 100) + rng.randint(1, 5)])
            q = Quote(rng.choice([None, rng.randint(-5, 200)]), rng.choice([-3, 0, 4, 10**6, 2.7]),
                      rng.choice([None, rng.randint(-5, 200)]), rng.choice([-3, 0, 4, 10**6, 2.7]))
            out = g.apply(q, obs(inv=inv, bb=bb, ba=ba, ts=i))
            self.assertLessEqual(inv + out.bid_qty, self.lim.max_inventory)
            self.assertGreaterEqual(inv - out.ask_qty, -self.lim.max_inventory)
            self.assertLessEqual(max(out.bid_qty, out.ask_qty), self.lim.max_order_qty)
            if out.bid_qty and out.ask_qty:
                self.assertLess(out.bid_px, out.ask_px)
            if out.bid_qty and ba is not None:
                self.assertLess(out.bid_px, ba)
            if out.ask_qty and bb is not None:
                self.assertGreater(out.ask_px, bb)
            self.assertEqual(out.bid_qty == 0, out.bid_px is None)
            self.assertEqual(out.ask_qty == 0, out.ask_px is None)
