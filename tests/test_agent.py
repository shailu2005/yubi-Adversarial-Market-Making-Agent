"""Behavioural unit tests of the toxicity-aware agent."""
import unittest

from mm.agents import MMConfig, ToxicityAwareMM
from mm.types import Observation


def obs(ts=0, ref=1000.0, inv=0, tape=()):
    return Observation(ts=ts, ref_price=ref, best_bid=None, best_ask=None, own_bid=None, own_ask=None,
                       inventory=inv, cash=0, tape=tuple(tape))


def warm(agent, n=30, ref=1000.0):
    q = None
    for t in range(n):
        q = agent.quote(obs(t, ref))
    return q


class TestAgent(unittest.TestCase):
    def test_quotes_straddle_reference(self):
        q = warm(ToxicityAwareMM())
        self.assertLess(q.bid_px, 1000)
        self.assertGreater(q.ask_px, 1000)
        self.assertGreater(q.bid_qty, 0)
        self.assertGreater(q.ask_qty, 0)

    def test_buy_flow_widens_ask_more_than_bid(self):
        base = warm(ToxicityAwareMM())
        a = ToxicityAwareMM()
        warm(a, 20)
        for t in range(20, 26):
            q = a.quote(obs(t, tape=[(1001, 5, +1)]))  # persistent one-sided buying
        self.assertGreater(q.ask_px - 1000, base.ask_px - 1000)  # ask pushed away
        self.assertGreater(q.ask_px - q.bid_px, base.ask_px - base.bid_px)  # spread widened
        self.assertLessEqual(q.ask_qty, base.ask_qty)

    def test_sell_flow_is_mirror_image(self):
        a, b = ToxicityAwareMM(), ToxicityAwareMM()
        warm(a, 20), warm(b, 20)
        for t in range(20, 26):
            qa = a.quote(obs(t, tape=[(999, 5, +1)]))
            qb = b.quote(obs(t, tape=[(999, 5, -1)]))
        self.assertEqual(1000 - qb.bid_px, qa.ask_px - 1000 + 0)  # symmetric around ref (integer ticks)

    def test_balanced_flow_does_not_trigger_widening(self):
        base = warm(ToxicityAwareMM())
        a = ToxicityAwareMM()
        warm(a, 20)
        for t in range(20, 40):
            q = a.quote(obs(t, tape=[(1000, 3, +1), (1000, 3, -1)]))
        self.assertEqual((q.bid_px, q.ask_px), (base.bid_px, base.ask_px))

    def test_negative_markout_widens_that_side(self):
        a = ToxicityAwareMM()
        warm(a, 10)
        for i in range(8):  # we keep BUYING at 1000 while the reference falls -> bid is toxic
            a.on_fill(+1, 1000, 3, 10 + i)
        q0 = warm(ToxicityAwareMM(), 10)
        q = None
        for t in range(10, 60):
            q = a.quote(obs(t, ref=995.0))
        self.assertLess(q.bid_px, 995 - 2)  # bid placed well below the new reference

    def test_inventory_skews_both_quotes_down_when_long(self):
        flat = ToxicityAwareMM(MMConfig(skew=0.3))
        long = ToxicityAwareMM(MMConfig(skew=0.3))
        for t in range(30):
            qf = flat.quote(obs(t, inv=0))
            ql = long.quote(obs(t, inv=30))
        self.assertLessEqual(ql.bid_px, qf.bid_px)
        self.assertLessEqual(ql.ask_px, qf.ask_px)
        self.assertLess(ql.bid_qty, qf.bid_qty)  # buys less when long

    def test_translation_invariance_no_hardcoded_levels(self):
        a, b = ToxicityAwareMM(), ToxicityAwareMM()
        for t in range(50):
            tape = [(1000, 2 + t % 3, 1 if t % 4 else -1)]
            qa = a.quote(obs(t, ref=1000.0 + 0.1 * t, tape=tape))
            qb = b.quote(obs(t, ref=7000.0 + 0.1 * t, tape=tape))
            self.assertEqual(qb.bid_px - qa.bid_px, 6000)
            self.assertEqual(qb.ask_px - qa.ask_px, 6000)
            self.assertEqual((qa.bid_qty, qa.ask_qty), (qb.bid_qty, qb.ask_qty))
