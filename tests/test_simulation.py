"""End-to-end invariants of the simulator + risk gate under adversarial regimes."""
import dataclasses
import unittest

from mm.agents import FixedSpreadMM, ToxicityAwareMM
from mm.benchmark import default_lineup, run_episode
from mm.risk import RiskLimits
from mm.scenarios import SCENARIOS, random_scenario
from mm.sim import SimConfig, Simulation

QUICK = dict(steps=1500)


def strip_latency(res):
    return {n: {k: v for k, v in m.items() if not k.startswith("lat_")} for n, m in res.items()}


class TestInvariants(unittest.TestCase):
    def test_inventory_never_breaches_limit_in_any_scenario(self):
        lim = RiskLimits(max_inventory=25, max_order_qty=10)
        for name, cfg in SCENARIOS.items():
            cfg = dataclasses.replace(cfg, **QUICK)
            for seed in (1, 2):
                sim = Simulation(cfg, [f() for f in default_lineup()], lim, seed).run()
                for a in sim.accts.values():
                    self.assertLessEqual(a.max_abs_inv, lim.max_inventory, f"{a.name}/{name}/{seed}")

    def test_inventory_never_breaches_limit_random_regimes(self):
        lim = RiskLimits(max_inventory=30)
        for seed in range(10):
            cfg = random_scenario(900 + seed, steps=1200)
            sim = Simulation(cfg, [f() for f in default_lineup()], lim, seed).run()
            for a in sim.accts.values():
                self.assertLessEqual(a.max_abs_inv, lim.max_inventory)
            sim.book.check_invariants()

    def test_ledger_consistency(self):
        cfg = dataclasses.replace(SCENARIOS["adversarial"], **QUICK)
        sim = Simulation(cfg, [f() for f in default_lineup()], seed=7).run()
        total_agent_volume = 0
        for a in sim.accts.values():
            self.assertEqual(a.inv, sum(f[1] * f[3] for f in a.fills))
            self.assertEqual(a.cash, -sum(f[1] * f[2] * f[3] for f in a.fills))
            total_agent_volume += sum(f[3] for f in a.fills)
        self.assertLessEqual(total_agent_volume, sim.total_volume)  # rest traded vs the background LP

    def test_no_resting_order_exceeds_gated_size(self):
        cfg = dataclasses.replace(SCENARIOS["toxic"], steps=600)
        lim = RiskLimits(max_inventory=12, max_order_qty=4)
        sim = Simulation(cfg, [ToxicityAwareMM()], lim, 3)
        for _ in range(600):
            sim.step()
            a = sim.accts["ToxAware"]
            for side, o in a.orders.items():
                if o is None or not sim.book.is_live(o.id):
                    continue
                self.assertLessEqual(o.remaining, lim.max_order_qty)
                if side == 1:  # a full fill of the resting bid must not breach the ceiling
                    self.assertLessEqual(a.inv + o.remaining, lim.max_inventory)
                else:
                    self.assertGreaterEqual(a.inv - o.remaining, -lim.max_inventory)

    def test_kill_switch_never_adds_exposure_after_halt(self):
        cfg = dataclasses.replace(SCENARIOS["toxic"], steps=2500)
        lim = RiskLimits(max_inventory=40, max_drawdown=40.0)  # absurdly tight -> must trip
        sim = Simulation(cfg, [FixedSpreadMM("Fixed-2", 2.0, 5), FixedSpreadMM("Tight-1", 1.0, 5)], lim, 5).run()
        tripped = 0
        for a in sim.accts.values():
            if not a.gate.halted:
                continue
            tripped += 1
            inv = 0
            for ts, side, px, qty, _ in a.fills:
                if ts > a.gate.halt_ts:
                    self.assertLessEqual(abs(inv + side * qty), abs(inv), "added exposure after halt")
                inv += side * qty
        self.assertGreaterEqual(tripped, 1, "test scenario failed to trigger the kill-switch")

    def test_determinism(self):
        cfg = dataclasses.replace(SCENARIOS["adversarial"], **QUICK)
        _, r1 = run_episode(cfg, 11, default_lineup())
        _, r2 = run_episode(cfg, 11, default_lineup())
        self.assertEqual(strip_latency(r1), strip_latency(r2))
        _, r3 = run_episode(cfg, 12, default_lineup())
        self.assertNotEqual(strip_latency(r1), strip_latency(r3))

    def test_price_level_translation_invariance(self):
        """Same economics at a different absolute price level -> identical results (no hard-coded levels)."""
        base = dataclasses.replace(SCENARIOS["toxic"], steps=1200)
        shifted = dataclasses.replace(base, start_price=base.start_price + 8192)
        _, a = run_episode(base, 4, default_lineup())
        _, b = run_episode(shifted, 4, default_lineup())
        for n in a:
            self.assertEqual(a[n]["fills"], b[n]["fills"], n)
            self.assertAlmostEqual(a[n]["pnl"], b[n]["pnl"], places=4)

    def test_decision_latency_bound(self):
        cfg = dataclasses.replace(SCENARIOS["adversarial"], steps=1500)
        _, res = run_episode(cfg, 2, default_lineup())
        self.assertLess(res["ToxAware"]["lat_p99_us"], 10_000.0)  # < 10 ms p99 (typically ~20 us)

    def test_reserved_and_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            Simulation(SimConfig(), [FixedSpreadMM("noise", 1, 1)])
        with self.assertRaises(ValueError):
            Simulation(SimConfig(), [FixedSpreadMM("a", 1, 1), FixedSpreadMM("a", 2, 1)])


class TestAdversarialBehaviour(unittest.TestCase):
    def test_toxaware_beats_naive_quoters_under_toxic_flow(self):
        wins = 0
        for seed in (31, 32, 33):
            cfg = dataclasses.replace(SCENARIOS["toxic"], steps=3000)
            _, res = run_episode(cfg, seed, default_lineup())
            wins += res["ToxAware"]["pnl"] > max(res["Fixed-2"]["pnl"], res["Tight-1"]["pnl"])
        self.assertGreaterEqual(wins, 2)

    def test_lower_informed_fill_share_than_naive(self):
        cfg = dataclasses.replace(SCENARIOS["adversarial"], steps=3000)
        _, res = run_episode(cfg, 41, default_lineup())
        self.assertLess(res["ToxAware"]["informed_share"], res["Fixed-2"]["informed_share"])


if __name__ == "__main__":
    unittest.main()
