"""Named stress scenarios plus a random-scenario generator for out-of-sample testing."""
from __future__ import annotations

import random
from typing import Dict

from .sim import SimConfig

SCENARIOS: Dict[str, SimConfig] = {
    # benign: little information, tight spreads should win
    "calm": SimConfig(sigma=0.4, jump_prob=0.0005, informed_prob=0.15, informed_edge=2.0),
    # high diffusion, rare jumps
    "volatile": SimConfig(sigma=1.2, jump_prob=0.002, informed_prob=0.25, informed_edge=1.5),
    # frequent news jumps and a feed that lags them badly
    "toxic": SimConfig(sigma=0.5, jump_prob=0.008, jump_size=14.0, ref_lag=12, informed_prob=0.7,
                       informed_size=6, informed_edge=1.0),
    # very frequent, large jumps
    "jumpy": SimConfig(sigma=0.6, jump_prob=0.015, jump_size=16.0, ref_lag=10, informed_prob=0.6,
                       informed_size=5, informed_edge=1.0),
    # toxic flow + momentum-ignition manipulator that targets flow-chasing agents
    "adversarial": SimConfig(sigma=0.6, jump_prob=0.008, jump_size=14.0, ref_lag=12, informed_prob=0.7,
                             informed_size=6, informed_edge=1.0, manip_prob=0.012, manip_len=6, manip_size=3),
}


def random_scenario(seed: int, steps: int = 4000) -> SimConfig:
    """Draw an unseen market regime from wide parameter ranges (out-of-sample test)."""
    r = random.Random(seed)
    return SimConfig(
        steps=steps,
        start_price=r.randint(500, 50_000),
        sigma=r.uniform(0.3, 1.4),
        jump_prob=r.uniform(0.0, 0.012),
        jump_size=r.uniform(6.0, 18.0),
        ref_lag=r.randint(4, 14),
        ref_noise=r.uniform(0.1, 0.6),
        noise_rate=r.uniform(0.5, 1.5),
        informed_prob=r.uniform(0.05, 0.7),
        informed_edge=r.uniform(0.5, 2.5),
        manip_prob=r.choice([0.0, 0.0, 0.005, 0.015]),
        bg_half_spread=r.randint(4, 9),
    )
