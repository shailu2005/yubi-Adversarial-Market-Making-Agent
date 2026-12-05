# Yubi Engineering Campus Challenge — Problem 3: Adversarial Market-Making Agent

A market-making agent that quotes profitably while staying resilient to **adverse selection** and
**toxic order flow**, together with the matching engine, adversarial market simulator, hard risk
gate, tournament harness and test-suite needed to prove it.

## Run (one command, ~15 seconds)

```bash
make run                                   # local, Python 3.11+, no dependencies to install
# or, in the pinned container:
docker build -t yubi-mm . && docker run --rm yubi-mm
```

Other commands:

```bash
make test                                  # 31 unit / edge-case / invariant tests (~3 s)
make quick                                 # reduced benchmark (~5 s)
PYTHONPATH=src python -m mm tournament --scenario adversarial --seed 1
PYTHONPATH=src python -m mm tournament --agent my_pkg.my_mod:MyAgent   # add YOUR agent to the book
```

Output: a Markdown results table on stdout and `results/benchmark.json`
(a reference copy of one run is committed in `results/`).

## Architecture / execution flow

```
              ┌──────────────────────────── Simulation.step() ─────────────────────────────┐
latent fair   │ 1 evolve v (diffusion + jumps)      4 informed / noise / manipulator flow  │
value v ───►  │ 2 publish lagged+noisy ref price    5 fills -> ledgers -> agent.on_fill()  │
              │ 3 each agent (random order):        6 tape -> next step's Observation      │
              │     Observation ─► Agent.quote() ─► RiskGate.apply() ─► OrderBook (post-only)
              └─────────────────────────────────────────────────────────────────────────────┘
```

| module | role |
|---|---|
| `src/mm/orderbook.py` | price-time-priority limit order book, integer ticks, post-only, IOC, self-trade prevention |
| `src/mm/sim.py` | simulator: latent value, stale reference feed, noise / informed / manipulator flow, background LP |
| `src/mm/agents/toxaware.py` | **the submitted agent** (inventory-skewed quoting + toxicity defences) |
| `src/mm/agents/baselines.py` | rival `FixedSpreadMM` (also used as ablation opponents) |
| `src/mm/risk.py` | `RiskGate`: inventory ceiling, no-cross, size caps, latching drawdown kill-switch |
| `src/mm/scenarios.py` | 5 named stress regimes + random out-of-sample regime generator |
| `src/mm/benchmark.py`, `metrics.py` | tournament, PnL / Sharpe / drawdown / markout / latency, matching-engine throughput |
| `src/mm/tune.py` | coordinate-descent tuner (dev seeds only) |

### Writing a competing agent

Implement `mm.agents.base.MarketMaker` (`quote(obs) -> Quote`, optional `on_fill`). It sees only the
public tape, the reference price, its own inventory and the book *excluding itself* — never the
latent value. The `RiskGate` protects every agent identically.

## Repository layout

```
README.md  SUBMISSION.md  Dockerfile  Makefile  requirements.txt  pyproject.toml
src/mm/…        tests/…        results/…        .github/workflows/ci.yml
```

## Honest limitations

The market is a *simulation*; numbers show relative behaviour under stated assumptions, not live
PnL. In benign markets a tighter quoter wins the queue (see `calm` in `results/benchmark.md`) —
the agent deliberately trades some of that away for survival under toxic flow. See `SUBMISSION.md`.
