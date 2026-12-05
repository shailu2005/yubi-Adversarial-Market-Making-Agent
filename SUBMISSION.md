# Problem 3 – Adversarial Market-Making Agent

Candidate Name:[Venkata Sai Shailendra Raju Gundarapu]
Institution & Roll Identifier:[VIT | 23BCE1009]
GitHub Repository Link:[https://github.com/shailu2005/yubi-Adversarial-Market-Making-Agent]
Target Commit Hash:[cbc3cad080f2ee250c2e9824d0aa7404635e36e5]

## 1. Problem Definition
Quote two-sided liquidity so spread capture exceeds losses to **informed traders** (who know value before quotes update) and **manipulators** (who fake order flow), while never breaching risk limits. Naive quoting fails because fills are *conditional on being wrong*.

## 2. Solution Approach with Use-Case
1. Agent sees public data only: tape, lagged reference price, own inventory, book excluding itself.
2. It tracks volatility, order-flow imbalance and realised markouts of its own fills.
3. It posts a skewed, per-side-widened quote; the **RiskGate** clamps it; fills update state.

*Trade-offs:* wider spreads under toxicity lose queue priority in benign markets (a tight quoter wins `calm`) — accepted for survival. Hard limits live in a separate gate, so a buggy strategy still cannot breach them. Signals use executed trades and markouts, not displayed depth, so spoofing cannot steer it.

## 3. User Interface Design
Headless agent; CLI (`make run`) emits Markdown tables and `results/benchmark.json`.

## 4. System Architecture & Technical Approach
**Model.** Latent value *v* = diffusion + Poisson jumps. Agents see *ref = v(t−lag)+noise*, stale after jumps. Informed traders hit quotes mispriced by ≥ edge; a manipulator sends six uninformed one-sided orders then reverses; a slow background LP supplies depth.

**Quoting (linearised Avellaneda–Stoikov):**
`fair = ref + c·clip(imb)`; `r = fair − skew·inventory`;
`half_side = base + k_vol·σ + k_imb·max(0,|imb|−dead)` (attacked side) `+ k_mo·max(0, m_min − markout_side)`.
*imb* = decayed signed tape volume / decayed volume. Widening a side by its realised markout shortfall restores target edge *m_min*. Size shrinks with inventory and toxicity.

**Choices.** Integer-tick price-time book (bisect-sorted prices, deque levels); O(1) EWMA state gives constant-time decisions; standard library only (no dependency drift). Parameters tuned on dev seeds 100–105 only.

## 5. Invariants, Concurrency & Edge Conditions
- **I1** |inventory| ≤ limit always: each resting order is sized so a full fill cannot breach it (tested in all scenarios, 10 random regimes, fuzzed garbage quotes).
- **I2** Quotes never cross market or self; engine has self-trade prevention.
- **I3** No order fills beyond its size; book never crossed; strict price-time priority (fuzz, 5 seeds × 4,000 ops).
- **I4** Drawdown kill-switch latches reduce-only; test proves no exposure added after halt.
- **I5** Deterministic per seed; **price-level translation invariance** (start price +8192 gives identical results) shows no hard-coded levels.
- **I6** Decision latency p99 < 10 ms asserted (measured ≈ 22 µs).

Edge cases tested: stale-feed jumps, momentum ignition plus reversal, one-sided bursts, balanced flow (must *not* widen), negative-markout feedback, empty book, malformed quotes. Agent order is randomised per step.

## 6. Empirical Benchmarks & Performance Metrics
**Setup:** 4 agents on one shared book: ToxAware, AS-Plain (ablation without toxicity logic), Fixed-2, Tight-1. 4,000 steps/episode, 8 held-out seeds per scenario, limit 40 units, start 10,000 ticks. PnL in tick·units marked to true value; Sharpe per 20-step period.

| Scenario | ToxAware PnL ± se | Sharpe | Best rival PnL | Informed-fill %: Tox / Fixed-2 |
|---|---:|---:|---:|---:|
| calm | 1,066 ± 167 | 0.32 | **7,800 (Tight-1)** | 0.3 / 0.2 |
| volatile | 2,074 ± 777 | 0.18 | 2,003 | 10 / 18 |
| toxic | 6,116 ± 1,314 | 0.46 | −967 | 13 / 37 |
| jumpy | 4,162 ± 1,507 | 0.15 | −1,464 | 16 / 32 |
| adversarial | 7,241 ± 1,683 | 0.44 | −993 | 25 / 49 |

**Out-of-sample** (16 random unseen regimes): ToxAware profitable in **100%** (rivals 44–69%), mean PnL 4,463 vs best rival 1,895, mean rank 1.56/4. Max |inventory| ≤ 33. AS-Plain loses under toxic flow, so gains come from the toxicity logic, not skew alone. Matching ≈ 390k ops/s; benchmark 12 s on 1 vCPU.

## 7. Trade-Off Analysis & Scalability Limits
*Trade-offs:* calm-market capture vs protection; signal responsiveness vs false positives; Python clarity vs speed.
*At 10×:* bottlenecks are Python matching, `best_bid(exclude)` level scans, per-step Observation allocation, single-threaded simulation. Remedy: Rust/C++ book, cached own-excluded BBO, one agent process per instrument.
*Limits:* synthetic flow; an adversary hiding below the imbalance dead-band is bounded only by markout feedback and the inventory gate.

## 8. AI Assistance Audit Log
**Tools:** Claude (Anthropic) for code, tests, docs; I reviewed and ran everything. [Edit to match your actual usage.]
**Flaw 1 – wrong test oracle:** the AI-written fuzz test asserted `remaining == qty − maker_fills`, failing for orders that partly trade as taker on entry. Fix: track at-rest quantity.
**Flaw 2 – weak adversary:** first-draft scenarios made informed losses tiny versus noise spread income, so a naive tight quoter "won". Diagnosis: loss scales with jump size × displayed size × feed lag. Fix: realistic jump/lag parameters, re-tuned, validated on disjoint seeds.
