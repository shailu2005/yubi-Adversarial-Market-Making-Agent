== Head-to-head tournament on named scenarios (disjoint eval seeds) ==

### Named scenarios

| scenario | agent | PnL (mean ± se) | Sharpe | max DD | max|inv| | informed fill % | markout/unit | win % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| calm | ToxAware | 1066 ± 167 | 0.320 | 123 | 27 | 0.3 | 1.54 | 0 |
| calm | AS-Plain | 677 ± 265 | 0.139 | 193 | 36 | 1.4 | 2.22 | 0 |
| calm | Fixed-2 | 612 ± 384 | 0.060 | 697 | 40 | 0.2 | 2.24 | 0 |
| calm | Tight-1 | 7800 ± 382 | 0.705 | 457 | 40 | 0.3 | 1.48 | 100 |
| volatile | ToxAware | 2074 ± 777 | 0.181 | 386 | 30 | 10.0 | 2.24 | 50 |
| volatile | AS-Plain | 198 ± 585 | -0.001 | 1140 | 36 | 15.7 | 0.28 | 0 |
| volatile | Fixed-2 | -710 ± 395 | -0.036 | 2087 | 40 | 17.8 | -0.70 | 0 |
| volatile | Tight-1 | 2003 ± 1031 | 0.067 | 1453 | 40 | 21.5 | 0.45 | 50 |
| toxic | ToxAware | 6116 ± 1314 | 0.461 | 615 | 31 | 13.4 | 2.32 | 88 |
| toxic | AS-Plain | -967 ± 494 | -0.051 | 1694 | 36 | 35.4 | -4.27 | 0 |
| toxic | Fixed-2 | -1106 ± 762 | -0.044 | 2174 | 40 | 36.6 | -3.44 | 0 |
| toxic | Tight-1 | -1436 ± 309 | -0.079 | 1723 | 40 | 38.4 | -1.30 | 12 |
| jumpy | ToxAware | 4162 ± 1507 | 0.145 | 1584 | 33 | 15.7 | 0.09 | 75 |
| jumpy | AS-Plain | -1766 ± 191 | -0.098 | 1913 | 36 | 39.5 | -4.96 | 12 |
| jumpy | Fixed-2 | -1989 ± 479 | -0.077 | 2695 | 40 | 32.0 | -3.49 | 0 |
| jumpy | Tight-1 | -1464 ± 262 | -0.066 | 1937 | 40 | 38.8 | -1.13 | 12 |
| adversarial | ToxAware | 7241 ± 1683 | 0.442 | 831 | 32 | 24.9 | 2.05 | 100 |
| adversarial | AS-Plain | -1302 ± 284 | -0.062 | 1755 | 36 | 47.7 | -3.03 | 0 |
| adversarial | Fixed-2 | -993 ± 344 | -0.050 | 1928 | 40 | 48.7 | -2.83 | 0 |
| adversarial | Tight-1 | -1639 ± 294 | -0.084 | 1919 | 40 | 49.3 | -1.48 | 0 |

== Out-of-sample: randomly drawn market regimes ==

| agent | mean PnL | median PnL | % regimes profitable | mean rank (1=best) |
|---|---:|---:|---:|---:|
| ToxAware | 4463 | 3090 | 100 | 1.56 |
| AS-Plain | 1113 | 245 | 50 | 3.06 |
| Fixed-2 | 916 | -432 | 44 | 3.00 |
| Tight-1 | 1895 | 962 | 69 | 2.38 |

Inventory limit respected in every OOS regime by every agent: True

== Engineering benchmarks ==
Matching engine: 389,105 ops/s (200,000 mixed ops in 0.51s)
Agent decision latency p99 (quote+risk gate, microseconds): ToxAware=22, AS-Plain=26, Fixed-2=6, Tight-1=7

Wrote results/benchmark.json  (total 12s)
