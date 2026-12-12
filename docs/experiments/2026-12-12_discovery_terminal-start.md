---
date: 2026-12-12
line: discovery
arm: terminal-start
status: completed
result: "38476 TRAIN 446 supplied formula absences. Greedy 16 rooted ends cover 314 vs support 298, Δ+.03587 [.00848,.06327] simultaneous. Among 186 whole-graph misses, 72 have an exact end in 16, including 35 beyond the grammar."
topics: generation, writer, inverse, dev-panels
code: src/casmi/inverse/terminal_start.py, scripts/discovery/terminal_start.py, tests/test_discovery_terminal_start.py
---

## 2026-12-12 · Can short lists expose correct terminals cheaply?

Search for writer-closure, port-completion, rooted fragment and terminal consensus found [38454](2026-12-12_discovery_writer-closure.md), [earlier mass classes](../ideas/compositional-complement.md) and [cross-source completion](2026-12-11_discovery_cross-source-mixed.md). A correct terminal exists in Structure's best 25 generated proposals on 351/446. That is an oracle over all their balanced cuts. Freeze the existing top 25 whole-drawing prices, including all 1,470 owners with supplied inventory. Submit independent rooted fragment lists without any target access. Score separately, counting a hit when any balanced truth side, including charges, bonding, H and port, is among positions 1, 4, 16 or 64. This is a unit test for the proposed [conditional decoder](../ideas/port-completion.md). It grants neither successful completion nor competition with the DB.

Primary selector distributes each drawing's softmax mass equally among its unique balanced ends, then sums across drawings and selects the most supported distinct ports. Compare greedy coverage of whole-drawing posterior mass by selected ends, and earliest encounter by model ranking with canonical tie breaks. All use identical observed candidates. Contrast same-formula peer predictions by averaging the other owners' hit indicators per receiver, with no new pricing. Verify that predicting every offered end recovers 351/446 from the independent closure oracle. Expect at least 260/446 at 16, at least 42/186 on full-menu misses, ≥10 of these among the 98 outside donor grammar, and >.15 own-minus-peer hit probability for absences. Expect coverage vs support Δ+.02 at 16. Show counts on the indexed controls and paired family-cluster intervals on the prespecified within-absence differences. No leaderboard assertion or selection by grade.

CPU fixtures and independent audit under cpujob 2 CPUs 4 GiB, respectively 41s and 59s. Budget 2–14 CPU-s, .95 GiB RSS and .6 GiB anonymous for fixtures against 1.5s/.4 GiB import. Budget 6–26 CPU-s (.0073 CPU-h), 1.8 GiB RSS and 1 GiB anonymous against 4.4 CPU-s and .55 GiB anonymous for 38454 authentication and a subset of canonicalizations. Only the top 25 × 1,470 graphs are accessed, with per-graph cut reuse. No model calls, new data cache or reserve.

### 2026-12-12 · An independently proposed set of 16 ports

[38475](../../tests/test_discovery_terminal_start.py) passed three fixtures, 5.92s pytest and .55 GiB sampled anonymous. The submitted wrapper used 50s rather than the planned 41s ceiling. No timeout. [38476](../../scripts/discovery/terminal_start.py) processed 36,544 distinct generated graphs with existing [Structure prices](2026-12-12_discovery_join-proposals.md). Issued all orders before opening labels, hash `d1a41d02de25c2b832e49fa7f49b8f60907965d075e4616fe3b65910408c95a6`. No new learned parameters. Process 5.04 CPU-s, 1.478 GiB RSS and .534 GiB sampled anonymous against 4 GiB cap. Only these aggregate results are retained.

For each generated structure, collect unique exact rooted balanced bridge sides. Use the [same selector](../../src/casmi/inverse/terminal_start.py) for every query, including empty menus. The support rule splits each product's softmax mass uniformly over its unique ends. Greedy coverage selects the root touching the most still-uncovered mass, removes those products from consideration, then fills any remaining positions by support. First appearance prioritizes every side of the highest scored drawing before moving to the second one. Equal scores use existing list order and equal hypothesis utilities use canonical certificate byte order. These estimated masses are uncalibrated scores.

| Group and algorithm | 1 | 4 | 16 | 64 | All distinct |
|---|---:|---:|---:|---:|---:|
| 446 absent, support | 191 | 228 | 298 | 340 | 351 |
| 446 absent, coverage | 190 | 279 | 314 | 342 | 351 |
| 446 absent, first | 110 | 205 | 264 | 337 | 351 |
| 186 absent and never drawn, coverage | 27 | 51 | 72 | 89 | 97 |
| 88 attainable but pruned, coverage | 12 | 26 | 37 | 42 | 49 |
| 98 outside donor grammar, coverage | 15 | 25 | 35 | 47 | 48 |
| 1,024 indexed controls, coverage | 448 | 684 | 767 | 822 | 838 |

The median absence menu has 87 distinct rooted ends among its first 25 drawings. At 16, primary support on the 186 misses covers 64, including 30 of the 98 outside grammar. The all-owner paired coverage advantage vs support equals +.03587 [.00848,.06327], and first vs support −.07623 [−.10362,−.04884], family resampling 4,096 draws with a common 95th percentile maximum absolute centered difference for both contrasts. These intervals condition on the frozen development outputs and omit model selection and distribution shift.

On 137 absences with at least one peer with the same supplied formula, own top-16 support hit probability .67153 vs .04380 averaged over peer menus then over receivers. For 58 full-menu misses with peers .36207 vs .02586. For 274 indexed controls with peers .75182 vs .02555. These are descriptive controls using each other query's native ordering, with no cross-pricing or independence assumption. The forecast thresholds all held. Overlap alone cannot establish that the other end is predictable, that intact compatible atoms can always be assembled or that the result will be preferred over catalogue alternatives.

### Reproduction

```sh
scripts/host/cpujob --name terminal-start-read --threads 2 --mem 4G --time-limit 59s -- \
  env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 \
  .venv/bin/python -u -m scripts.discovery.terminal_start
```
