---
date: 2026-12-11
line: discovery
arm: tail-bound
status: completed
result: "38144. Held libraries 839. Full .786137 → .820914 under .31 normalized log-rank perturbations → .824057 ideal locked-first tail. Direct .781177 → .817467 → .819524. Perfect fixed top-25 Full still needs ≥112 first changes to reach .90."
topics: neural-ranker, eval-protocol, decision-layer-2q
code: scripts/discovery/tail_bound.py
scratch: data/tmp/discovery_tail_bound_20261211/
---

## 2026-12-11 · How much can perfect information in the tail buy?

Search for tail-bound found no earlier result. [37994](2026-12-11_discovery_rank-objective-grade.md) registered an exposed 839-owner grade and [38018](2026-12-11_discovery_rank-interaction-oracle.md) reconstructed its orders from stored parameters without fitting. [38001](2026-12-11_discovery_rank-capacity.md) limits linear scoring, a different question. This measures a mathematical restriction on where a correct answer can move, on our own Full and Direct outputs. No imported predictions or models.

### Before reconstructing ranks

Keep the 37994 held-library axis, all 604 members and 235 masked queries weighted .85 and .15 by role, 578 merged families, 52 misses, unchanged coefficients and fallback. Use each literal issued position from the historical ordering, descending score with ascending metric key breaking ties, cut at 25. Verify hashes, cell scores and exact agreement with expected RR on the target positions before analysis. No fit, candidate change, reserve, external or leaderboard read. Compute these deterministic upper bounds conditional on the exposed orders. They are privileged diagnostics, without population extrapolation or a selection step.

For an ordering with K paid slots (K ≤ 25), fix first and reorder remaining slots. If a judge knows the answer, any answer already in those slots can rise to #2. The ceiling is (correct-first share + paid share)/2. The existing 37994 aggregate receipt, libraries / full, gives 458 first of 563 paid members and 118 first of 213 paid masked cases. Thus Full .786137 → .824057 and Direct .781177 → .819524 are arithmetic, known before reconstruction. Even perfect availability with this first locked only reaches .859928 for Full. Separate tail recovery, remaining cost of locking first, misses below 25 and misses before scoring. Also report member and C2 contributions.

Measure a stronger bound under hypothetical normalized perturbations of log rank on the fixed lists. Score at old position r is −ln(r)+.31zᵣ, with ∑z² ≤ K and ∑z = 0 over K positions, including the frozen first. Use only actual positions up to 25. Permit arbitrary z separately for each answer. Preserve incumbent order on exact ties. To move up to position t in 2…r−1, passing the contiguous preceding positions t…r−1 is cheapest because those have the smallest log-rank margins. Write bⱼ = ln(r/j)/.31. For a fixed zᵣ = c the minimum squared norm under non-strict passing constraints is c² + ∑max(0,bⱼ−c)². Its unique minimizer has c equal to the sum of active b values divided by one plus their count. This already satisfies zero mean. The minimum is an infimum for strict overtakes. Strict improvement requires cost below K, as scaling slightly then clears all ties. Increasing scale further can use exactly K. In a 25-entry list #15→#2 costs 23.738, #16→#2 costs 25.431. I predict .821 Full, .816 Direct with this constraint and an absolute loss below .005 to unrestricted #2. List support shorter than 25 could matter, so also measure the generous fixed K=25 budget.

Costs. Synthetic tests one CPU 3 GiB 28s via cpujob, 1–5 CPU-s (.0014 CPU-h), .45 GiB RSS vs import floor .7 CPU-s/.25 GiB. One matching prior reconstruction via cpujob 2 CPUs 4 GiB 38s, one BLAS thread. Predict 4–10 CPU-s (.0028 CPU-h), 1.38 GiB RSS, .98 GiB anonymous. Historical 38018 took 5.28 CPU-s / 1.319 GiB RSS. Approximate floor 3 CPU-s and .8 GiB anonymous for full input authentication, one price reconstruction per split of interest, literal sort and histogram arithmetic. Keep one aggregate receipt. No GPU.

### 2026-12-11 · Authenticated orders and bounds

[38144](../../data/tmp/discovery_tail_bound_20261211/receipt.json) verified the prior observation hashes, all 839 roles, 578 families, the issued Full, Direct and Direct + N top-25 hashes and each Full and Direct cell. Literal and tie-expected rank credit agreed on all 839 queries in both measured arms. Every issued list filled all 25 positions. Thus K and the generous 25-slot allowance coincide. Each oracle uses the answer only after prices are frozen.

| Scope | First | 2–15 | 16–25 | Below 25 | Absent | Observed | Log bound | Free tail | Any paid order | Any retained order |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full 85/15 | 576 | 184 | 16 | 11 | 52 | .786137 | .820914 | .824057 | .928259 | .939894 |
| Full members | 458 | 96 | 9 | 6 | 35 | .814571 | .842439 | .845199 | .932119 | .942053 |
| Full C1 | 43 | 4 | 0 | 0 | 1 | .927778 | .937500 | .937500 | .979167 | .979167 |
| Full C2 | 415 | 92 | 9 | 6 | 34 | .804797 | .834233 | .837230 | .928058 | .938849 |
| Full masked | 118 | 88 | 7 | 5 | 17 | .625015 | .698936 | .704255 | .906383 | .927660 |
| Full writer-only | 2 | 20 | 5 | 4 | 0 | .240274 | .440860 | .467742 | .870968 | 1 |
| Direct 85/15 | 569 | 191 | 10 | 17 | 52 | .781177 | .817467 | .819524 | .925967 | .939894 |
| Direct members | 455 | 105 | 5 | 4 | 35 | .812230 | .842577 | .844371 | .935430 | .942053 |
| Direct masked | 114 | 86 | 5 | 13 | 17 | .605206 | .675177 | .678723 | .872340 | .927660 |

Full falls .000086 short of its forecast, Direct exceeds its by .001467. For Full, perfect tail perturbations earn at most .034776. Removing the position penalty adds only .003143 beyond that. Changing first adds up to .104202. Crossing the 25 cutoff and supplying absent answers then account for .011635 and .060106 of loss. Perfect C2 tail ordering contributes .025377 of potential recovery, compared with .071068 from changing first, .008444 from the cutoff and .047848 from absence. The cost of the first lock measures the difference between perfect paid orders and perfect tail orders. Badly chosen overrides can still cause a net loss.

**Necessary changes to reach .90 in this mix.** With Full's fixed paid set and perfect tail, the residual is .075943. Changing a member's answer from #2 to #1 adds .85/(2 × 604), a masked answer .15/(2 × 235). A count-minimizing oracle changes all 105 members in the tail and needs seven more masked firsts, at least 112 fixes with no regressions. Direct needs at least 120 (110 + 10). Even moving every missing or unpaid answer to #2 and allowing perfect tail order cannot lift Full above .859928 without changing first. Then at least 57 member-equivalent firsts must still change. All are arithmetic lower bounds on this exposed panel. Genuine distinguishability of these answers remains open.

[38143 tests](../../tests/test_discovery_tail_bound.py) passed three checks including enumeration of all passed subsets through rank eight and independent bisection of the convex optimum, lengths, locked first, conserved weighted contributions and missing cases. 38144 used 4.09 process CPU-s, 1.545 GiB peak RSS, 3.49 scoped CPU-s and .996 GiB peak sampled anonymous memory, zero GPU. RSS exceeded the estimate by .165 GiB while sampled anon was within .016 GiB of prediction. The scope-backed grade retains one 76,505-byte receipt with aggregate counts, controls and source hashes, SHA-256 d0602fe104d5d37a7bf003c68e6e7192df4af37af25b1aa2b617de118d32e826. No per-owner outputs.

Reproduce from the signed 37994 dependencies in a fresh output tree with `scripts/host/cpujob --mem 4G --threads 2 --time-limit 38s --name tail-bound -- env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 .venv/bin/python -m scripts.discovery.tail_bound`.
