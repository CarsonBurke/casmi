---
date: 2026-11-11
line: legacy
arm: reach-m4-post-2017-natural-products-under-temporal-rollback
status: legacy
result: M4 temporal rollback, 185 post-2017 NPs: reach@300 none/loose/strict .497/.351/.254 (high-res 157: .586/.414/.299); eval C3 overstates hidden reach by .17-.29; saturates by ~100 products
topics: generation, c3-absent-truth
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10582 at b2b89c7b
---
### Reach M4: post-2017 natural products under temporal rollback (2026-11-11; agent e2s-reach; `data/tmp/reach_20261111/m4_temporal.parquet`, `m4_seeds.parquet`, `m4_deep.parquet`, `predictions.md` "M4 outcome")

185 post-2017 natural products with library spectra (157 with a high-resolution spectrum), analog seeds only,
2017 vocabulary and rates, one exchange. Rollback: none / loose (the 195 library structures dated as late as
the target removed) / strict (only structures known before 2017 kept; removes 42 % of the library).
Truth within the first 300 products, high-res 157: .586 / .414 / .299; within 25: .541 / .369 / .268; made at
3,000: .599 / .427 / .306. All 185: .497 / .351 / .254; the 28 low-resolution targets are reached 0 times under
every rollback (their analog lists are ties of unrelated structures).
Predictions (all 185): none .50-.60 (got .497); loose .40-.50 (.351, miss); strict .27-.40 (.254, miss); 25 vs 50
seeds lose at most .04 (.013); 3,000 vs 300 at most .04 (.01). The misses: low-res targets were not anticipated,
and 195 late structures (0.07 % of the library) carry 27 of the 92 truths reached without rollback.
Reading (e2s-reach). The seed that reaches a new natural product is often a compound reported with it, so eval
C3 without rollback overstates reach for a hidden store-absent truth by about .17-.29. Reach for such a truth
with a high-res spectrum is bracketed .30 (strict) to .41 (loose). Reach saturates by about 100 products with
analog seeds (25 products hold .89-.92 of what 3,000 make); the budget is not the lever, the seeds are.
.59-.70 of these truths are not one exchange from any retrieved seed; cause shares are job 19653.
Lead note. The share of hidden queries this applies to is not known (see "Truth membership" above: the
"non-database share about .3" is not supported as stated), so "reach x share" has no measured second factor.
The loose/strict bracket assumes the hidden set's co-reported compounds are as absent from the library as in
the rollback; if the organisers' compounds have library relatives the no-rollback figure is the nearer one.

