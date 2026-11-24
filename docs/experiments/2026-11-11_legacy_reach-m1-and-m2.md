---
date: 2026-11-11
line: legacy
arm: reach-m1-and-m2
status: legacy
result: M1 oracle-seed one-exchange reach served .335 @25, .425 @300, ceiling .459 on 3,000 post-2017 NPs; M2 partial (765 of 1,146 C3 queries) reach@300 pub absent .46, np .71, e180 absent .43
topics: generation, c3-absent-truth
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10489 at b2b89c7b
---
### Reach M1 (read) and M2 (partial) (2026-11-11; agent e2s-reach; pre-registration `data/tmp/reach_20261111/predictions.md`)

M1: 3,000 post-2017 natural products, 20 truth-picked seeds, one exchange at the truth's formula. Reach of all
targets within 25 / 100 / 300 / 1,000 / 3,000 products: served order .335 / .397 / .425 / .449 / .456 (ceiling
.459); best rate order .364 / .412 / .433 / .450 / .456. Predicted served .25 / .38 / .44 at 300 / 1,000 / 3,000:
wrong at 300 (.425). With oracle seeds, 25 products hold about three quarters of what is reachable; product order
within a seed list is not where reach is lost.
M2, PARTIAL (765 of 1,146 eval C3 queries, cells incomplete, job 19598 running; retrieved seeds, 50 pool+analog;
reach within N non-database products; served / robin / rate-ordered). At 25: pub in-pool .30 / .38 / .62; np
.43 / .55 / .72; pub absent .26 / .31 / .45; e180 absent .20 / .18 / .29. At 300: pub absent .46 / .49 / .54;
e180 absent .43 / .41 / .41; np .71 / .75 / .79. Predicted at 300: pub absent .40, e180 absent .40, np .60 (held
or exceeded). Database share of products .01-.03 (predicted .15-.30: wrong). With retrieved seeds the
transformation rate sorts (unrelated seeds' products go down), unlike M1 with oracle seeds. e180 truths come from
library analog seeds (.41 at 300 alone; same-formula pool rows .21; NP-neighbour seeds .01). Novelty-matched
reweighting not done. M3, M4 not started.
Cost facts: generator canonicalisation 2.1 ms median, 10.6 ms mean, p99 264 ms per product; training-row builder
about 110 kept rows/s per core (47 CPU-h for 273k owners), not started at that cost. Products carry the canonical
tautomer SMILES of the one Canonicalize call (about .002 are not a fixed point of a second call).

