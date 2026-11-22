---
date: 2026-11-20
line: legacy
arm: challenge-to-the-hidden-loss-budget-and-verifier-benchmarks
status: legacy
result: clean-z writer 124 truths on 688 q: f0 reranking .0311 -> .0796 RR@25 (paired +.0485 [.0323,.0647]); F+.1 q .0849 on materialized unions, .2248 vs F .3735 with truth inserted; negative writer weight hurt
topics: generation, likelihood-q, c3-absent-truth
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11896 at b2b89c7b
---
### Challenge to the hidden loss budget and verifier benchmarks (2026-11-20, CPU)

On 688 same-formula-bucket-absent clean-z molecules the series-held-out writer received the true formula and produced 124 truths on the saved lists. Of 512 draws, up to 256 distinct structures were saved per query before metric-key deduplication. This truncated 15,326 structures across 267 queries, with no logged correct rank beyond the cap. Original writer order .0311 expected RR@25. Ranking the emitted keys by f0 gives .0796 (paired advantage .0485, 95% formula bootstrap .0323–.0647), giving .0791 after adding the complete same-formula DB bucket and reconciling competition identities. Of 693 source overlaps, 33 on 16 queries had different identifiers. Each arm retained the highest complete score for a drawing of the same identity. The NP-like subset goes .0281→.0358 (171). F+.1 conditional writer score gives .0849 on materialized unions, yet .2248 vs F's .3735 on unions with truth always inserted. The preregistered negative writer weight hurt even when the truth had to be inserted. The experiment cannot price displacement of catalogue-present answers. f0 has the documented holdout-adjacent warm-up exposure. In the N=300 simulator, 1,349 of 2,155 first replicates lost counts to top-128 censoring. The repeated-centroid scoring law admits a ranking reversal relative to the generating law. The matched and cross-checkpoint RR conditional on the truths actually found in search are .863/.382, distinct from .917/.605 after forced insertion. [Prediction, per-key accounting and CPU usage](data/tmp/toys_20261119/astra/challenge_writer/RESULT.md)

On the T-B development fold, 97/164 nominal support ties among wrong top rivals have different exclusive ion tokens. With the R9 training lists 348/1,130 fitting positives never appear on another fitting query's negative list. On 75 same-formula C2 query pairs where both truth structures naturally appear on both W1 shortlists, canonical c2, PMI, forward readout and W1 each recover 71 correct joint assignments (graph and query additive terms cancel); both individual placements are correct in 52/61/64/58, respectively. Only two pairs are NP-example/NP-example. Additional reads document a c2 null-scoring correction (.669→.707), dependence sensitivity, a 23-arm nonidentification witness for hidden composition, prior reversal across writer vs DB rivals, and blind parent clipping on the M4 residual. [Crossed and per-ion protocols](data/tmp/toys_20261119/astra/challenge_blockers/REVIEW.md) · [Ranked programme and evidence](data/tmp/toys_20261119/astra/CHALLENGE.md)

