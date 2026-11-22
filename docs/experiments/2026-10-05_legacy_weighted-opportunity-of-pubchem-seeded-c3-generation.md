---
date: 2026-10-05
line: legacy
arm: weighted-opportunity-of-pubchem-seeded-c3-generation
status: completed
result: PubChem-seeded C3: 115 PubChem-only-reachable truths carry .1097 weight (ESS 24.2); recovering them at RR .29 adds +.008 to +.031 before harm to found queries; earlier +.015 estimate not identifying
topics: generation, c3-absent-truth
moved_from: ABLATIONS.md line 1918 at b2b89c7b
---
### Weighted opportunity of PubChem-seeded C3 generation (2026-10-05, analysis)

Read-only calculation on `data/tmp/c3_reach.parquet` (one-step, forward-verified predecessors),
`data/tmp/c3_miss_nearest.parquet`, and `data/splits/queries.parquet`, using the headline's
`query_weights` at obscurity 1. No generation, scoring or model training was run.

- The 233 absent np/pub C3 truths carry **0.184512 headline weight**, reproducing the C3 component
  of the loss budget.
- After removing queries with any verified NP-seed route, the 115 exclusively PubChem-reachable
  truths carry **0.109650**: np 12 queries / 0.042140, pub 103 / 0.067510. Their effective sample
  size is only **24.2**. A row-level PubChem-only filter alone counts 116, because one query has
  both NP and PubChem-only routes; exclusivity must be applied at query level.
- Recovering all 115 at the existing found-C3 RR of 0.29 would add 0.031799 before candidate
  competition. Recovering 72% of their *weight* at that RR would add 0.022895. Neither is a forecast:
  the reported 72% is a query-count seed-selection recall, not weighted recovery, and missed truths
  may be harder to rank than today's found truths.
- Recovering 83 of the 115 can cover between 0.027638 and 0.106017 headline weight (the sums of
  the 83 smallest or largest query weights). At RR 0.29 that spans **+0.008015 to +0.030745** before
  harm. These are combinatorial bounds, not confidence limits. Thus the earlier approximately
  +0.015 count-based estimate does not identify the expected
  gain. The next experiment must save per-query seed ranks and measure weighted recovered mass.
- Added candidates can lower RR on every already-found query. In the illustrative 72%-weighted-
  recovery scenario, an average RR loss of about 0.0282 across the approximately 0.813 existing
  pool-found-query weight (the loss budget also includes C2 absence) erases the entire benefit.
  Expanding the pool without measuring this loss is
  insufficient.

Proposed decisive experiment, after filesystem validation: freeze a spectrum-guided top-20-seeds-
per-edit policy on training queries, with edits and mass windows chosen without reverse truth
reachability. Apply it to **every** eval query (C1/C2/C3), retain the v2 truth/derivative exclusions,
deduplicate by the metric key, and compare with the strongest v3_frag + standalone fwd-v2 chain.
Use identical score/ranker code and the same folds. Report weighted newly recovered truth mass,
stage-1 shortlist retention, RR of newly recovered truths, and gains/losses on previously found
queries, then the paired net headline and C3 novelty curve (especially pub 0.5–0.8). Refitting on
the enlarged pool is a separate comparison from changing the candidates under a fixed model.
Use the documented jittered-fit comparison near stage 2's sensitivity floor. One primary budget
and comparison should decide the hypothesis before any broader edit or architecture sweep.
The existing top-20 guided-generation chain (`data/tmp/guided/chain.sh`, `data/eval_v2g`) already
implements this candidate expansion; complete and analyse that chain before starting another.
Its generation, new-row inverse scoring and analog scoring completed, but stage 1 stopped because
the script still passed `--drop` names for the removed SID features. That obsolete argument was
removed during this review; the chain was not restarted while the filesystem scrub ran. The
training-only policy selection above describes the clean confirmatory protocol, not a claim
that this already-created candidate policy was selected independently of these eval diagnostics.

Separate validation caution: `data/tmp/novelty/detect.py` feeds globally OOF stage-2 scores into
another OOF classifier. In that second model's outer training fold, first-level scores can depend
on outer-test labels through the first model's training folds. A positive stacking result needs
nested cross-fitting; the existing detector also conditions on the truth being found. Its AUC
does not establish novelty detection on absent-truth queries. The +0.071 source oracle remains
headroom, not an achievable classifier gain. Likewise, a shortlisted truth below rank 20 can
still benefit from a ranking objective; only absence is categorically beyond reranking.

