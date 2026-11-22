---
date: 2026-11-21
line: legacy
arm: m2a-oracle-ceiling-of-neighbour-structure-rescoring-on-bench
status: completed
result: oracle neighbour rescoring on bench v3 np C2 (113 queries): xe_mean .123 -> .241 (+.118 all rows); placebo neighbours stay .127, so gain is relatedness not a population prior; generation-seed variant has no headroom
topics: analogs, np-chemistry, dev-panels
parent: Joint line (2026-11-21): rank the hidden queries jointly
moved_from: ABLATIONS.md line 29443 at b2b89c7b
---
### M2a · Oracle ceiling of neighbour-structure rescoring on bench v3 np C2 (CPU; prediction registered before the read)

Scope: bench v3 dev np C2 (113 queries, np-ex), bench's clean refit inverse (checkpoint f844f216; strict HELD_EXCLUDE
plus series-guard v2 and whole-source v2), truth formula rows of the eval_v2g pool (1,169,666 rows), all rows and
known-only (catalogued or truth). Single-truth/multi-truth split to follow. Rescore z(channel) + lam * [candidate is
one tailoring edit from a linked neighbour's TRUE structure] + mu * max Tanimoto to it; neighbours are other np-ex
queries (any class) linked by modified cosine. lam/mu chosen in-sample: this is a ceiling, not an estimate.
Base (bench): xe_mean .123 all rows, .292 known-only.

Facts before the read: 22 of 113 np C2 queries have a >= .6 linked neighbour whose truth is one edit away (35 have a
>= .6 delta link).
**Prediction** (xe_mean, best lam/mu, neighbours >= .6 with delta): all rows +.05 [+.02, +.10]; known-only +.06
[+.02, +.12]. Tanimoto-only boosting gains less than half of the edit boost (the 11-09 finding that similarity does
not order isomers). If the edit ceiling is under +.02 all rows, partner rescoring is not the lever and the line turns
to partner-seeded generation for absent truths.

**M2a result (oracle; in-sample lam/mu over a 6x4 grid, xe_mean):**

| scope | neighbours | queries with neighbour / truth one edit from one | base | edit only (lam large) | Tanimoto only (mu 2) | best (lam, mu) |
|---|---|---|---|---|---|---|
| all rows | >= .6 delta | 35 / 22 | .123 | .200 | .197 | .241 (.5, 4) |
| all rows | >= .7 delta | 29 / 18 | .123 | .180 | .172 | .209 (1, 4) |
| all rows | >= .6 any | 67 / 22 | .123 | .200 | .230 | .295 (.5, 4) |
| all rows | >= .5 any | 86 / 25 | .123 | .208 | .241 | .317 (.5, 4) |
| known-only | >= .6 delta | 35 / 22 | .292 | .367 | .390 | .391 (.5, 2) |
| known-only | >= .5 any | 86 / 25 | .292 | .375 | .435 | .448 (.5, 2) |

- The edit relation is sharp: where a query has any edit-consistent candidate, a median .34% of its rows (all rows) pass.
- Far above the prediction (+.05): +.118 all rows at >= .6 delta. The prediction that Tanimoto-only gains less than half
  of the edit boost failed: Tanimoto alone gains about as much, and more when unrelated links are added (>= .5 any).
  That pattern also fits a batch-chemotype prior (similarity to any np-ex truth favours NP-like candidates over
  generated rows), not relatedness. So the next read is a placebo, before anything is built on this.

**M2b placebo, prediction (registered before the run):** each real link keeps its score and label, but the neighbour
becomes a random np-ex query not linked to the query (`placebo.py`, seed 0). If the M2a gain is relatedness, placebo
neighbours recover under a quarter of it (all rows, >= .6 delta, under +.03). If they recover half or more, the
gain is a population prior (what W2 found) and has to be measured against an explicit NP/prior feature, not against the
bare inverse.

**M2b placebo result:** the gain comes from relatedness, and the prediction held. Placebo neighbours recover almost nothing (oracle, xe_mean, in-sample grid):

| scope | neighbours | base | real best | placebo best | placebo Tanimoto only (mu 2) |
|---|---|---|---|---|---|
| all rows | >= .6 delta | .123 | .241 | .127 | .126 |
| all rows | >= .5 any | .123 | .317 | .134 | .132 |
| known-only | >= .6 delta | .292 | .391 | .307 | .302 |
| known-only | >= .5 any | .292 | .448 | .304 | .302 |

- With placebo neighbours, the edit relation almost never fires: 0 to 5 queries have an edit-consistent candidate, against 35 to 86 with a neighbour.
- The Tanimoto-only gain also drops from +.074 to +.003 (all rows, >= .6 delta). So the similarity term reads the linked neighbour's own chemotype, not an "NP-like" population prior. This rules out the W2 / organism-prior explanation for this oracle.
- The placebo's draw excludes queries linked at >= .5, so the placebo neighbours are slightly less similar than random np-ex truths. A random-truth placebo would sit between the two, and still far below the real neighbours.

**Generation-seed variant (lead's alternative, L9606): no headroom where relatedness exists.**
- Eval queries whose truth is absent from the eval_v2g pool:

  | pool | C2 | C3 |
  |---|---|---|
  | np | 0 of 113 | 1 of 97 |
  | pub | 9 of 779 | 136 of 585 |
  | e180 | 15 of 536 | 353 of 464 |

- Of the absent truths, only 2 (pub C3) have a >= .5 linked neighbour one edit away.
- On np C3, all 25 queries with an edit neighbour already hold the truth as a made row (W1 guided or NP-seeded edits, ranked 1-12 by `truth_made_rank`). Guided generation seeds from database structures (PubChem, COCONUT, LOTUS) ranked by similarity to the query's stage-1 top candidates. Those structures already include the neighbour's chemotype, so a neighbour-answer seed adds nothing that isn't reached already.
- The absent-truth headroom (.14-.21) sits on pub/e180 C3, where relatedness is about 0 (M1). The generation-seed variant is not worth building on this evidence.
- Caveat: on the hidden set, the edit target's seed reaches the pool through the database only if it is in the database. That is true for np-ex neighbours (common NPs) and need not be for novel analogues. Neither eval nor the visible test can read that case.

