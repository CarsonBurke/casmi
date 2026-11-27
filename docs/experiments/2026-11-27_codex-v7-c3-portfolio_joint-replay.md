---
date: 2026-11-27
line: codex-v7-c3-portfolio
arm: joint-replay
status: completed
result: Exact-tier v7+DB overlap at 50% scores .69185 strict/.65971 disjoint vs active V2 .70935/.68319. W1 DB chose zero, H1 misses prior four-head gain, NP500 swap .10139 fails. Missing actions leave the full v7 comparison unresolved.
topics: c3-absent-truth, eval-protocol, neural-ranker, shortcut-leakage
code: scripts/v7_c3_portfolio/portfolio.py
scratch: data/tmp/codex_v7_c3_portfolio_20261127
---

## 2026-11-27 · C3 and held DB evidence on the same full shelf

The [fixed-budget routing audit](2026-11-26_codex-4eng-regime_c3-absence-routing.md)
measured 172/274 reaches at 20/50% from the archived
Stage 3 V2 no-RAG gate. This is the same head used by
[active-v6](2026-11-26_codex-c3-active-v6_qualification.md).
The earlier report mislabeled that arm v7. Rebind
the true E2E v7 posterior separately. The [readiness
study](2026-11-26_kaggle-anchor_v7v4-readiness.md)
already shows why native-window gains need exact
full-parent replay. The [four-engine overlay](2026-11-26_codex-4eng-regime_physics-fusion.md)
gained .01919 on H1 but used the writer as a fourth
DB head and missed NP500 swap. Measure the requested
three-head overlay with no writer score in its fit.

Use the complete 1,371,319-row W1 parent and
retain the 2,736 strict and 1,713 donor-disjoint
queries. Read 550, 825 and 1,375 route requests
before held query and acquisition guards. The
unchanged per-request recipe has the active 20%
prefix and wide suffix draws. Count only usable
already-scored K16 actions. Unavailable actions
fall back to the parent in the exact overlap read.
Mark missing actions and any truth-reach upper
bounds separately.

Compare archived V2 and actual E2E-v7 routing
with the same calibrated Omni K16 action policy
on a common verified archive. Preserve exact C3
keys, order and requested slots from signed plans.
Combine the frozen plans with the family-held
three-engine DB score by repricing their intact
ordinal slot boundaries on the overlay shelf.
This estimates fixed calibrated action composition.
A joint placement refit or a new decoder output
would be a different experiment. Novel keys
cannot already occur anywhere in the parent.
Recompute competition-key expected-tie RR after
placement, with literal incumbent score levels
used for gap positions. An unissued bag keeps the
underlying rank exactly. Bind guards and all score
rows before reading outcomes.

Require zero top-25 C1/C2 truth evictions vs the
original DB parent. Report losses against the V2
portfolio at the same budget as well. H1 must admit
0/154 C3 requests under the exact live guard. The
matched NP500 DB arm must give swap <= .100 and
median right-to-swap Spearman <= .25. The C3 arm
does not change these historical DB-only NP500
slates. Do not infer held NP500 C3 safety in the
absence of an actual C3 read there.

Predict a loss in supported exact W1 replay when
v7 selects a meaningful share of bags outside the
sealed V2 slate, with unclear upside on available
actions. Expect the three-head overlay to recover
some H1 gain and at most +.004 on W1 +2q. A new
score job needs at least +.010 strict and +.005
disjoint attainable upside from recipe-compatible
new keys over the matched V2 portfolio, compatible
action coverage, and no observed C1/C2 evictions.
An unrestricted rank-one oracle is insufficient.
Keep all budgets fixed.

CPU work consists of one signed full-shelf join,
one key/tie factorization per DB view, and exact
replay on the used route plans. Predict 20–45
CPU-s (floor 12), 1.6–2.5 GiB anon, at most
5 GiB inclusive. Declare 6 GiB, two CPUs and
180 wall-s. No GPU runs in this first stage.

### 2026-11-27 · Bag crosswalk correction

Job 27448 stopped before evaluation. Read physical
bag IDs from the signed full-shelf rows because the
DB query-only tape omits them. Require a one-to-one
crosswalk and compare all six materialized route-only
RR vectors to the separately signed analytical read.
Check the action admission and tier guard on each
issued key. The same compute reservation applies.

Job 27449 detected one empty guarded slate, qid 910,
which has neither a database row nor a finite legacy
route probability. Use the signed original W1 bag
ledger for every bag ID so qid 910 retains its zero RR
and its strict and disjoint denominators. Require exact
agreement between all archived candidate bag IDs and
that ledger. Retry within the same cap.

CPU 27450 completes the independent W1 materialization.
All six route RR vectors match the analytical route
vectors to numerical precision and all parent and DB
scores are equal. Bind the existing signed H1 no-op
guard and recompute it on both 154-query H1 physical
panels in the joint receipt. Bind the exact NP500
paired guard result from the DB fit. The added work
is two small acquisition metadata projections, with
no change to the six W1 policies or scores. Estimate
6–14 CPU-s, 1.0–1.6 GiB anon, 3 GiB cap, two CPUs
and 60 wall-s.

### 2026-11-27 · Held portfolio verdict

The DB +2q output is identical to the signed parent
on every W1 row. All five W1 folds select zero
incremental scale. The combined result therefore
equals the C3-only replay at every query. The exact
archived V2 50% endpoint reproduces .709353 strict
and .683187 disjoint.

| Requests budget | V2 strict | v7 strict | V2 disjoint | v7 disjoint | v7 issued bags | v7 admitted missing tier |
|---|---:|---:|---:|---:|---:|---:|
| 20% | .69221 | .68474 | .66137 | .65208 | 208 | 234 |
| 30% | .70015 | .68756 | .67208 | .65513 | 261 | 371 |
| 50% | .70935 | .69185 | .68319 | .65971 | 359 | 679 |

The known-action strict v7 minus V2 paired intervals
are −.00748 [−.01120,−.00416], −.01259
[−.01726,−.00818] and −.01750 [−.02254,−.01291].
Disjoint deltas are −.00929, −.01696 and −.02347.
These intervals apply to known actions with frozen
parent fallback. The full 50% v7 interval allowing
unknown actions is [.58618,.75362] strict and
[.52536,.74553] disjoint. Both include the matched
V2 result. Neither a good route nor a bad route
with complete physical draws is identified.

At 50%, v7 requests include 408 absent truths
vs V2's 357. On the separate blind 512 writer tape
they include 307 exact reaches vs 274. Those
draws are a separate recipe. The exact-tier
portfolio is missing 169 admitted absent cases
at this budget. Achieving the registered +.010
strict improvement would require at least 76
additional rank-one-equivalent reciprocal-rank
units on missing actions, before costs. The
available archive does not verify that gain, so no
missing-bag scoring was queued.

All known combined actions preserve every C1/C2
truth that the original intact parent ranks in
the top 25. Relative to V2's acted list at the
same budget, v7 misses one recovered C1/C2 top-25
truth at 30% and three at 50%. Two H1 physical
slates replay the acquisition guard at 0/154 C3
admissions each. The writer-free H1 Stage 2 read
changes .50158 to .50087. NP500 right reaches
.64772 with swap .10139 and median Spearman
.10000. It passes correlation and fails swap
MRR, so the DB replacement misses the joint gate.
The bound TreeCross-v5 archive also misses its
own swap gate (.10289), so the held DB
comparison stays on TreeCross-v4.

The final joint read 27453 used 3.91 CPU-s,
.93 GiB sampled peak anon and .97 GiB inclusive.
Identical score buffers eliminated the second
full-shelf factorization. All six known-action
vectors match the signed analytical placement
within 1e-14, with no acted literal-tie divergence
from the raw DB baseline. No GPU ran.
Final CPU fixtures 27454 passed all eight tests.
[Joint receipt](../../data/tmp/codex_v7_c3_portfolio_20261127/joint.json) ·
[Per-query scores](../../data/tmp/codex_v7_c3_portfolio_20261127/joint-query-rr.parquet) ·
[Route record](2026-11-27_codex-v7-c3-portfolio_c3-routing.md) ·
[DB record](2026-11-27_codex-v7-c3-portfolio_db-overlay.md).
