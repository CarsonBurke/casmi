---
date: 2026-11-27
line: codex-v7-c3-portfolio
arm: db-overlay
status: completed
result: "No W1 +2q change on 1.37M rows, H1 Stage 2 −.00071, NP500 .64772 right with swap .10139 above .100 and rho .100."
topics: neural-ranker, eval-protocol, metric-key, shortlist, shortcut-leakage
code: scripts/v7_c3_portfolio/db.py
scratch: data/tmp/codex_v7_c3_portfolio_20261127/db
---

## 2026-11-27 · Guarded fixed-shelf DB overlay

The [four-engine regime replay](2026-11-26_codex-4eng-regime_physics-fusion.md)
lifted H1 Stage 2 to .52077 with a mixture that also considered
the writer. Its full W1 +2q did not improve and the overall mixture
failed NP500 swap. Test the requested writer-free trio as a new
arm. Bind E2E v7, final TreeCross v4-dualbi, and Forward-v3.1 native
peak on exact native drawings and acquisitions. Use no-library v7
on W1 and NP500 and the signed v7 H1 R25 archive on H1. Report the
H1 library asymmetry. Extend the registered TreeCross copy veto to
the full W1 population and reuse the NP500 right/swap query and
source-acquisition masks. This is measured positive eligibility
scope, with external H1 copy and negative roles unresolved.
TreeCross v5 step 12081 completed but its archived swap .10289
misses the .100 standalone promotion bound. Freeze v4 before the
overlay and record the v5 gate as archive evidence.

Use all 1,371,319 parent rows and 2,750 W1 queries. Reproduce exact
archive +2q metric-key reciprocal ranks before testing an overlay.
Predict on each whole-family fold with nonnegative weights on the
quarter-simplex, including the pure-head controls. Train W1 on
its other strict families and report 2,736 strict and 1,713
copy/identity-disjoint. Fit weights on standalone native MRR then
fit a nonnegative incumbent residual in {0,.125,.25,.5,1} on
the other four families. W1 primary comparator is its intact +2q;
report Stage 2 and H1 release +2q separately. Leave unsupported
rows bitwise unchanged. Supply an exact keyed candidate score
overlay for combination with frozen C3 selection.

NP500 uses the archived K64 tables and matched historical swap,
with Kin2 a comparator only. Quote all 500 queries. Remove fit
rows whose physical scans overlap the held fold in either lane
and floor each head's query standard deviation at the median
right-training spread shared between lanes. Select from choices
with training swap <=.098 and median rho <=.23. If none, use the
lowest-swap arm descriptively. Use final held swap <=.100 and
rho <=.25 as hard gates. Pure and overlay reads use expected-tie
MRR@25 with metric-key maximum and paired family resampling.
Predict W1 +2q within .003 of baseline, positive H1 raw Stage 2
lift <.02, and a better NP500 gate outcome than the four-head
mixture, with at least .60 right MRR.

CPU only, 4 slots, 5 GiB inclusive, 480 wall-s, peak anon 1.5–2.4 GiB.
Estimate 60–200 CPU-s. Analytic floor 26 CPU-s and .8 GiB anon for
one verified pass over the frozen archives, one canonical grouping
per slate, and fixed weight/overlay grids. No peak reprocessing.
Tiny unit tests bind aliases, neutral-missing overlays and guard
selection under 15 CPU-s and one slot before the replay.

### 2026-11-27 · Result

| Comparator or diagnostic | Archive | Overlay | Paired lift [95% family CI] |
|---|---:|---:|---:|
| W1 strict +2q, 2,736 queries | .65619 | .65619 | 0 [0, 0] |
| W1 disjoint +2q, 1,713 queries | .61066 | .61066 | 0 [0, 0] |
| W1 strict raw Stage 2 | .63793 | .63804 | +.00011 [−.00281, +.00288] |
| W1 disjoint raw Stage 2 | .59447 | .59292 | −.00155 [−.00474, +.00162] |
| H1 K128 Stage 2, 154 queries | .50158 | .50087 | −.00071 [−.00629, +.00338] |
| H1 K128 archive release +2q | .47249 | .46663 | −.00586 [−.01603, +.00210] |
| H1 >=550 Da Stage 2, 49 queries | .55074 | .54834 | −.00240 [−.01124, +.00415] |

W1 reproduced every strict query's archive +2q reciprocal
rank. All five folds chose zero residual on the primary
comparator and all 1,371,319 issued DB scores equal that
parent. Strict and disjoint standalone neural MRR were
.36850 and .36418. The three-head H1 ensemble reached .21814
without the incumbent, compared with .21063 E2E v7, .20295
Forward and .12906 TreeCross. The previous .52077 result
used a different four-head arm including the writer.

NP500 right MRR was .64772 versus .62536 E2E, .57976
Forward, .52469 TreeCross and .60045 archival Kin2.
Held swap was .10139 and the median Spearman was .100
over 425 usable queries. One fold had no feasible train
weights and selected the minimum-perm arm, Forward alone,
with train swap .10070. The hard swap gate fails. The
v5 archive also failed its standalone .100 swap gate.
The native W1 positive-copy veto masked TreeCross for
70 of all 2,750 queries, including the previously audited
12 disjoint cases. NP500 masked three right and seven
swap queries, the latter including affected source
acquisitions. H1 has zero registered matches and its
external copy scope remains unresolved.

CPU 27444 took 13 wall-s and 10.24 inner scoped CPU-s,
with 1.20 GiB peak anonymous and 1.82 GiB including page
cache, below the 5 GiB inclusive declaration. Three
targeted fixtures passed. The full W1 overlay is 42 MiB
and carries `qid,bag_id,ik14,key,formula,is_true,parent_score,db,db_score`;
the last two columns carry identical values for the joint
reader and public output names, respectively. H1 and the
two NP500 lane tapes preserve the same drawing identity.
The report seals each tape, the per-query folds and scope,
and the scorer ancestry.

[Signed DB report](../../data/tmp/codex_v7_c3_portfolio_20261127/db/report.json) ·
[W1 parent and overlay tape](../../data/tmp/codex_v7_c3_portfolio_20261127/db/w1.parquet)
