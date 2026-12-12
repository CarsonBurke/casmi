---
date: 2026-12-11
line: discovery
arm: v13-ko-rank
status: running
result: unknown
topics: decision-layer-2q, forward-model, eval-protocol, kaggle-serving
code: scripts/discovery/v13_ko_rank.py
---

## 2026-12-11 · What can change when a v13 engine improves?

[The capability audit](../v13-capability-audit-2026-12-11.md) describes the source split.
[Arm2 term attribution](2026-12-11_discovery_v13-weights.md) covers W1, and
[leader coverage](2026-12-11_discovery_release-features.md) pins the eight widest H1 runs.
Use the [37902 refit](2026-12-11_kaggle_v13-ko-refit.md) with
[the two-Forward reader](2026-12-11_kaggle_v13-no-fwd5.md) and archived inputs.
Start with the 4,166 H1 slot rows and 863 FP16 offers from 37939. Separately check
exact D1 reproduction on H1-154 and NP500 if available. These exposed tapes differ
from live inference. The eight cases overlap the larger H1 panel. Do not pool.

Keep every slot and owner. Match drawing keys from the existing store and bind
the two D1 grades to job 37902. Use cached keys only and account for any unknown
tail. No new fitting, official inputs, H2 or reserve. Measure single-engine
strict truth leaders, the surviving winners after the physical blend, and the
actual final key ranks. Do not assign an unobserved engine a loss automatically.
Partition top-one failures by availability, source arbitration, formula positions
and remaining within-source order. A sufficient obstruction to winning in the
member channel is an incompatible best formula slot under strict reordering.
For members with the correct formula slot, solve the simultaneous linear
inequalities for the full nonnegative scalar range on the fixed physical residual.
Separately bound even an arbitrary replacement residual at the fitted weight,
holding finite masks and all other features fixed. Count nontrivial aliases and
ties. Never infer a strict impossibility from an unresolved tie.

Control each path with the actual packaged functions. Remove member and hypothesis
physics separately at fixed other coefficients, trace the hypothesis and member
head distributions including mass past 25, perturb discarded features and
check whether alignment of incomplete engines can couple unrelated owners.
I predict most final losses on H1 will be within-source. At least one true
physical leader cannot become first through a scalar change, and at least one
observed formula will have exactly zero usable variance. Hypothesis-only
physics removal should move fewer winners than member physics removal.
Arm2 should be invariant to the absolute member utility given positions and
hypothesis scores. All reads are conditional and descriptive.

CPU only, 2 CPUs, cap 4 GiB and .03 CPU-h total. Synthetic tests and projected
input preflight expected 2–12 CPU-s, 1.8 GiB peak, minimum .6 CPU-s / .2 GiB for
imports and one archive projection. For the full read allow 64s, expect 12–37
CPU-s and 2.3 GiB RSS. Approximate minimum 4 CPU-s / .6 GiB for input joins,
canonical keys and one full model application. Reuse keyed slots across
controlled replays, process panels serially and reserve one corrective read.
No persistent per-owner exports. Report aggregates and bindings here.

### 2026-12-11 · Archive preflight before measuring outcomes

37969 confirmed 73,274 / 73,274 H1 and 252,878 / 252,878 NP500 spellings
have nonempty cached keys. Coverage of TreeCross and E2E-v2 differs by over
fivefold on NP500 (3,292 vs 18,321 finite rows). 37972 found a column mismatch.
The [TreeCross exports](2026-11-29_e2e-tta_v1.md) contain tc_rag and
tc_rag_stock. H1 and NP500 request tc_tta_rag and tc_tta_stock as source
names. W1 maps the real columns. The verified FP16 relay loads tc_rag directly.

Compare both the shipped parent and the refitted KO pair as archived, with
the W1 mapping restricted to existing TreeCross coverage, and with the mapping
on the same complete release/S2 top-64 union as other readers. Measure score
movement and the matched KO minus parent differences. No refitting or data
edits. I expect the partial correction to change fewer than 3% of leaders,
with a larger impact on NP500 for the second correction. The corrected bound
is still a mix of historic projections and incomplete engines. Also measure
the 8-owner FP16 pair without introducing any corrected archive values.

Preflight used 8.91 CPU-s inside Scope with 1.35 GiB anonymous and 2.76 GiB
RSS peak, the extra residency being mapped key pages released after reads.
37972 used .098 CPU-s and .087 GiB. Hold only projected columns for the
controlled comparison, release the text column after the key lookup and
reuse a single loaded panel at a time. Keep the .03 CPU-h total.
