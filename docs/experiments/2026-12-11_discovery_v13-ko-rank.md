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

### 2026-12-11 · Matched TreeCross correction

**On NP500 the old +.00257 advantage of the refit falls to +.00120
with the same TreeCross columns as W1.** H1 is unchanged. The incorrect
aliases are in [the H1/NP500 archive reader](../../scripts/v11_unify/fit_eval_v11_unify.py#L339).
Both [W1 fitting](../../scripts/v13_gate/fit_eval_v13_v8contract_r2.py#L141) and
the [live merger](../../data/kaggle/casmi-v13-v8contract/scripts/v8_release/serve_v8_on_v7fix.py#L1370)
have the real input names. The packaged model required no change. Job 37975
used the weights and scorer of **each** version and the same owners and
offers within each pair. The first repair reads the missed TTA columns only
on rows already carrying a finite TreeCross score. The second allows the
TTA-only fallback on the unchanged union as in W1. Both hold the rest fixed.

| Panel and condition | TC-TTA rows | v13 RR25 | KO RR25 | Difference | KO improves / worsens RR | KO gains / loses a correct head |
|---|---:|---:|---:|---:|---:|---:|
| Eight widest H1, live FP16 archive | 863 | .788690 | .788690 | .000000 | 0 / 0 | 0 / 0 |
| H1-154 original | 0 | .557669 | .557812 | +.000144 | 4 / 2 | 0 / 0 |
| H1-154 either repair | 9,310 | .557669 | .557812 | +.000144 | 4 / 2 | 0 / 0 |
| NP500 original | 0 | .833682 | .836248 | +.002566 | 8 / 3 | 1 / 0 |
| NP500 existing coverage | 3,287 | .834682 | .836288 | +.001606 | 9 / 4 | 1 / 1 |
| NP500 union coverage | 3,784 | .835131 | .836334 | +.001203 | 8 / 3 | 1 / 1 |

The repaired shift mostly helps the parent (+.001449 vs +.000086).
Only four NP500 leaders differ between the two final versions. No inference
about the sign on new owners follows from this small, repeatedly graded set.

### 2026-12-11 · Structural bounds and a second interference check

37996 found that [partial coverage alignment](2026-12-03_v11-unify_c3-safe-architecture.md)
depends on a reference chosen across the full table. Grouping questions
by which engines tie for maximum coverage reproduces the reference and
alignment exceptions each would receive alone. On KO this changes 27,388
H1 scores and 10,099 NP scores by more than 1e−10, with one and two
different leaders. No change on the eight complete-coverage cases. Check
the matched parent and KO under this grouping before and after the same
union repair. Expect less movement on the matched delta than in each arm.
Verify primary tape owner joins directly before attributing candidate
effects. Synthetic control toggles the alignment itself. Use remaining
CPU allowance, expected 17–26 CPU-s with a 10 CPU-s floor to reproduce
the archive and grade the three masked and aligned paths, 2.8 GiB peak RSS.

### 2026-12-11 · Verified archive reader before remeasuring geometry

38005 and 38010 bound all 154 / 500 TreeCross qid and bag identifiers to the
primary variants. The qid and target joins agree on every owner. Both columns
are finite and distinct on all 19,703 / 43,359 rows with no duplicate key pair.
38006's synthetic counterexample changed two candidates' relative order when
adding an unrelated question with the opposite missing engine. Removing
partial-coverage alignment removed the coupling.

Add an opt-in two-panel corrected loader, preserving D1 and deployment bytes.
Reject missing sources, ambiguous joins, non-finite TTA exports and missing
effective engine inputs. Verify the exact two union scores from 37975, recover
the original D1 comparison by removing those two columns and repeat structural
and batch checks under each corrected panel. I expect the counts of within-
formula and scalar obstructions to move by fewer than five per panel. Target
3–6 CPU-s for fixtures, 20–40 for paired replay, 2.8 GiB process peak and
1.4 GiB anonymous. Minimum approximately 10 CPU-s and .7 GiB. The lead
approved 50 extra CPU-s if needed for this check or recovery. No outputs
written to an existing panel or changed source used by 37902.
