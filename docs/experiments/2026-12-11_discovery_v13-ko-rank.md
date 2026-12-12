---
date: 2026-12-11
line: discovery
arm: v13-ko-rank
status: completed
result: "KO cannot win 46/60 H1 and 49/69 NP500 same-formula member losses by scaling physics. NP500 paired gain shrinks from .002566 to .001203 after TreeCross repair and .000466 with owner-local alignment."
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

### 2026-12-11 · What the final ranker can move

**The main observable loss is the choice between members of the same
formula.** Arm1 can change that choice. It [gives each formula its existing
member slots](../../data/kaggle/casmi-v13-v8contract/src/casmi/v8_unify/replay.py#L196)
in the order of a new utility. Arm2 merges the member and hypothesis orders.
An improvement in physical evidence must first overcome the other terms of
Arm1 and win a better slot. At fixed positions and hypothesis scores, setting
all three intermediate arrays for member utility, physical score and C2 gate
to zero changed **no** final score on any of the three populations. Once
the order is decided, Arm2 has no direct use for the new member margin.
F0 values and the original S2 margin of the selected leaders still enter.

The following partitions each KO owner once. Source means the correct key
already leads one source but loses after interleaving. Formula means the
leading member slot belongs to another formula. All other within-member
errors have a candidate of the correct key at the leading formula. The
counts are identical with the missed TreeCross columns restored. H1 live8
is an overlapping, width-selected FP16 rehearsal. H1-154 and NP500 are D1
archives with 143 and 485 families, respectively. No panel receives
competition or population weights.

| KO owners | First correct | Key absent | Wrong source | Member formula | Within member formula | Within hypotheses |
|---|---:|---:|---:|---:|---:|---:|
| H1 live8 | 6 | 0 | 0 | 0 | 2 | 0 |
| H1-154 | 71 | 9 | 11 | 3 | 60 | 0 |
| NP500 | 385 | 18 | 18 | 8 | 69 | 2 |

Among 76,681 H1 rows and 253,845 NP rows, 145 and 478 owners respectively
offered a correct member. There were only **0 and 4** correct hypotheses
and **no correct inserted writes**. No duplicate issued key within an owner
was found. 38030 found zero tied member positions, within-formula member
utilities, first or 25th/26th final scores on every tape. This makes the
strict position decomposition applicable here. It cannot measure the
hypothesis route's value on absent-catalogue targets.

#### Why a coefficient sweep cannot recover most of those keys

[Arm1](../../data/kaggle/casmi-v13-v8contract/src/casmi/v8_unify/decision.py#L2098)
combines standardized S2, a .472 leader margin term, a .726–2.380 gated
coefficient on standardized C2 q, and .507417 times the standardized physical
consensus. The direct PMI coefficient vanishes because alpha_q is 1.
PMI still informs the gate. The old writer residual is identically zero on
these tapes. Both the individual engines and the consensus are standardized
within the query and formula on available listed rows, including listed
hypotheses. Unobserved rows get zero physical residual.

For a true member t to lead its formula, a multiplier w must satisfy
`w × (r[t] − r[j]) ≥ b[j] − b[t]` for every other member j, where r is
the physical residual and b the rest of the utility. The
[simultaneous interval](../../scripts/discovery/v13_ko_rank.py#L21)
allows any nonnegative w **per question** and even allows a tie. A second
bound keeps w at the fitted value and allows an arbitrary replacement for
the physical consensus on the same finite rows. Among n observed rows,
sample standardization gives squared norm n−1 before clipping. Two
observed rows can differ by at most min(8, sqrt(2(n−1))). Against a neutral
unobserved rival the limit is min(4, (n−1)/sqrt(n)). Both unobserved
gives zero. This is a sufficient obstruction. Passing it does not imply
that any particular engine could achieve the required ordering.

| Within-formula top losses | No scalar works | Of those, an engine strictly preferred truth | Fixed weight blocks even new evidence |
|---|---:|---:|---:|
| H1 live8, 2 | 1 | 0 | 1 |
| H1-154, 60, either TC mapping | 46 | 9 | 16 |
| NP500, 69, original | 50 | 11 | 3 |
| NP500, 69, corrected | 49 | 10 | 3 |

The two bounds can overlap. For each individual engine a strict win
requires observed truth and an observed alternative on that engine's own
query roster. On corrected H1/NP, 18/22 within-formula losses had such an
engine. Only 12/10 of 55/69 supported within-formula losses had the true
member strictly ahead on the actual *formula-local physical blend* against
its observed member peers. Switching only the group used to read that
blend from formula to query changed this head indicator for 0/1 cases.

#### Coverage and stages

Only 3,905 of 13,268 physically covered H1 offers and 3,695 of 18,487 NP
offers have all six engines after repair. All 863 in live8 do. Restricting
to the common keys *after* scoring gives the following strict top choices.
These are diagnostics of the observed scores, not a rerun on smaller lists.
Each question needs a common truth and a common rival. Several engines
may prefer the same truth. Joint availability excludes many losses.

| Common comparison | E2E | E2E-v2 | TC | TC-v3 | Fwd4.5 | Fwd6 | Any engine | Query physical blend |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 live8, 8 | 1 | 1 | 1 | 1 | 1 | 2 | 3 | 1 |
| H1-154, 120 | 26 | 32 | 15 | 22 | 26 | 33 | 72 | 34 |
| NP500 repaired, 389 | 224 | 217 | 179 | 211 | 208 | 219 | 313 | 229 |

In the last two rows 33/72 and 228/313 of the questions with any individual
win retained it in the query physical blend on the shared keys. The
complete ranker on its full list got 43/72 and 273/313. The blend is one
source of evidence. There is no supplied way to know which reader won.

Of 255 H1 and 1,153 NP query/formula groups with physical observations,
40 and 352 are single observations and 42 and 352 have residuals all
within 1e−10 of zero. Even a two-observation group with unequal scores
retains just direction after standardization (23 H1, 127 NP groups of
size two). Changing absolute confidence without changing direction cannot
move those standardized scores.

| Intervention at fixed other coefficients | H1 live8 ΔRR25 | H1-154 ΔRR25 | NP500 repaired ΔRR25 |
|---|---:|---:|---:|
| Remove member physics | −.156250 | −.017370 | −.004852 |
| Remove hypothesis physics | .000000 | .000000 | −.000658 |
| Choose the correct source with hindsight | +.017560 | +.070117 | +.029565 |

The last row is a conditional upper bound using within-source orders.
Removing member physics cost two correct heads in live8, two in H1 and
seven against two rescues in NP. Removing hypothesis physics changed no
head, despite changing the logits of 786, 10,138 and 10,547 listed
hypotheses respectively. Its centered correction is bounded by
3.5 × .0314785 = .110175 either way and is exactly zero on writes.
Even the bound precludes solving the two NP hypothesis-order losses
at this weight. [Arm2](../../data/kaggle/casmi-v13-v8contract/src/casmi/v8_unify/decision.py#L3167)
normalizes the first 25 rows per source. The median sum of exponentiated
scores over **all** offers is 1.00866 / 1.00801 / 1.00660. They cannot be
used as a normalized posterior over the entire list without adjustment.

#### Batch dependence and release implications

The [alignment code](../../data/kaggle/casmi-v13-v8contract/src/casmi/v8_unify/decision.py#L1225)
chooses the first highest-coverage engine over the whole input table
and skips adjustment on all ties. An unrelated owner can change which
engine acts as a reference. Grouping owners by the complete set of
coverage winners preserves both the reference and its exemptions for
each owner. Only five batches were needed on H1 and two on NP. 38013
also scored the owner with largest score shift directly, with agreement
within 1e−10 in every parent/KO, original/repaired and panel combination.

| NP500 | Parent RR25 | KO RR25 | KO − parent | KO correct heads gained / lost |
|---|---:|---:|---:|---:|
| D1 batch as recorded | .833682 | .836248 | +.002566 | 1 / 0 |
| D1, owner reference | .833897 | .835181 | +.001284 | 1 / 1 |
| Repaired, batch | .835131 | .836334 | +.001203 | 1 / 1 |
| Repaired, owner reference | .834846 | .835312 | +.000466 | 1 / 2 |

H1 changes from .557669 / .557812 to .554422 / .554566 for both mappings.
The paired difference stays +.000144. The corrected KO score changes on
27,355 H1 rows and 9,544 NP rows, moving one head on each. The FP16
rehearsal has complete coverage with identical reference sets. No observed
batch effect there. The model weights remain frozen. The comparison
does not correct other missing engines or test fresh production inference.

#### Reproduction

Use [the verified reader](../../scripts/kaggle/v13_replay.py) for this
comparison. `panel("h1")` and `panel("np500")` omit v5 by default.
`forward5=True` restores parent inputs. The reader rejects absent source
columns, duplicate or invalid keys, non-finite TC-TTA and coverage drift.
Call `score_by_owner(module, slots, bundle, sf)` with its matching
packaged module and weights from [readers()](../../scripts/discovery/v13_ko_rank_inputs.py).
The helper returns scores in input order and a group count. The pinned
training, archive and live readers have no edits. The two KO policy reads
retain 9,310 and 3,784 TTA observations. A full head comparison on
these incomplete archives remains sensitive to missingness.

Bindings use the 37902 refit c3a46ab5, model d1679ad5, base reader 6450538f,
SlotFill 89f1e233, the verified TTA digests in the reader and the 37939 live
shard inputs. The printed slot, key and target fingerprints start with
fb3f4707 (live8), d6d50de8 and 57ff9ee9 (D1), e84dc6f0 and 92f3430d
(repaired). The ranker never receives the cached key or target table.
Exact top-25 sorting breaks ties by raw ik14 and pays canonical keys once.
The diagnostic writes no per-owner file.

```sh
scripts/host/cpujob --threads 2 --mem 4G --time-limit 64s --name v13-ko-pair -- env CUDA_VISIBLE_DEVICES= POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m scripts.discovery.v13_ko_rank_inputs
scripts/host/cpujob --threads 2 --mem 4G --time-limit 64s --name v13-ko-rank -- env CUDA_VISIBLE_DEVICES= POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m scripts.discovery.v13_ko_rank
scripts/host/cpujob --threads 2 --mem 4G --time-limit 64s --name v13-ko-corrected -- env CUDA_VISIBLE_DEVICES= POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m scripts.discovery.v13_ko_rank --corrected
scripts/host/cpujob --threads 2 --mem 4G --time-limit 64s --name v13-ko-tests -- env CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_v13_ko_rank.py tests/test_v13_replay.py
```

Jobs 37975 / 37996 / 38013 used 23.79 / 21.40 / 40.03 process CPU-s with
2.76 / 2.77 / 2.59 GiB peak RSS and 1.33 / 1.39 / 1.37 GiB peak anonymous.
The final helper reuses the corrected KO scores in the paired check.
38026 independently reproduced the two corrected KO scores and isolated
scores from the default loader on the full panels (15.58 CPU-s, 2.67 GiB
RSS, 1.38 GiB anonymous). 38030 verified ties (12.32 CPU-s, 1.88 GiB RSS).
Five focused fixture jobs culminated in 38024 passing 17 tests at .48 GiB
anonymous. The preflight cost includes mapping existing key pages, so RSS
was above the prediction when projections coexisted with mapped indexes.
No new cache records, GPU work, uploads or reserved panels.
