---
date: 2026-11-26
line: codex-frontier-autopsy
arm: frozen-frontier
status: completed
result: "Four-engine NP500 .63954 with swap .10439 fails. W1 noprov +.02241, full_2q +.00000, H1 stage2 +.01295. Shared Top-5 misses 29/57/34 concentrate on same-formula rivals with excess unexplained TIC."
topics: neural-ranker, eval-protocol, metric-key, shortlist, shortcut-leakage, forward-model, np-chemistry
code: scripts/frontier_autopsy/run.py
scratch: data/tmp/codex_frontier_autopsy_20261126
---

## 2026-11-26 · Four-engine fusion and failure attribution

The preceding [reservation audit](2026-11-26_codex-s1-rescue_nomination-autopsy.md)
distinguishes native shortlist misses from truths already ranked
on the intact W1 full shelf. The [DiffSpec read](2026-11-26_codex-diffspec-align_measured-shift.md)
shows that wider weak molecular evidence can improve an
analog channel without moving the strong ranker. The older
[near-rival budget](2026-11-26_path-ion-v2_gap-diagnosis.md)
found heavy truth-formula errors even when a truth was
already nominated. This audit asks how many such errors
remain shared by four different physics and generative readers.

Freeze 154 H1 K128, 500 NP500 right and 500 historical K64
swaps, and the 1,713 W1 guarded/disjoint query roster, with
both its native neural window and its full archived candidate
lists. Read the completed E2E v7, TreeCross v4-dualbi,
Forward-v3.1 native peak and analog_v4_24k score rows only
when their physical candidate and acquisition roles agree.
Record every missing or unsupported scoring lane and actual
lineage/guard limits. Use writer canonical log probability
as its primary issued reader and keep PMI as a diagnostic
when bound on all applicable lanes. Use no catalogue or
legacy Forward-v2 features in the learned neural-only arm.

Compute within-query Spearman on finite common candidates,
after keeping one highest-scored drawing per normalized
metric key and engine. Report median, IQR, mean and usable
query/row counts. Reject a constant input vector. Preserve
native zero-truth and unsupported-score queries in all
primary MRR denominators. Correlations on common candidates
measure score agreement and do not establish statistical
independence or equivalent observation inputs.

Standardize each engine among its finite rows in a query
then assign missing engine contributions neutral zero.
The ensemble abstains if all four engines are missing.
Fit exact MRR@25 over the 35 strictly positive weight tuples on
an eighth-simplex (ordered four integer weights >=1 summing
to 8) on the other four whole-family folds. Use archived
family folds if closed and complete; otherwise use the
registered deterministic balanced whole-family split.
On NP500 constrain the other four families' permutation
MRR to <=.100 with exactly the same weights as right.
If a fold has no feasible choice, report it and take the
minimum perm arm for a descriptive read. The held OOF
swap gate uses the unrounded complete lane result. Apply
the chosen blend to the held native candidate list, and
also fit a nonnegative scalar increment on the other four
families over the deployed arms. Scalar grid 0, .125, .25,
.5, 1, 2 and 4 atop within-query standardized incumbents.
Replay W1 full, noprov and full_2q on the full shelf with
zero neural increment on rows without native evidence.
H1 stage2 stays on the same issued K128 panel. Record
native-slate comparator parity before interpreting shelf
effects. Use paired family-bootstrap intervals.

Use all four finite truth scores to define competitive
shared failures. Require at least one or at least five
distinct metric keys strictly above truth in every engine
for the Rank-1 or Top-5 counts, respectively. Report
unissued truth, partial truth-score support, single-head
reach, tie-aware MRR and the per-query best-of-four oracle.
Track how many shared misses involve the same blocker in
multiple heads. Choose the consensus blocker with the most
strict outranks, then the highest mean within-engine rank
percentile among the four scores, with drawing ID tie-break.
Use the same selection for controls that did reach truth.
Read native incumbent blockers separately. Stratify both
failures and denominators by truth/blocker Morgan >=.70
and same formula, mass >=550, recorded native carrier
including Na/Cl and polarity, one/multiple scans, no CE,
and archived catalogue count gap. Use existing native
fragment support to measure where raw observed intensity
matches only the truth, only the blocker, both or neither,
with uncertainty and the actual support/cap coverage.
A two-cut envelope and observational acquisition metadata
supply candidate explanations and can rule out some causes;
they do not determine causal identifiability on their own.

Predict the neural ensemble ranks best or close to best on
NP500, with a smaller H1 gain. Expect a larger apparent
increment over W1 noprov than over full_2q. Expect one or
more pairs of engines above median .45 Spearman, especially
readers that share graph or spectral inputs. Predict more
joint failures in heavy H1 or W1 far/low-coverage chemistry,
and measurable unique-intensity support in some scored
near-isomer failures. Power depends on common finite
support, so report finite share and case controls.

All computation is CPU-only. Analytical minimum is a single
pass over the authoritative score and acquisition tables,
one canonical key factorization per slate, exact score grid
evaluations over fixed row arrays, physical support only on
the selected consensus truth/rival pairs, and no new graph
or peak stores. Forecast 140–460 CPU-s (minimum 95), 1.5–
3.5 GiB peak anonymous (minimum 1.1), under 6.5 GiB including
mmap/reclaimable pages, four cores and a 770 wall-s limit.
Use targeted in-memory ranking fixtures for aliases, weights
and permutation embargo, under 15 CPU-s and 1.5 GiB.

### 2026-11-26 · Available comparator roles

Use matched blind canonical right and swap scores from the
analog_v4_24k checkpoint on NP500, so reference context policy
is identical across both spectra. Retain the context-on right
read as a diagnostic and use the context-on archived score on
H1/W1. H1 writer scores were produced on a 105-query
truth-formula view. Preserve unscored edges and distinguish
them from all-four ranking failures. No signed deployed NP500
stage2 score tape is available on this K64 slate. Use Kin2 as
its archival reference, never as a component of the ensemble.
Run targeted ranking and physical fixtures with one CPU and a
1.5 GiB cap, under 15 CPU-s and 60 wall-s.

### 2026-11-26 · Physical release path binding

CPU 27248 passed five focused ranking and peak fixtures. Job
27251 stopped during input validation, before opening a panel
for fusion. The Forward-v3.1 score receipt points to a different
fit guard digest than the older PathIon carrier-only guard.
Resolve the exact v3.1 guard and endpoint by digest. Keep all
held key, candidate, acquisition and rank assertions. Keep the
original resource budget for the corrected read.

### 2026-11-26 · Writer fit-role scope correction

CPU 27252 passed the corrected Forward-v3.1 source and both
NP500 bindings, then identified W1 truths outside the writer's
explicit C3 blocklist. Inspect the signed actual measured,
synthetic-eligible and formula-prior-eligible writer inputs.
NP500 and H1 have zero eligible truth identities. The full W1
roster has eligible synthetic and prior identities despite
zero measured-positive overlap. Those are eligibility counts,
since actual draw IDs were not recorded. Quarantine affected
writer scores in the primary read and preserve all 1,713
query denominators, with a writer-clean subpopulation read.
Never use the quarantined archive score to fit or rank.
This makes W1 a guarded available-head experiment, with
four engines where all four scores are admissible. Masking
uses an audit truth key and is an evaluation scope, not a
deployment routing rule. Keep the signed fit/score checks
and resource budget unchanged for the retry.

Job 27254 then located the missing normalized v13 prior array.
Its producer record is retained but the bulk artifact is absent.
Use the registered normalized W1 prior audit and the signed prior
tail, instead of rebuilding the 8.38M-row index. For NP500 and H1
use a bounded same-formula projection and the shared exact-key
alias check. Scope and masking rules stay as registered. The
same cap and attempt limit bound the corrected run.

Job 27255 stopped on a normalized NP500 writer fit-eligibility
match that the initial raw-key check missed. Apply the same
eligibility quarantine uniformly to all panels, using the
same NP500 identity mask on right and swapped rankings. Keep
the unmodified scores for coverage accounting only. Rank
each frozen slate on its available held engine scores. No
query will leave the declared primary denominators.

### 2026-11-26 · Preserve completed lanes and correct H1 bag identity

CPU 27256 sealed NP500 and all W1 scores and case reads. H1
physics then rejected the archived graph projection because
an additional ABSENT variant shares candidate drawing IDs
with the primary acquisition bag. Bind exact bag plus query
plus drawing, which preserves the separate physical rows.
Resume only the incomplete H1 ranking and physics lane after
checking the signed completed output digests. A complete
integrity pass remains required for source data. Forecast
15–45 CPU-s, four cores, peak anonymous <=2.5 GiB, 5 GiB
inclusive and 240 wall-s.

Job 27258 stopped because the continuing TreeCross train replaced
its live config. Freeze the verified original step-9212 config
and checkpoint under the experiment root. The restored config
must match the earlier release digest exactly; do not read slice
2 state. Rerun the same incomplete H1 lane and binding check
within the same 5 GiB and 240 wall-s cap.

### 2026-11-26 · TreeCross copy and normalized-key eligibility check

Verify the actual measured TreeCross role, which selected
corpus rows by raw structure key and an S1-P owner veto.
Reconstruct the signed active spectrum and multi-owner formula
counts from its original physical ordinal tape. Compare the
normalized owners to each panel's truth keys and check positive
scan membership in the broader V4 veto. Attribute only
panel-bound copy witnesses, including the registered W1 roots
and separately audited W1 mirror-detail rows, to specific
queries. Treat remaining V4 overlaps as a difference in embargo
scope. NP500/H1 external queries without mapped corpus roots
retain that coverage limitation. Expect some broad V4 overlap
and fewer direct held-query overlaps.

Estimate 18–54 CPU-s, minimum seven, 1.3–1.9 GiB anon with
a .60 GiB resident floor, 3.5 GiB cap, two threads and
120 wall-s. Zero GPU. This eligibility audit does not infer
which rows actually appeared in stochastic train batches.

### 2026-11-26 · Enforce verified TreeCross eligibility veto

Job 27260 reconstructed no corrected exact held truth owner
among eligible positives. It identified 5 W1 queries with
active acquisition-copy roots, and 5 in a separately signed
older witness audit (8 in their union). NP500 showed nine
eligible scans intersecting registered truth-owner roots, and
H1 had no corresponding registered exact owner. The broad V4
veto intersects 45,048 eligible TC scans; this is a difference
in closure scope. It is not assigned wholesale to individual
panel queries.

Extend the lookup to exact query IDs bound by the NP500 and W1
truth-owner roots. Quarantine TreeCross on the union of
panel-specific known positive-eligibility witnesses. Also
quarantine either affected head on an NP500 swap when the
supplied acquisition originates from one of that head's known
fit-eligible true queries. Retain all primary query and fold
denominators. This is conservative with respect to eligibility.
External H1/NP500 acquisitions and all TreeCross negative
roles remain outside the positive-copy audit.

The added root projection uses the same 3.5 GiB, two cores,
120 wall-s and zero GPU. Repeat the complete ranking/physics
reader with the same grid and masks, 6.5 GiB inclusive, four
cores and 600 wall-s. Last completed data paths required 53
plus 21 wall-s, so forecast 60–125 CPU-s and 1.3–2.2 GiB anon.
Expect small changes and no reversal of the W1 full_2q or
NP500 permutation gate. Save both the original and corrected
receipts because the exact qid roots were established from the
original bound panel read.

### 2026-11-26 · Bound archives and exposure accounting

The final read keeps every query: 500 historical NP500 K64,
154 H1 K128 and 1,713 W1 disjoint. W1 uses the archived
five-family fold map; NP500 and H1 use the deterministic
five-fold family split. The W1 native neural window and all
853,685 full-shelf rows have exact query and candidate key
bindings. The latter retain their incumbent score if outside
the scored window, up to the within-query affine conversion
used for addition. NP500 has no matching deployed Stage-2
score archive, so Kin2 is its scoped reference. NP500 writer
canonical uses blind context in both lanes. H1's context-on
writer archive has scores for 105 of 154 queries, with finite
truth scores in 87. H1 and W1 use the native context-on score.

The writer held-measured checks found zero exact fit positives
on these panels. Its synthetic and formula-prior exclusion
is narrower. The formula-prior role could admit 52 NP500 and 786
W1 target keys, including 51 and 393 respectively also eligible
for synthetic fit. H1 has no identified writer role eligibility.
The primary read masks this writer evidence uniformly for
right and perm target keys and also masks relevant held-fit
source acquisitions on the NP500 swap. This is eligible-role
accounting because actual stochastic draws were not logged.
On W1 the remaining writer-clean roster is 927 queries, with
389 E180, 60 NP and 478 PubChem. The reported primary
denominator remains 1,713.

CPU 27261 sealed the TreeCross registered copy-root join,
with exact positive eligibility zero on corrected keys.
It found 9 eligible scans bound to 3 NP500 queries and 44
bound to 12 W1 queries. H1 has no known registered-root
overlap. Earlier W1 active/older known copy witnesses are
within the 12-query set. Primary replay masks those roles,
also excluding the affected NP500 swap source acquisitions.
This closes registered positive matches only. NP500/H1
external copy origins and TreeCross negative or exact
draw membership remain unverified. The four archives
have different lineage guard scopes and should not be
treated as uniformly certified zero-exposure.
[Original scoring read](../../data/tmp/codex_frontier_autopsy_20261126/read/report.json),
[TreeCross copy-root receipt](../../data/tmp/codex_frontier_autopsy_20261126/treecross-copy-veto.json).

### 2026-11-26 · Family-OOF result

| MRR@25 | NP500 K64 | W1 disjoint | H1 K128 |
|---|---:|---:|---:|
| E2E v7 | .62536 | .39064 | .21063 |
| TreeCross v4-dualbi | .48695 | .22293 | .10279 |
| Forward-v3.1 peak | .57976 | .28339 | .20295 |
| analog_v4_24k canonical | .45448 | .16293 | .09407 |
| Four-engine OOF | **.63954** | **.44617** | **.22750** |
| Per-query best engine, label oracle | .77348 | .50089 | .35372 |
| Kin2 / W1 full / H1 stage2 | .60045 | .59447 | .50158 |

The pure neural blend exceeded the strongest individual engine
by .01418 on NP500, .05553 on W1 and .01687 on H1. On NP500
all five training folds had a feasible swap weight, each chosen
at .09798–.09989, but held swap was **.1043867**. It fails the
.100 gate. Standalone held swap MRR was .09609 E2E, .09878
TreeCross, .09436 Forward and .12689 writer. The original
writer-role-only quarantine gave .63398 right and .10638 swap.
On W1 and H1 a comparison of native neural MRR with the
incumbent also reflects the latter's wider score coverage.

| Full-slate or fixed-K128 OOF lift | Archive | Plus four | Paired difference [95% family CI] |
|---|---:|---:|---:|
| W1 disjoint noprov | .47875 | .50115 | +.02241 [+.01342, +.03159] |
| W1 disjoint full | .59447 | .59645 | +.00198 [−.00231, +.00618] |
| W1 disjoint full_2q | .61066 | .61066 | .00000 [.00000, .00000] |
| H1 stage2 | .50158 | .51453 | +.01295 [+.00432, +.02385] |
| H1 release stage2+2q | .47249 | .46536 | −.00712 [−.02054, +.00537] |

Every W1 full_2q fold chose zero increment. W1 noprov
weights were all 2.0 and the H1 stage2 weights all .5.
The gains are conditional on the archived scores, the
query-specific exposure masks and the selected weight grids.

Median within-query Spearman on common finite normalized keys:

| Pair | NP500 right | W1 native | H1 |
|---|---:|---:|---:|
| E2E / TreeCross | .381 | .521 | .342 |
| E2E / Forward | .700 | .783 | .581 |
| E2E / writer | .277 | .282 | .181 |
| TreeCross / Forward | .414 | .605 | .366 |
| TreeCross / writer | .299 | .250 | .096 |
| Forward / writer | .278 | .179 | .033 |

| Reference | E2E | TreeCross | Forward | Writer |
|---|---:|---:|---:|---:|
| NP500 Kin2 | .535 | .318 | .550 | .204 |
| W1 noprov | .741 | .561 | .789 | .249 |
| W1 full | .658 | .503 | .720 | .266 |
| W1 full_2q | .593 | .518 | .590 | .663 |
| H1 stage2 | .409 | .277 | .464 | .220 |
| H1 release stage2+2q | .322 | .212 | .292 | .662 |

E2E and Forward agree most across all three native windows.
The writer is the least correlated engine with the other
engines, yet it has .663 correlation with the two-query W1
incumbent on their common rows. Agreement does not identify
causes of the zero full_2q lift. The signed panel receipts also
give the NP500 permutation correlations and every pair's
IQR, mean and common-key denominators.
[Copy-qualified report](../../data/tmp/codex_frontier_autopsy_20261126/copy-qualified/report.json).

### 2026-11-26 · Shared failures on comparable truths

| Coverage or failure | NP500 | W1 disjoint | H1 |
|---|---:|---:|---:|
| Native truth issued | 475/500 | 1,183/1,713 | 126/154 |
| Truth scored by all four | 419 | 460 | 87 |
| All four strict Rank-1 misses | 103 | 180 | 68 |
| All four strict Top-5 misses | 29 | 57 | 34 |
| Same-formula consensus blocker among strict Top-5 misses | 29/29 | 55/57 | 33/34 |
| Consensus blocker strictly above truth in all four | 24/29 | 44/57 | 21/34 |
| Truth has fewer PubChem synonyms than consensus blocker | 7/29 | 17/57 | 2/34 |

No single top blocker was shared by all four heads in any of the 120
shared Top-5 misses. The selected consensus can still be
above the truth in several or all heads. The 25 NP500, 530
W1 and 28 H1 absent native truths are outside this ranking
diagnosis. Per-query tables retain candidate reach, evidence
missingness and best ranks; pair tables identify the true
drawing, consensus blocker and archived incumbent blocker.

Each numerator below is a strict shared Top-5 miss and
each denominator is a jointly scored truth in that stratum.
The close/far rows require a same-formula consensus with
measured Morgan R2/2048 Tanimoto. Some otherwise comparable
queries have no scored rival. Carrier presence can overlap.

| Stratum | NP500 | W1 disjoint | H1 |
|---|---:|---:|---:|
| Same formula, Tanimoto >=.70 | 6/87 | 22/183 | 10/26 |
| Same formula, Tanimoto <.70 | 23/328 | 33/269 | 23/59 |
| Mass >=550 Da | 15/144 | 24/141 | 13/25 |
| Mass <550 Da | 14/275 | 33/319 | 21/62 |
| Sodium | 17/143 | 11/71 | 8/16 |
| Chloride | 0/3 | 0/3 | 5/8 |
| Negative mode | 4/118 | 23/153 | 16/36 |
| Single scan | 7/122 | 27/154 | 0/0 |
| Multiple scans | 22/297 | 30/306 | 34/87 |
| No recorded CE | 14/262 | 29/204 | 34/87 |
| Some recorded CE | 15/157 | 28/256 | 0/0 |

All 154 H1 queries lack recorded CE. 153 are multiscan.
H1 sodium and chloride counts are small. Single-scan
W1 queries show more shared misses than multiscan queries,
and heavy W1/H1 are elevated. Severe misses are widespread
among far same-formula rivals. NP500 close pairs were more
likely to lose Rank 1, 36/87 versus 67/328, with similar
Top-5 miss rates. Across severe misses, median truth-minus-
blocker PubChem synonym gap was +9, 0 and +5 in NP500, W1
and H1. It is harder to explain the common failures by a
shared preference for more popular rivals.

### 2026-11-26 · Peak evidence and next discriminating read

For each physical truth/blocker pair, the scan-level sum
uses original linear product-ion TIC and gives scans equal
weight. Broad support is native 30 ppm/.003 Da and tight support
is 5 ppm/.001 Da. The native fragment envelope includes
monoisotopic carrier/H/water items and its fragment cap.
A bright truth-exclusive peak is at least 5% of the scan
base peak. Comparisons use the consensus same-formula pairs.

| Product signal | NP500 | W1 disjoint | H1 |
|---|---:|---:|---:|
| Broad unexplained TIC, strict shared Top-5 miss | 41.8% | 19.2% | 29.3% |
| Broad unexplained TIC, other matched pairs | 17.0% | 13.5% | 17.6% |
| Broad shared TIC, strict shared Top-5 miss | 47.2% | 78.7% | 69.2% |
| Broad shared TIC, other matched pairs | 77.8% | 85.2% | 81.5% |
| Tight shared-only support in severe misses | 11/29 | 28/55 | 14/33 |
| Tight bright truth-exclusive peak in severe misses | 11/29 | 7/55 | 6/33 |
| Tight mean truth-exclusive / rival-exclusive TIC | 1.34% / 2.04% | .25% / 1.03% | .22% / 1.07% |
| Truth or blocker fragment status truncated | 3/29 | 11/55 | 3/33 |

A missing discriminant is likely the structure-dependent
relative yields of ions available to both drawings. In the
22 close W1 misses, 15 have tight shared-only support and
mean tight truth-exclusive TIC is just .043%. In six close
NP500 misses, four have tight shared-only support and one
has no tight support on either side. Far rivals still fail
frequently, especially when retained observed intensity
falls outside the current envelope. A second plausible
missing input is calibrated attribution of those peaks to
ion carriers or multistep products. The evidence does not
establish which process made any particular unexplained
peak. Truncation and PubChem synonym advantage each apply
to a minority of the severe same-formula pairs here.

A decisive follow-up holds candidate formula and physical
scan fixed. Compare observed shared-ion ratios and absence
across available same-adduct repeats against a model that
only has fragment existence, then add supported carrier or
multistep product evidence as a separate arm. Measure
strict pairwise reversal and NP500 swap while retaining the
full panels, with heavy and no-recorded-CE H1 as predeclared
strata. The fixed pair tapes make that a direct comparison
of physical discriminants across the existing model misses.

[NP500 cases](../../data/tmp/codex_frontier_autopsy_20261126/copy-qualified/np500-table-pairs.parquet),
[W1 cases](../../data/tmp/codex_frontier_autopsy_20261126/copy-qualified/w1-disjoint-pairs.parquet),
[H1 cases](../../data/tmp/codex_frontier_autopsy_20261126/copy-qualified/h1-k128-pairs.parquet).

CPU 27262 completed the corrected replay in 102 job wall-s,
54.9 CPU-s, 1.51 GiB scoped peak anonymous and 6.18 GiB
including mmap pages against the 6.5 GiB cap. Queue accounting
recorded memory reclaim and an observed 1.19 peak CPUs.
The physical audit matched all 962
selected consensus pairs (415 NP500, 460 W1, 87 H1). No GPU
work was submitted. CPU 27248 passed five targeted ranking
and physical binding fixtures.
