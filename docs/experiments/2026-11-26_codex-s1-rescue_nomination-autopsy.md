---
date: 2026-11-26
line: codex-s1-rescue
arm: nomination-autopsy
status: completed
topics: shortlist, retrieval-recall, formula-adduct, metric-key, eval-protocol
result: "Fixed K128 reserve16 recovers 55 W1 prunes and displaces 16; reserve8 gains H1 +5 and NP500 +3 with no losses. Exact widened full-shelf replay falls .71165 to .70563 strict and .68614 to .68194 disjoint; incremental nomination effect -.00195 strict."
code: scripts/iso_unified/s1_rescue.py
scratch: data/tmp/codex_s1_rescue_20261126
---

## 2026-11-26 · Population and frozen rules

The [earlier W1 recovery audit](2026-11-24_iso-unified_w1-recovery.md)
already measured 26 recoveries and 14 losses from adding the archived
forward reader to K128, with 110 of 111 cut queries retaining their
truth formula. The [fixed-slate error dissection](../../data/tmp/lead_ideas_20261126/error_dissection.md)
reports 111 strict W1 full-parent truths missing from the four-reader
neural window, 20 on NP500 K128 and 19 on H1 K128. The
[widened W1 endpoint](2026-11-26_codex-c3-rerank_widened-w1.md)
scores the complete W1 parent plus its fixed C3 actions. The 111 keys
are already present there. Measure their actual endpoint RR and remaining
perfect-ranking headroom before claiming a system improvement.

Reconstruct the exact four-reader W1 order at metric-key level. Start
from the signed current physical rows and use the archived caps and
tie rules. Retain the first appearance of the truth formula, the truth's
overall and within-formula rank by reader, and numeric margins to the
128th nomination's reader evidence. Audit publisher catalogue flags,
generation routes, missing analogs, prior feature positions, mass, adduct
sets, acquisition count, and the issued preferred formula. The parent
membership flags and generation routes distinguish a database flag from
parent availability. Popularity is measured as an associated proxy,
since the four archived nomination arms do not consume PubChem metadata.
For H1 and NP500 use their independent signed full parents and current
physical K128 slates. Preserve the historical NP500 exact draw-ordered
K64 comparator as a separate lane.

Freeze label-free W1 candidates under three alternatives before any
truth or endpoint joins. First, reproduce the known five-reader forward
union as a historical comparison. Second, reserve up to 16 tail slots
for the top challengers outside K128 by minimum per-formula rank
across the full-shelf legacy writer canonical likelihood and Omni
likelihood. Allocate these slots round-robin over the first four
formulas seen in the baseline order, and fill empty reserve slots with
the frozen baseline. Third, use the same evidence with four acquisition-
supported formula windows but protect 120 original nominees, for an
8-slot cost comparison. Reuse archived scores as an offline screen
against the current four-reader slate. The historical quartet and
forward tape have the lineage limits described in the source records.
The reserve consumes neither a held label nor a same-key analog.
Issuer eligibility and independent reader qualification are separate
checks before a serving claim.

Expect at least 106 of 111 exact formulas on current K128 and that
reader rank is the dominant gap. Predict most cut queries have little
analog or library support. Predict the 16-slot alternative recovers
at least 12 W1 misses and preserves more incumbent truths than the
24 November forward reserve's 16 evictions. Expect the complete
widened endpoint's remaining scoped headroom below .025. A new
candidate needs candidate-aware downstream scoring before it can have
an exact net issue effect.

Compute minimum is one projected keyed pass of 1.37M W1 rows,
four legacy ranks plus two rescue ranks and capped sorts, fixed H1
and NP500 parent projections and small joins, and file receipt hashes.
Estimate 60 CPU-s useful work plus 20–65 CPU-s for archival I/O,
with .9 GiB minimum resident and 2.6 GiB estimated peak anon. Use
three CPUs, 3,750 MiB cap, 220 s lease and no GPU.

### 2026-11-26 · Held CPU screen and full-shelf replay

W1 runs separately in 27159. The H1/NP500 archive binding
and reserve read initializes only their own 76,600 and 303,162
physical parent rows. Use blind v4 writer logp where available
with the same-group archived Omni likelihood. Expect at least
one equal-K reserve gain on each panel, with uncertain net
recall. Predicted held read uses 15–35 CPU-s over a 10 CPU-s
projection and sort floor, and 1.5 GiB anon over a .4 GiB
resident floor. Declare 2,400 MiB, two CPUs, 100 s.

For a direct CPU full-shelf replay, keep the signed C3 prefix
and widened 50% suffix actions at their existing absolute
slots. Reproduce each released strict per-query RR before
reading treatment arms. Compare identical DB slot modifiers
on the frozen K128 and reserve16. Within a query/formula,
reorder the selected keys using .75 standardized incumbent
score plus .25 standardized measured Kin2 likelihood. Reuse
only original key slots and leave unselected key positions
fixed. C3 formula, admission, key order and slots do not
depend on this experiment. Predict absolute strict MRR
change below .003 and a small or null difference between
the two modifiers. The work floor is one full parent
and three exact-key ordered placements over 1.37M rows,
approximately 35 CPU-s, with about 1.2 GiB necessary
resident. Estimate 45–100 CPU-s and 2.5 GiB anon. Declare
3,450 MiB, three CPUs and 160 s. This tests a frozen archive
DB modifier. A candidate-aware E2E comparison needs fresh
complete changed-bag scores.

### 2026-11-26 · Exact pruning and fixed-budget coverage

CPU 27159 reproduced the four-reader physical slice on all
2,750 rows of the query manifest. The strict 2,736- and
disjoint 1,713-query reads retain the same denominators as
the widened endpoint. The 111 strict prunes are 97 public,
11 NP and three Enveda. Of these, 33 are at least 550 Da
and 36 have a sodium acquisition. The acquisition labels
can overlap. No query has a chloride acquisition in this
set. The parent has a PubChem/COCONUT/LOTUS membership
flag for 81 and a generated flag for 97, with 68 overlapping.
These are parent rows, with mixed catalogue and generation
evidence. The same formula survives K128 for 110. The
archived preferred formula is correct for 100. Median
uncapped four-reader rank is 209, with range 129–481.

Median individual truth ranks are 144 Kin2, 147 inverse joint,
158 inverse mean and 214 candidate-safe analog. The analog
score is finite for 109 and exact-library support is empty.
The median writer rank within formula is 16.5 and 41 truths
rank in its top eight within formula. PubChem synonyms and
literature ranks have medians 43 and 38. These counts vary
across cases, and those fields have no direct weight in the
four-reader order. Their effects on the historical parent
are outside this intervention.

| Strict W1 K128 arm | Recoveries / displacements | Truths on K128 | Restricted e-m1 +2q | Restricted noprov +2q |
| --- | ---: | ---: | ---: | ---: |
| Quartet | — | 2,094 | .62957 | .56609 |
| Five-reader historical forward | 26 / 14 | 2,106 | .63210 | .56690 |
| Writer / LL reserve 8 | 37 / 8 | 2,123 | .63423 | .56778 |
| Writer / LL reserve 16 | 55 / 16 | 2,133 | .63567 | .56813 |

All arms use 349,840 strict slots. Reserve 16 gains .00610
[+.00267,+.00976] restricted full +2q. The disjoint read
recovers 43 and displaces 12, with restricted full +.00882
[+.00354,+.01434]. Reserve 8 gains .00465
[+.00179,+.00777] strict. These are frozen restricted scorer
results. No coefficients were fitted.

The widened .711652 strict and .686140 disjoint endpoint
already ranks 83/111 prunes in the top 25, including 21
first. Its scoped perfect-ranking headroom is .02774 strict
and .03487 disjoint, given unchanged other queries.
Reserve 16 reaches 55 prunes (46 public, eight NP, one E180),
including three of the 28 with zero issued RR and 18 already
at rank one. Ranking those 55 perfectly adds at most .01051
strict under unchanged other rows. Reserve 8 reaches 37,
including one of the 28 zero-RR cases. Full parent reach
headroom and restricted nomination gains are distinct.

CPU 27164 reproduced exact primary parent and nominee
rows. H1 K128 prunes 19 of 145 reachable truths across 154
queries. The truth formula survives in 18/19. Nine prunes
are at least 550 Da, three carry sodium and one carries
chloride. Median Omni rank is 206 across formulas and 203
within formula. Earlier historical Stage 1 has median rank
18 for the same 19. NP500 K128 prunes 20 of 500 with the
oracle formula retained throughout. Median Kin2 rank is
468, inverse joint 25 and writer 81. None of these misses
are at least 550 Da, 12 carry sodium and six carry potassium.
The separately archived draw-ordered K64 retains 475 of
500, missing 25 with no heavy case. One K128 miss survives
this K64 comparison due to the distinct tie and drawing rule.

Reserve 8 gains five H1 and three NP500 truths with zero
displacements. On H1 three gains are heavy and three carry
ammonium. Reserve 16 gains six and four, displacing one on
each panel. Frozen restricted H1 stage2 changes .50158 →
.51304 for reserve 8, and deployed stage2+2q .47249 →
.47955. NP500's unchanged Kin2 restricted MRR is flat
(.60023). H1 blind writer has finite scores on 105/154 bags.
The legacy writer and likelihood projections support CPU
analysis. Whole-system qualification requires an independent
lineage and acquisition audit of any promoted projection.

27159 used 25.40 CPU-s and 1.51 GiB peak anon. 27164 used
4.28 CPU-s and 1.02 GiB peak anon. Both were below the
recorded estimates because the projections and fixed rank
reductions used cached inputs. Two nomination fixture tests
passed in 27160.
[W1 report](../../data/tmp/codex_s1_rescue_20261126/w1/report.json) ·
[W1 exact-key misses](../../data/tmp/codex_s1_rescue_20261126/w1/w1-misses.parquet) ·
[Held report](../../data/tmp/codex_s1_rescue_20261126/held/report.json).

### 2026-11-26 · Full-shelf replay rejects the DB modifier

CPU 27169 reconstructed the published strict and disjoint
shelves using the 1,371,319-row signed parent source, 549
prefix routes, 822 suffix routes and the exact-key slot
assembler. Every strict query matches the released prefix
and widened endpoint RR within 1e−14. The comparison holds
the generated identities, their order, and their issue slots
fixed. Both modifiers use precisely the same 75/25
incumbent/likelihood rule in the selected formula slots.

| Full-shelf W1 | Strict, n=2,736 | Disjoint, n=1,713 |
| --- | ---: | ---: |
| Widened frozen release | .711652 | .686140 |
| Slot modifier, old K128 | .707576 | .684899 |
| Slot modifier, reserve16 K128 | .705629 | .681945 |
| Incremental nomination effect | −.001947 | −.002954 |

Reserve16 falls .006023 strict [−.008870,−.003024] and
.004195 disjoint [−.007450,−.000928] from the frozen
endpoint, with six and four top-25 evictions respectively.
Changing just the K128 roster loses .001947
[−.003460,−.000615] strict and .002954
[−.005106,−.001170] disjoint against the same modifier on
the old window. Intervals are paired by query family.

The rule moves selected key scores in 2,730 of 2,736
queries. Its 55 recovered truths lose 4.14 summed RR
against the identical old-window rule. The larger
coverage raises the restricted ceiling while the
likelihood modifier damages actual full-shelf order.
The measured negative applies to the 75/25 score-slot
rule and its archived views. The replay used 10.97
scoped CPU-s, 1.45 GiB peak anon and 0 GPU-s.
[Full-shelf report](../../data/tmp/codex_s1_rescue_20261126/full-replay/report.json) ·
[Exact per-query RR](../../data/tmp/codex_s1_rescue_20261126/full-replay/per-query.parquet).

### Rescue plan after the CPU screen

Keep the release order at .71165. Retain reserve 8 as
the lower-risk cross-panel **nomination** candidate.
It adds five H1 and three NP500 truths with no losses,
while the W1 reserve16 coverage gain warrants a separate
candidate-aware study only under a narrowly routed DB
rule. Start with a branch that protects high-confidence
incumbent orders and conditionally exposes complete
changed K128 bags to a comparative reader. Freeze its
route using score disagreement and support from an
independent admission pane. Read all held queries,
including unchanged fallbacks. Compare frozen issuance,
old-window rescoring, and new-window rescoring with
identical calibration and signed C3 actions. Use
full-shelf W1 paired gain without top-25 evictions
and independent H1/NP500 transfer as promotion tests.

Before that read, qualify exact training-role metric
keys, acquisition copies, and candidate/formula bindings
for the proposed reader and the challenger scores. The
GPU cost depends on whole changed bags, since within-bag
comparison, CountFP, and library footprints use the
same live alternative order. Bound future scoring by
a fixed prelabel route and K128. Reusing scores already
computed at serving avoids a new nomination-reader pass.
Candidate–scan geometry, runtime and physical T4 latency
remain unmeasured. No new GPU jobs ran in this arm.

### 2026-11-26 · H1 K64 sensitivity and regression

A prefix of the reproduced H1 Omni order keeps 110/145
parent-present truths at K64. Among its 35 prunes, 15 are
at least 550 Da, eight have sodium and three have chloride.
This is a prefix diagnostic under the H1 selector. The
NP500 K64 read preserves its separately archived drawing
and tie rule. Eleven targeted tests passed in 27173,
including slot conservation over strict formula units.
