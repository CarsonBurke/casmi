---
date: 2026-11-28
line: specworld
arm: analog-delta
status: stopped
result: "On 1,181 competitive W1 bags, native local shifts match a peak for 625 truths, 470 rivals and 399 both. On common directional support, truth-minus-rival advantage over mirrored shifts is +.00333 [−.00132,+.00812]. Fit and SwapGuard unmeasured."
topics: analogs, library-matching, shortcut-leakage, metric-key, training-recipe, eval-protocol, speed
code: src/casmi/specworld/analog_delta.py, src/casmi/specworld/analog_neighbors.py
scratch: data/tmp/specreader_analog_20261128
---

## 2026-11-28 · Candidate-side spectral transport

[DiffSpec](2026-11-26_codex-diffspec-align_soft-difference.md) previously used query-side
donors. It scored 742/1,713 W1 truths and added .01053 MRR to the analog baseline,
with zero full-ranker improvement. Here each candidate finds measured analogs
from its own structure. Retrieve on the signed V4 family and copy routes and
match physical adduct and collision energy. Keep retrieval and the predicted
transport fixed across the real and permuted spectra. Move measured donor
ion current across unshifted, whole-formula and projected fragment masses,
with a sink for disappearing peaks and a redistribution to candidate fragment
masses for appearing peaks. Compare peak response against an independent
acquisition-matched null bank. Learn attention over neighbours and train on
same-formula exact-key lists where the current model mines from legal
V7 and legacy, clean Writer V5 and formula-preserving graph-edit pools.

Predict at least a .10 MRR@25 gain over .45740 on the 1,181 competitive
W1-disjoint bags if candidate-side retrieval supplies local edit witnesses
across both truth and hard rival. Falsify the coverage premise first.
Compare to both frozen readers on the identical W1, NP500 and H1 bags.
Require NLL plateau, a full V4 pass within 720 s, GPU busy at least 70%,
and NP500 SwapGuard permutation MRR at most .090 and median Spearman at
most .12. Reserve temperature uses exact-key NLL and confidence describes
truth probability conditional on its presence in the slate. H2 stays sealed.

### 2026-11-28 · Retrieval coverage assay

Read the exact 1,181 W1 bags. Select the highest Forward-v4.0 scoring
drawing of each truth and its highest same-formula rival, for a maximal
incumbent-confusion comparison. Across their acquisitions count how often a
V4-admitted measured molecule exists beyond the recipient family and copy
closure at Morgan .50, .65 and .80. The smallest planned retrieval threshold
is .50 with k = 4. Match adduct, mode, CE unit and a 5-unit midpoint gap.
Acquisitions of unknown CE share an unknown-CE lane. Count coverage on
truth, rival, and both. Expect at least half the bags to admit a .50 truth
donor and fewer than half to admit one at .80. This is a structural and
condition coverage assay and has no fitted scores.

Use 4 controlled CPU slots and a 2.5 GiB cap. Expect 20–100 CPU-s and
0.7–1.5 GiB anon. The analytic floor is a single pass over 1,601,698
condition rows, one cached fingerprint gather per distinct drawing, and
an exact guarded search per distinct drawing and condition lane. Count
actual lookup rows and bank size, with zero GPU-s. The compact report
has only acquisition and candidate coverage summaries.

### 2026-11-28 · Candidate retrieval coverage

Job 29251 searched 4,869 distinct drawing/guard/condition combinations
across 5,880 candidate views. It used 28.13 scoped CPU-s with 1.22 GB
queue-measured peak anon. K4 retrieval found at least one donor on one
acquisition for these counts out of 1,181 fixed bags.

| Morgan threshold | Truth | Forward-v4.0 rival | Both |
| --- | ---: | ---: | ---: |
| .50 | 854 | 633 | 591 |
| .65 | 328 | 169 | 131 |
| .80 | 105 | 55 | 44 |

There were 504 truth bags with at least four donors on one acquisition.
Donor dose differs by candidate even after the family, copy, acquisition
and exact-owner vetoes. Use donor coverage for confidence and measure
whether its interaction with evidence still changes ranks on independent
permuted spectra.

[Coverage receipt](../../data/tmp/specreader_analog_20261128/coverage.json).

### 2026-11-28 · Local projected-shift witness

For the same K4 searches and identical physical scans, project the
prospective donor's cached fragment memberships through the partial edit
map. Count bags with at least one projected local shift supported by a
measured product ion inside 45 mDa. This is a permissive witness. A
coincidental match can pass it and an unchanged or disappeared peak can
still carry evidence when the witness is absent. Predict that at least
half the .50 truth donor coverage retains such a local witness. Reuse the
signed V4 packed molecules and shared drawn graph cache. Forecast
40–230 CPU-s with a 28 CPU-s prior search and one cached fragment index
per touched donor drawing, one peak-to-fragment match per donor
acquisition, and one partial alignment per selected pair. Use four CPU
slots, 3.5 GiB cap, 6 minutes admitted wall and zero GPU-s. Expected
peak anon 1.3–2.5 GiB with bounded projection chunks.

The first projection run, 29257, used 42.33 scoped CPU-s and about
1.5 GB peak anon. It mapped 588 of 10,270 candidate–acquisition–donor
pairs and found 250 pairs with a measured local shift. At least one
local witness was present for 62 truth bags, 41 rival bags and 25 both.
This missed the predicted 427 truth bags. The large drop precedes the
spectral match. Break down the documented graph and peak admission stages
before attributing the gap to the availability of physical edit evidence.
Repeat the same frozen assay with eviction-bounded per-drawing fragment
index reuse, explicit atom-limit checks and per-stage counters. Forecast
32–80 CPU-s, 1.5–2.3 GiB anon, four CPU slots, the same 3.5 GiB cap and
a 180 s wall limit.

[Initial projection receipt](../../data/tmp/specreader_analog_20261128/projection.json).

Job 29259 attributed 9,612 of the 10,270 rejected or accepted pairs to
a mismatch between the corpus representative's atom order and the native
packed fragments. Seventy more lacked any qualifying donor fragment
match. Every pair reaching the map was mapped. The 62-bag figure
measures that representation mismatch. Rebind the donors using the
registered packed-row drawing table and verify the complete native atom
and bond arrays before applying any fragment masks. Repeat the identical
search and witness. Forecast 50–145 CPU-s with the increased usable dose,
1.5–2.5 GiB anon, four CPU slots, 4 GiB cap and a 240 s wall limit.
The analytic floor adds one indexed packed drawing gather per unique
donor and one actual partial map per admitted pair.

[Atom-order diagnostic receipt](../../data/tmp/specreader_analog_20261128/projection-diagnose.json).

The native drawing join in job 29260 recovered all 9,612 mismatched
pairs. All 10,004 pairs with a supported donor fragment mapped.
Among them 9,748 offered a local mass shift and 4,675 matched a
physical peak. The resulting bag coverage was 625/1,181 truths,
470/1,181 rivals and 399/1,181 both. The measured truth coverage
was 625/854 of bags with a near donor, above the registered half.
Scoped work was 37.01 CPU-s with 1.37 GB peak anon. The recovered
coverage is geometry availability, with no estimate of ranking lift.

[Native projection receipt](../../data/tmp/specreader_analog_20261128/native-projection.json).

### 2026-11-28 · Direction control

Test whether these local shifts explain observed peaks beyond accidental
mass overlap. Mirror each projected shift about its measured donor peak.
Retain shifts farther than 90 mDa from the unshifted donor mass, where
both centres lie in the observed product m/z range from 1 Da to the
query precursor. Use the same matched response and donor weights for
both directions. Pool valid pairs per bag and candidate, then compare
the directional advantage for truths and rivals on their common bags.
Predict a positive truth advantage over mirrored shifts and a larger
directional contrast on truth than rival. This control concerns local
projection rather than the learned ranker or official SwapGuard.
Repeat the native projection with a second sparse match per active
anchor. Use four CPU slots, 4 GiB cap and a 180 s wall limit. The last
projection took 37.01 CPU-s. Expect 36–65 CPU-s and 1.3–2.3 GiB anon.

Job 29262 used 35.76 scoped CPU-s and 1.48 GB queue-measured peak
anon. The treatment and mirrored control use the same measured
donor, fragment assignment and query peaks. The projected direction
beats its mirror for truths by .03180 [.02755,.03611] and for rivals
by .03114 [.02630,.03638]. On the common support, the paired
truth-minus-rival difference is +.00333 [−.00132,+.00812] over 555
precursor formulas. The direction test supports some transfer of
fragment location. It leaves the mechanism's exact-key specificity
uncertain for this hard-pair roster. The experiment supplies no MRR
estimate for the learned transport.

The full fit requires native candidate and reference staging for the
signed common three-source pool. V7 condition encodings cover all four
folds. Complete matched-formula K40 nominations are present for fold 0,
while the fold 1 and 3 nomination directories contain only two parts
each. The available Writer V5 decodes are for outer W1, NP500 and H1.
The cached switch archive also requires the exact-key V4 embargo before
admission. The preflight did zero fit epochs. The learned model has no
plateau checkpoint, calibrated probabilities, GPU profile, paired MRR,
SwapGuard result or Stage-2 feature. H2 stayed sealed.

[Directional witness receipt](../../data/tmp/specreader_analog_20261128/direction.json).
