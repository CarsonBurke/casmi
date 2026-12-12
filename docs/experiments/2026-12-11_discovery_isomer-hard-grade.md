---
date: 2026-12-11
line: discovery
arm: isomer-hard-grade
status: completed
result: "TRAIN fold 0 nearest ≥.80 on 1,032, hard .57316 vs catalogue .58866, Δ−.01550 [−.04797,.01724]. True-formula RR@25 on 18,038 hard .43607 vs .52845, Δ−.09239 [−.09749,−.08727], stratified .50879."
topics: neural-ranker, inverse, retrieval-recall, eval-protocol
code: scripts/discovery/isomer_grade_hard*.py
scratch: data/tmp/discovery_isomer_grade_20261211/
---

## 2026-12-11 · Change which negatives the fitting queries share

[38066](2026-12-11_discovery_isomer-grade.md) improved full-catalogue
RR@25 from .50233 to .52845 with sampled catalogue negatives. On 1,032
TRAIN queries whose closest rival has Morgan-2 Tanimoto ≥.80, nearest
win moved from .57703 to .58866 with uncertainty spanning zero. At ≥.65
it was essentially unchanged. A [historical experiment](2026-11-28_specworld_specreader-cross.md)
had a corresponding problem of scarce close negatives during fitting.
The exposed result suggests training closer to those mistakes. This study
is adaptive, in the same development cohort, without deployment or
leaderboard interpretation.

Freeze the same model form as the stronger 38066 catalogue arm. Change
the training contrast to close alternatives shared by each fitting formula
and random remainder. Include both score-mass-corrected stratified and
hard-exposure variants without selecting between outcomes. No answer leakage
into training or issuance. Primary comparison **hard minus 38066 catalogue,
nearest win at ≥.80**. Control the full all-query RR@25 change and the
≥.65 nearest win change. Compare stratified minus catalogue and hard minus
stratified. Reuse the exact signed fold, controls, full projection, 8,352
formula sets, 18,038 receivers and 88,171,434 score pairs per model.
All 446 misses retained, no additional keys or parameter changes.

Predict .603 nearest ≥.80 hard, .596 stratified and .657 nearest ≥.65 hard.
Expect .525 hard vs .530 stratified overall. A positive nearest change with
a positive 95% paired lower limit and at most .005 loss overall would support
this way of choosing harder alternatives. Retain matched family uncertainty,
conditional on frozen models and database, post-selection on the same
population. No use of protected answers or novelty claims.

### Compute

85 GPU-s total. The previous frozen profile used 4.15 CPU-s, with .15–.20s
per 262,144 candidates. Keep the identical graph, precision, architecture
and frozen reader here, substituting two instances of the catalogue tower.
Reconfirm the profile after the new fit under gpuscope 2 CPUs, 4G host, 7G
VRAM and 18s cap. Expect 4–8s and 1.9 GiB RSS, minimum ~3s/1.2 GiB for
authenticated loads. Full pass should require 15–30s and 2.5 GiB RSS
(.0084 CPU-h), minimum ~11 s and 2 GiB given 38064 and the same packed
23.94 GB array. Use the same 4G/7G limits and measured cap after profile.
Tests via cpujob 2 CPUs 3G 31s, .5 GiB RSS / 2–7 CPU-s, minimum .38 GiB and
~1.3s imports. Independent grade after lead GO via cpujob 2 CPUs 5G 41s,
estimated 2.4 GiB RSS / 6–18 CPU-s (.005 CPU-h), minimum 5s/1.55 GiB for
two authenticated score arrays and compact rank proofs. Use old 38066
order and count digests for full control reproduction before reading
the new aggregate. No extra physical enumeration.

### 2026-12-11 · Scorer checked before training completes

38080 passed both synthetic tests. Each checks multiple guards including
arm order, model identity, finite weights, exact control hashes, nested
eligibility and coverage. Pytest 1.78 s, .45 GiB peak anonymous.
The [issuer](../../scripts/discovery/isomer_grade_hard_issue.py) 19a38483
loads two instances of the catalogue architecture in order stratified,
hard. The [judge](../../scripts/discovery/isomer_grade_hard.py) e13c1eba
tests the matched control digest d2df5e37 for order, counts, within-formula
null, both neighborhood means and all nearest-pair means. The public
helper accepts an optional eligibility mask for independent experiments.
This test retains the original full population and does not use it.
The [fit](2026-12-11_discovery_isomer-hard-fit.md) now consumes the
signed fitting projection 3585d4de and negative support 770c0e63.
The issuer authenticates their contract, teacher rows, positive count,
pair count, model weights and producing code before any inference.

### 2026-12-11 · Authenticated profile and issue declaration

38104 fit d0d511f553c1571ec6531f7726c08f8be0a6d29997c10f29efdc612f51ea9314,
plan 17c1b387, both 1,680 steps. 38110 verified both training bindings and
all three 262,144-row windows. Their times were .224/.198/.169 s with
.050/.051/.055 s reads, 4.04 process CPU-s, peak 1.75 GiB RSS, 1.13 GiB
anonymous, 3.29/4.07 GiB device allocated/reserved. No answers or retained
scores. Use the identical path with command `issue`, cap 50s on expected
17–27s given contention on 38064. Lower admission to 3G host, 6G device
from profile and 38064 measurements. Expected peak RSS 2.46 GiB, anonymous
1.84 GiB, reserved device 4.07 GiB. No change to physical or numerical work.

### 2026-12-11 · Signed predictions

38111 sealed 444a98ab8ff6045c067f2a516db39459dcd46c9fa4f48c900fa44b15a3a6e274,
score bytes 8cffd400ea38b25e62b7f51a69a0d8ecd79679297855a2a0b46333785e632215.
Both rows covered all 88,171,434 comparisons. Same 2,540 tiles and
234,695,464 rectangular positions as 38064. The core took 12.93s with
3.96s summed reads. Process 15.74 CPU-s, 2.41 GiB RSS, 1.76 GiB
anonymous and 3.00/3.41 GiB allocated/reserved VRAM. No answers opened.

### 2026-12-11 · Paired hard-negative experiment

[38114 results](../../data/tmp/discovery_isomer_grade_20261211/hard-grade/grade.json)
SHA256 bb4e02e195f4f60d3f7f1f8aeb808685467ddb78f82d61bd8ae1c05065b40ce2.
After explicit authorization, 38114 authenticated both 38064 and 38111
tapes and exactly reproduced 38066 orders, counts, null and pair summaries.
All 18,038 TRAIN queries included with their supplied formula. The 446
missing keys receive zeros. Primary and full-population intervals use
4,096 paired family bootstrap draws conditional on these trained models.

| 38104 treatment | RR@25 | First | Recall@25 | Nearest ≥.65 | Nearest ≥.80 |
|---|---:|---:|---:|---:|---:|
| 38057 catalogue control | .52845 | .40204 | .84671 | .64854 | .58866 |
| Stratified | .50879 | .38308 | .83296 | .65224 | .57800 |
| Hard | .43607 | .32188 | .75848 | .64654 | .57316 |

Primary nearest win at ≥.80 (1,032 owners across 765 families), hard
minus catalogue −.01550 [−.04797,.01724], 143 owners improved and 158
were harmed. Stratified minus catalogue −.01066 [−.03745,.01588]. At
≥.65 (6,343 owners across 3,921 families) the changes were −.00200
[−.01385,.00992] and +.00370 [−.00557,.01280]. Mixed support
[increased fitting exposure](2026-12-11_board_isomer-hard-support.md)
to an ≥.80 rival from 389 to 3,630 owners. Neither weighting delivered
the predicted nearest improvement. The intervals still admit small effects.

Across 18,038 owners, hard minus catalogue −.09239 [−.09749,−.08727],
3,034 owners improved and 7,018 harmed. Stratified minus catalogue
−.01966 [−.02320,−.01606]. With the same mixed sample, hard minus
stratified −.07273 [−.07693,−.06846]. This last comparison isolates
the change in weights. Hard RR@25 missed the forecast by −.08893 and
stratified by −.02121. The hard loss was present across every width
stratum, with deltas −.06523 below 128 and −.09510 at 10,000 or more.

On the 1,032 closest owners, hard minus catalogue RR@25 with only nearby
rivals was −.00505 [−.02131,.01137]. With only distant rivals it was
−.10917 [−.13186,−.08924], and with both −.08361 [−.10383,−.06451].
The corresponding stratified comparisons were −.00149, −.01514 and
−.00457. Across the 12,750 owners sharing a formula, hard lost .09406
overall and .02472 on the uniform permutation control. The remaining
loss in excess over that control was .06934 (family sandwich
[.06446,.07421]). A change in the formula-wide preference for likely
structures alone does not account for the reduction in discrimination.

The evidence localizes most of this failure to overpricing the mined
structures and the loss of distant-rival ranking. Even stratified sampling
replaced up to half of each random support. Both fits shared a single
formula-level draw across epochs and used close neighbors of fitting
answers. This experiment does not separate sample diversity from changes
in the geometry of the sampled alternatives. It does not test additional
close rivals with the entire random support preserved, or a separate
conditional loss among close neighbors. On this adaptive TRAIN comparison
retain 38057 catalogue as the stronger control. No submission inference.

38114 used 5.325 process CPU-s, 2.127 GiB peak RSS and .398 GiB anonymous.
The grade output and order proof take 3,660,464 bytes. Control, two issued
tapes, grade receipts, orders, and sparse replay together total 1,420,869,451
bytes under the declared root. The matched independent controls retain access.

### 2026-12-11 · Retention after 38138

Verified the entire 38111 score tape against the archived 444a98ab receipt,
including payload digest 8cffd400, architecture, arm order and dimensions.
Verified the producer and grade links, order proof 5cbabc09 and shared
control ledger. With all reads complete, removed `hard-issue/scores.f32`
(705,371,472 bytes). The receipt, grade and top-25 orders remain. Replaying
the full score comparison requires regenerating the dense scores. The
two [matched retirements](2026-12-11_discovery_isomer-grade.md) released
1,410,742,944 logical bytes. All compact evidence verified again after removal.
