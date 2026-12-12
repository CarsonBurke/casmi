---
date: 2026-12-11
line: discovery
arm: isomer-hard-grade
status: running
result: unknown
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
