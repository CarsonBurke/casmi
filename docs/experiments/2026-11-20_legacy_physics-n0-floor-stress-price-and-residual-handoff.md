---
date: 2026-11-20
line: legacy
arm: physics-n0-floor-stress-price-and-residual-handoff
status: legacy
result: 1% floor stress would change c2 input on 969/1,000 Enveda-180, 205/250 NP, 911/1,500 public (priced only); coverage-feature residual RR@25 .589993 vs zero arm .590814 vs .510 .590840, paired -.000822 [-.0026,+.0006]: retain .510
topics: decision-layer-2q, forward-model, speed
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 20432 at b2b89c7b
---
### Physics · N0 floor stress price and residual handoff

The 1% stress inventory uses exact native scan positions and applies
its hypothetical cutoff relative to each scan's own stored base peak
before the unchanged reader cap. Of the 2,750 eval queries, the
c2 input would change on 969/1,000 Enveda-180, 205/250 NP, and
911/1,500 public. Placeholder changes are 385/400. Across both
panels the affected candidate exposure is 1,544,755 c2 rows.
Of 4,420,017 archived step-4737 views, 3,186,250 are affected.
The placeholder adds an upper bound of 579,000 affected views
and 606,500 native reference views. These are exposure counts.

Projected c2 dual-pass service is ~248 GPU-s at the earlier eval
rate; a conditional-only read can skip the unchanged prior.
The f0 same-shape price based on the registered production profile
is ~181 device-s and ~707 s throughput occupancy, including the
placeholder reference. The newer f0fast wrapper benchmark makes
that earlier occupancy anchor conservative. It does not price the
missing frozen W1 input replay, which also needs affected inverse,
fwd-v2/readout and analog features. The visible placeholder provides
the archived 400×500 rank roster and c2 rehearsal, not a complete
cache of those perturbed feature values. The lead declined the
full score read and directed the next test to the corrected
fixed-slot residual Judge. No score perturbation ran.

Inventory cost .401 CPU-s and .256 GiB scope anon; projected
reader work calculation used .006 CPU-s/.026 GiB anon. Zero GPU.
[N0 exposure](data/tmp/physics_20261119/floor_n0/scope.json) ·
[Reader price anchors](data/tmp/physics_20261119/floor_n0/price.json).

**Residual Judge coverage input.** The corrected threshold-loss roster
has 922,852 movable rows in 2,744 queries and 2,242,332 views over
6,749 exact scans, with 353,527,372 stored candidate–peak cells. All
but 11 rows have complete registered fragment enumerations. The row
and fold binder used .969 CPU-s and .667 GiB anon. Anonymous peak was
.067 GiB above forecast while retaining the projected slot and
fragment joins. No candidate slots or formula folds changed.

The first input is eight pooled fractions, for any compatible
fragment and independently for intact, hydrogen-transfer and
water-loss families. Each family uses uniform peak weight and
strictly rank-invariant intensity weight, including tied midranks.
Every stored peak enters, with the upstream corpus maximum of 512
retained. The theoretical ion-validity ceiling is unchanged. This
tests candidate/scan peak coverage without storing a billion expanded
edges. It is a pooled input arm, with learnable candidate-axis
attention and an explicit observation likelihood still unmeasured.

On the same 9,798-row real profile, direct family matching agreed
with the full contact reducer within 5.96e-7. The two passes used
19.06 and 10.84 scoped CPU-s. The first full run was stopped for low
CPU utilization during disk faults. A connected-graph shortcut
preserves the signed formula basis using only the first two cut
flags and first formula index. It reused identical physical
coordinates and gave byte-identical features in 4.88 CPU-s,
.404 GiB anonymous and 1.556 GiB process RSS. The full restart uses
bounded file read-ahead and reuses those profiled rows. The
matched-width comparator in c2-rank's `placement_train` inherits
job 22034's signed folds, anchor and threshold objective.
[Signed scope](data/tmp/physics_20261119/slot_scope/usage.json) ·
[Reference parity](data/tmp/physics_20261119/slot_peak_direct_profile/parity.json) ·
[Connected shortcut](data/tmp/physics_20261119/slot_peak_connected_profile/usage.json).

The full connected-record build published 922,852 ordered finite
eight-feature rows (19,745,678 bytes) covering all 2,242,332 native
views, including the 11 limited fragment records. Reused profile
rows are byte-identical. Validation CPU-s .257, anonymous peak
.319 GiB. Full build 172.25 CPU-s (.04785 CPU-h), .690 GiB scoped
anonymous, 8.576 GiB process RSS and zero GPU. The process RSS
forecast missed file-backed mapped pages during the scan. With
cgroup anonymous bounded at .690 GiB, the process RSS peak includes
at least 7.886 GiB outside anonymous memory. These pages came from
streaming the registered stores, while no candidate–peak matrix or
expanded edge bank was allocated. Six threads shared the mapped
files. The completed results supersede the stopped first attempt.
[Full feature receipt](data/tmp/physics_20261119/slot_peak_contacts/usage.json) ·
[Validation and profile reuse](data/tmp/physics_20261119/slot_peak_contacts/validation.json).

**Outcome on the fixed-slot residual.** Job 22042 paired the full
coverage input with a same-width zero channel under the corrected
22034 loss and signed out-of-fold placement. Across all 1,750
native-weighted eval queries, coverage RR@25 was .589993, versus
.590814 for the matched zero arm and .590840 for authenticated
.510. The paired coverage-minus-zero change was −.000822
(formula-cluster 95% interval [−.002625,+.000629]). On 892 native C2
queries the contrast was +.000710 [−.000725,+.002155], below the
+.001–.003 forecast. By itself the coverage arm was −.000959
versus .510 in C2, with zero firsts won and five lost. With rank
one held, the paired C2 contrast was +.001114
[+.000083,+.002457] and matched all-class −.000245
[−.001772,+.000867]. This indicates a small possible C2 tail gain.
The primary full-roster estimate supports retaining .510. The fit
did not train a marked or ordinal likelihood and did not exercise
learned candidate-axis attention.

The GPU fit used 62.84 wall-s, 62.53 scoped CPU-s, 1.555 GiB anon,
2.270 GiB RSS and 2.024 GiB peak device memory. Both arms produced
922,852 finite out-of-fold rows.
[Fit](data/tmp/c2rank_20261119/exact_slots_contacts_v1/train.placement.json) ·
[Native paired contrasts](data/tmp/physics_20261119/slot_peak_contacts/replay_contrast.json) ·
[Full-roster replay](data/tmp/c2rank_20261119/exact_slots_contacts_v1/slot_results).

