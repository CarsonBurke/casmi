---
date: 2026-11-28
line: ranker-union
arm: forward-crossfit
status: completed
result: "All four stock Forward-v4.0 V4 complements independently verified at 12 passes on 1,201,273–1,201,274 scans each; warm 79.08–135.84 ms/update, 51.98–83.05% sampled GPU busy."
topics: forward-model, eval-protocol, shortcut-leakage, training-recipe, speed
scratch: data/tmp/ranker_union_20261128/forward-v4/
---

## 2026-11-28 · Before the refits

Refit exact Forward-v4.0 on the shared four V4 family/copy
complements. Predict one complete signed complement pass well
under 720 s with the same two-layer cascade, native monoisotopic
matching and peak features, fresh initialization, 12-pass stock
dose and NorMuon/AdamW. A complete producer checkpoint is a
recipe-matched scorer, with any final ranker plateau evaluated
separately. Leave H2 sealed.

The signed positive epochs prepared for Physics-v5 preserve the
original Forward archive's full audit, admission, epoch, MLE
shape planning, kinetic counts and native14 sidecar. Every
fold inherits the original physical drawing and scan order
after exact family/copy subtraction. Reuse those four packs
and physical peak features. The model constructor and matching
law are chosen by the stock trainer. Physics-v5's isotope
candidate count tape does not qualify as a monoisotopic inference
count tape.

The four folds contain 621/608/608/600 steps per pass on
1,201,273/1,201,273/1,201,274/1,201,274 retained acquisitions.
The 12-pass doses therefore have 7,452/7,296/7,296/7,200
updates. Archived 64.72 ms median predicts about 466–482
replay seconds per fold. Its .07579 s p90 implies 546–565 s.
Under a shared GPU, the measured .13657 s profile allows
up to about 1,018 replay seconds plus approximately 140 s
cold setup and bounded variance.

### Admission

A CPU admission across all four rehashes the prepared folds,
replays the signed role/physical order checks, and reads stored
geometry without loading compressed steps. Predict 5–25 CPU-s,
.8–1.2 GiB anon, two CPUs, 1.5 GiB host and 60 s. Use the pinned
source law that qualified the existing signed physical artifacts.

Profile fold 0 using 64 real signed updates over its two shapes
and preserve both cache startup and the warm replay result. The
useful archived device floor is about 4–9 GPU-s for 64 updates,
before cold setup. Predict up to 155 scoped seconds, 3–4 GiB
anon and 11–12.2 GiB device from the same architecture. Declare
6 GiB mlq host, 5 GiB GPU-scope host, 13 GiB VRAM, four CPUs
with two replay workers, priority 2 and 210 s. The profile has
no ranking or plateau evidentiary role.

Reprice the full fits from the exact profile before queueing.
The provisional ceiling is 1,220 s per attempt under the same
resource limits. Only admit a second fit if the shared queue
has capacity within the lead's two-lease limit.
[Stock Forward-v4.0](2026-11-27_codex-fwd-cascade_v4-cascade-normuon.md) ·
[Shared fold proof](2026-11-28_ranker-union_producer-crossfit.md).

CPU 28782 verified all four folded inputs against the archived
stock Forward checkpoint and original audit/epoch/peak digests.
It used 3.70 scoped CPU-s and .91 GiB peak anon. The prep roster
and the prospective step counts match. The original native14
peak law comes from pinned code `46d61740`.
[Input admission](../../data/tmp/ranker_union_20261128/forward-v4/input-admission.json).

### Profile result and full refit admission

Job 28784 ran both stock monoisotopic shapes and 64 actual
signed updates. The 32-update fully captured window measured
65.45 ms wall, 65.42 ms CUDA and 93.5% GPU busy over eight
samples. The cold lease took 100 s, 134 CPU-s, 3.4 GiB peak
anon and 11.8 GiB device. The complete profile issued no
checkpoint. At the profiled rate, the four full complement
passes would project to 39.3–40.6 s each once warm.

The 12-pass fits project 471–488 replay seconds at the warm
rate. Shared load could raise that toward 1,018 seconds
using the archived .13657 s reference. Allow 1,220 seconds
per fit including compilation and scoped variance. Forward
keeps the 5 GiB scope host, 6 GiB mlq host, 13 GiB VRAM and
four CPU declarations, two replay workers, and priority 2.
Use at most two running fit leases. Queue folds 2 and 3 after
the success of folds 0 and 1 respectively. No changed
checkpoint architecture, target, or acquisition plays a role.
[Measured profile](../../data/tmp/ranker_union_20261128/forward-v4/profile0/result.json).

The four admitted fit jobs are 28790/28791/28792/28793.
Their immutable physical inputs are the same signed family
complements as the V7/Physics producers. The fit subcommand
leaves the output without an ancestry seal until the stock
trainer completes and saves the exact checkpoint.

E2E v10.2 cannot borrow the stock Omni-v5, Omni-v4 or
Forward initializers for V4 stacking because they include
the held family roles. The stock S3 run consumed 1,810 s
for 3,000 updates at 21.5 GiB device peak before replacing
any relevant ancestor. A clean complementary stack would
require the routed versions of its upstream learned
weights and candidate observations. Judge-v2 is deferred
as directed. The stock C3 weights lack admitted fold
ancestry. The lead assigned the clean Writer V5 refit to
the generator line.
[Stock E2E fit and warm-start chain](2026-11-27_e2e-v10-cascade_omni-v5-3ep-e2e-v10-2.md).

### Direct feature packing

The ranker pack can now stream the signed candidate slate
and each producer score column directly into its resident
feature arrays. The score join is positional only after exact
query/key equality, per-producer ancestry, matching swap roles,
and generator issuance are checked. This removes the need to
persist a second combined full-feature Parquet file when the
producer tapes arrive. Fixture packs made from both input forms
produce identical bytes across differing Parquet row groups.
The full fit/serving recipe and its missing input gates stay
unchanged.

### Legacy issuance census

Inverse-v3-frag's native architecture is reconstructable from
fresh weights, but the ordinary same-formula negative table
requires its own family and copy veto. Both guided and base
boosters still need exact blind candidate and donor evidence.

Reproduce a bounded metadata census of the primary raw V4
10 ppm isomer windows. It joins signed physical acquisition
ordinals to measured neutral masses and counts sorted formula
intervals, without generating or writing any rows. Predict
2–12 CPU-s, .6–1.1 GiB anon, two CPUs and a 1.5 GiB cap.
This proxies one catalogue source before independent library,
guided or fold exclusions; it cannot time the current release.

CPU 28803 counted 2,475,834,772 distinct drawing–query and
15,160,479,305 drawing–scan positions. Sixteen measured queries
had no indexed drawing in range. The folded totals matched the
independent calculation exactly. The scope used 1.45 CPU-s and
1.04 GiB peak anonymous. Scaling only the archived native path
at 39.267M positions in 862.315 s gives 92.5 GPU-hours before
added roles. That projection is specific to the archived path.
The lead stopped legacy reconstruction and approved the separate
same-menu [matched formula stack](2026-11-28_ranker-union_matched-formula-stack.md).
[Census](../../data/tmp/ranker_union_20261128/forward-v4/legacy-window-census.json).

### Endpoint verification admission

Verify all four complete endpoints against their raw source and
held-owner proof, stock optimizer and matching law, the exact
number of model updates and the fold's ancestry tape. The work
is four checkpoint deserializations and linear receipt checks
on the role ledgers, with a 2 CPU-s and .45 GiB data floor.
Predict 6–25 CPU-s and up to 1.2 GiB anonymous. Admit one CPU
job at 1.8 GiB, two CPUs and 75 seconds after the refits finish.

Fold 2 was requeued as 28833 after the paired V7 and held
encode sequence. Original job 28792 stopped before starting.
This preserved two GPU lease sequences and allowed catalogue
and physical stage profiling before the remaining teachers finish.

### Independently verified endpoints

CPU 28899 checked all four native checkpoints against the signed
physical fit, exact matching law, stock optimizer, EMA update count,
and each complement's complete ancestry file. It used 4.43 CPU-s
and .89 GiB peak anonymous. There are no partial checkpoints in
the verified endpoints.

| Fold | Updates | Scans/pass | Warm ms/update | Warm GPU busy | Fit wall s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 7,452 | 1,201,273 | 129.07 | 53.25% | 979.15 |
| 1 | 7,296 | 1,201,273 | 135.84 | 51.98% | 1,085.17 |
| 2 | 7,296 | 1,201,274 | 79.08 | 83.05% | 650.36 |
| 3 | 7,200 | 1,201,274 | 125.13 | 55.94% | 987.40 |

The four jobs trained exactly 12 stock complement passes each.
The fastest counted replay pass per fold was 39.56–54.41 s.
These are producer timings on a shared device. The set ranker's
optimizer and plateau require the complete scored feature tape.
[Independent verification](../../data/tmp/ranker_union_20261128/forward-v4/all-endpoints.json).
