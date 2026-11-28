---
date: 2026-11-28
line: ranker-union
arm: forward-crossfit
status: running
result: "Signed stock Forward-v4.0 fold-0 profile reached 65.45 ms warm wall/update and 93.5% warm sampled GPU busy; four full complement fits admitted."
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
