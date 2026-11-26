---
date: 2026-11-26
line: path-ion-v2
arm: heavy-slate
status: completed
result: Fresh 5176-step v2 improves W1 clean pairs by .0317, passes NP500 perm .0884, and misses W1 disjoint fusion, H1 heavy and NP500 .64 gates.
topics: forward-model, architecture, eval-protocol, shortcut-leakage, training-recipe
code: scripts/path_ion_fit/network.py
scratch: data/tmp/path_ion_v2_20261126
---

## 2026-11-26 · Fixed v2 train and transfer test

Increase the packed graph transformer from 2×64 to
6×192, with eight heads and fourfold MLP expansion.
Use a nonlinear width-64 FiLM path law, independent
charged-transition logits with shared physical
descriptors, and explicit neutral complement counts
alongside the existing directed cut and atom pools.
Keep the scan-only noise, monoisotopic matcher, native
legal support, and gate-free slate comparison.

Retain positive LL and the original crossed-scan
objectives. Add a margin loss on the eight top rivals
under the actual served score for slates with at least
32 live candidates. Apply the gradient to crossed-scan
donor-centred margins. Give wide heavy queries (≥60
candidates, ≥550 Da) eightfold weight on that term.
This increases the loss contribution from the exact
undersampled regime with the same legal data. Preserve
the measured CE-mask fraction, split guard and exact
matched acquisitions. Train from scratch for the 5,176
signed updates. No held scores choose the checkpoint,
dose, or architecture within this arm.

**Gates.** W1 1,548 clean pairs at least .7022 and
positive disjoint_1713 fusion lift over matched K128
full_2q .585196. H1 heavy K128 >.25 MRR@25 plus
separate fixed Na/Cl and pair diagnostics. NP500 K128
E2E v9 plus the fixed .5z(PathIon) contribution reaches
.64 with positive lift; report standalone separately.
True NP500 K64 and table_perm retain the original
physical arms, with perm MRR@25 ≤ .10. Preregister
that broad capacity and hard-rival pressure buy heavy
and equal-occupancy W1 improvements, with uncertain
absolute gate attainment. This is a coupled change
compared to v1, so its result cannot separate the
decoder, structure width, and objective effects.

**Compute.** No new prepack. Reuse mmaped Zstd fit and
held buffers, with bounded pinned host prefetch.
v1 measured 17.21 ms steady, 121 s including compile
and 3.5 GiB process VRAM. At v2 forecast 42–100 ms
steady, 217–518 useful GPU-s (analytic minimum ~160),
100–180 s cold compile, 1.1 GiB bytes useful host
residency and peak 4.2 GiB anon, 6.4 GiB VRAM with
a minimum of around 4.3 GiB for kept activations,
native states, and step inputs. Reserve 5.5G host,
8 GiB device, four CPUs, priority 2 and a 14m30s
fit cap. Log warm p50/p90 on the fixed workload.
Held scoring keeps all five signed lanes, anticipated
110–230 GPU-s (floor 65) and 4.4 GiB peak device,
2.8 GiB anonymous (minimum 1.1). Reserve 4.5G host,
5.5 GiB device, four CPUs and a six-minute read cap.
CPU evaluation and focused tests use 2.5G and two
slots, .013 CPU-h forecast and .004 minimum.

[Gap diagnosis](2026-11-26_path-ion-v2_gap-diagnosis.md) ·
[Original guard, tapes and K128 evaluation](2026-11-26_path-ion-fit_guarded-slate.md)

### 2026-11-26 · Admission

CPU 26912 passed 13 focused tests. The hard-rival
fixture checks the selected candidates and cancellation
of the gradient along an additive candidate-only offset.
The v2 model has 3,645,202 trainable parameters. GPU
26913 and dependent held reader 26914 use source
18bafd3b81f3, with the original v1 guard and all
signed holdout buffers. The .64 NP500 target is shown
for both standalone and the predeclared fixed fusion,
with those two attainment checks reported independently.

### 2026-11-26 · Fit result

GPU 26913 completed all 5,176 updates from fresh weights,
with zero reported nonfinite or geometry events. The fixed
EMA bound the original guard SHA. It took 302.64 s in
the trainer and 310 s in the wrapper. Warm CUDA p50/p90
were 37.95/64.62 ms, with 6.42 GiB allocated, 7.14 GiB
reserved and 7.8 GiB peak process VRAM. Anonymous host
peak was 3.1 GiB and overall GPU busy was 64%, including
cold compile. Final training NLL was .849. A repeat at
this exact shape needs a 9.75 GiB device declaration at
the registered peak multiplier. The independent audit
matched typed neutral-complement bounds on 3,205 real
packed molecule rows from fit and held buffers and
strict-loaded the old checkpoint via the v1 recipe.
The new model selection is the fixed endpoint.

[Fit receipt](../../runs/forward/path-ion-v2-heavy-slate/result.json) ·
[Step profile](../../runs/forward/path-ion-v2-heavy-slate/steps.jsonl)

For the held read, replay the same truth-formula-only
diagnosis on v2 and compare pair wins and issued RR to
v1 on identical query and pair IDs. Group bootstrap by
the shared family. No new fitting beyond the registered
held-family W1 scalar. Combined CPU forecast .013 CPU-h,
floor .003, 1.6 GiB anon, floor .65, and a 2.5 GiB cap.

### 2026-11-26 · Held result and decision

GPU 26914 completed all five physical lanes in 138 s
with 5.4 GiB peak device, 2.1 GiB anonymous and 69%
GPU busy. Full W1 read all 351,632 rows in 77.23 s.
CPU 26919 sealed the score report and repeated the
same-formula restriction. The report itself used
5.45 CPU-s. The combined job peaked at 1.4 GiB anon.

| Read | v1 | v2 | Matched reference or gate |
| --- | ---: | ---: | --- |
| W1 clean fixed pairs (1,548) | .57461 | .60627 | Fwd-v2 .70220 |
| W1 clean equal-occupancy pairs (693) | .54762 | .56782 | Fwd-v2 .69841 |
| W1 clean equal-occupancy rescues (95) | .55789 | .53684 | Fwd-v2 .69474 |
| W1 disjoint K128 standalone | .18150 | .22990 | E2E v9 .39318 |
| W1 disjoint K128 held-family fusion | .57679 | .57600 | full_2q .58520 |
| H1 heavy K128 standalone | .02640 | .03509 | E2E v9 .14648, target >.25 |
| H1 heavy K128 fixed fusion | .13298 | .15398 | E2E v9 .14648 |
| H1 Na / Cl fixed pairs | 9/17 · 5/9 | 12/17 · 4/9 | E2E v9 4/17 · 2/9 |
| NP500 K128 standalone | .53329 | .55245 | Kin2 .60023, target .64 |
| NP500 K128 fixed fusion | .63775 | .63602 | E2E v9 .63074, target .64 |
| NP500 table_perm K64 | .09301 | .08839 | target ≤.10, pass |

The v2 gain on W1 clean fixed pairs is +.03165
[.00394, .05984] over v1. The gap to archived native
Fwd-v2 remains −.09593 [−.12439, −.06671]. The v2
slate correction changes clean W1 pair wins by +.00065
[−.01661, .01747]. Standalone K128 disjoint gains
+.04841 [.03691, .05979] over v1. Held-family fusion
changes −.00920 [−.01443, −.00444] against the matched
full_2q incumbent. Its change versus full .57309 is
+.00291 [−.00556, .01084].

Removing every wrong-formula H1 candidate leaves v2
heavy MRR at .03509. The 40 reached truths have 31
corrected ranks outside the top 25 versus 25 under
v2 likelihood alone. Raw LL MRR is .04145. Standalone
v2's heavy change is +.00868 [−.02898, .05531] over v1.
Fixed fusion against v9 reads +.00749
[−.03845, .05726]. Sodium keeps the v1 raw likelihood's
12 wins after adding the correction. Chloride shifts
from five to four wins and misses its earlier ≥45%
pair benchmark.

NP500 fixed fusion gives a positive point change
+.00528 [−.00539, .01650] over v9 and remains below .64.
The independently nominated perm arm passes at .08839.
All fits use the same embargo receipt and no initializer.
The primary v2 recipe fails promotion. The coupled
intervention improves standalone W1 discrimination, and
its learned correction reduces H1 heavy top-25 hits
by six net relative to the same model's raw likelihood.
Increasing capacity and hard-tail loss dose together
leaves the principal within-formula heavy gap intact.

[Held scores](../../data/tmp/path_ion_v2_20261126/held-scores/scores.json) ·
[Gate report](../../data/tmp/path_ion_v2_20261126/report/report.json) ·
[Matched ranks](../../data/tmp/path_ion_v2_20261126/report/query_rr.parquet) ·
[V2 rank decomposition](../../data/tmp/path_ion_v2_20261126/v2-diagnosis.json)
