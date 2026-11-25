---
date: 2026-11-24
line: iso-unfreeze
arm: matched-bf16-profile
status: completed
result: "Corrected BF16 pair passed 50 updates per arm with matching initial scores and batch order. Frozen 298.8 ms/update and 4.10 GiB versus top-GNN 362.4 ms/update and 7.9 GiB, all top-GNN gradient groups finite and nonzero. Whole-lease busy 7%/10%."
topics: architecture, omni, training-recipe, shortcut-leakage, speed
code: src/casmi/isoformer/train.py
---

## 2026-11-24: matched-bf16-profile (iso-unfreeze)

Test whether the axial ranking gradient reaches the kinetic cleavage and emission heads and the top
of the molecule encoder at a practical memory cost. The
[Stage 2 axial experiment](2026-11-24_gemini_isoformer-stage2-fragbind-rebal.md) establishes the
frozen mechanism. The [joint Omni-NP fit](2026-11-24_omni-np_joint-fit.md) establishes the common
eligible substrate. Sealed `ema_3209.pt` has SHA-256 `b552bdcee543ce7b3937cf91228d51f153b67b76dd2ff45afd26e9c38bf795eb`.
Use fresh identical axial parameter initialization and identical optimizer schedules for both arms.
The old axial weights have held-key and edit-source exposure in the archived Stage 2 fit list.

### Strict training and profiling inputs

The `lists-s3-strict` manifest (`68ba373a4c60f6c3f67cc4e81f1ed8c681ae01d49ebebf2ad4f615018efb3710`)
binds 20,658 bags, 861,758 candidate rows, and 54,996 distinct acquisitions. Its direct parent and
edit-series proofs and graph extension use existing row coordinates. Use all 14,444 signed present
bags, including wrong-formula and edit rivals, with single-query list CE on the issued likelihood plus
axial score. The 6,214 absent bags lack a positive list row under the current loss. Keep their
evidence in the source and never inject a hidden truth. A singleton unit has no donor-centric term.
The later held comparison must test a matched spectrum permutation to measure structural shortcuts.
Split internal validation by 256 complete observed formulas. Remove any development truth metric key
from fit rivals, retain every fit positive and use the same arrays in both arms. The split is fixed
independently of either arm's outcome. No data source or rank channel enters the model.

Fit one native batch plan with the final signed edge table at width 32, two query units and an
850,000 candidate-fragment pair budget. Preserve physical candidate and spectrum choices in the
profile and fit. Use the Stage 2 comparative architecture with 256 hidden width, eight heads, a
two-layer graph adapter copied from the sealed Omni-NP backbone, peak cap 160, fragment/atom
grounding and subformula annotations. Use bf16, two microbatches per update, and the same held
input and initialization for `none` and checkpointed `top-gnn`. Train backbone parameters at .15
times the axial learning rate, with .001 times their half squared displacement from the sealed EMA.

Predict finite nonzero graph and emission gradients for `top-gnn`, bit-identical pre-update scores,
14–19.5 GiB peak GPU usage for the checkpointed treatment and 8–13 GiB for the frozen control.
The measured profile runs 50 optimizer updates per arm. Each arm must use the same ordered prefix
of the real epoch, verify no edge overflow or nonfinite gradients, and report timed device work,
loader wait, backbone/prefix gradient norms, scopes and memory. The useful GPU budget is 14–28 s
for frozen (floor 12 s, two native kinetic and axial forward reads per update plus axial backward)
and 27–53 s for treatment (floor 22 s with checkpoint recomputation and kinetic backward).
Forecast 2.8–4.6 GiB anonymous host memory (floor 1.6 GiB for cost tables, CPU prefetch and model
buffers), four CPU slots, and below 20 GiB VRAM. Keep GPU initialization, compilation and the measured
window distinct in the record. No exclusive lease. Target steady GPU busy at least 75%.

### CPU plan and projection check

Prepare the signed singleton plan once, outside both GPU runs. Its lower bound is the strict physical
candidate/acquisition count lookup and fitted one-epoch pack shared by both arms. Expect 45–120 CPU-s
(floor 25 s), 2.2 GiB anonymous peak (floor 1.0 GiB), four CPU slots and no GPU. The CPU fixture suite
checks the loss, gradients, checkpoint handling and exact bag projection. The corpus-wide projection
check reads the complete signed lists and member metadata before the edge lease, tests unique exact
keys and verifies that every active truth and acquisition row matches the pack. Expect 7–18 CPU-s
(floor 3 s for decoding and joins), .95 GiB anonymous (floor .5 GiB), and no GPU.

The profile gates training admission. Record any inability to reach the device cap before setting
training admissions or interpreting a held score. Comparisons use the same future absolute update
as the training checkpoint, independent of loss curves or published leaderboard outcomes.

### 2026-11-24 · Verified exact fit projection

CPU job 25267 verified the real sealed roster. The signed present projection contains 13,637 fit
and 807 development bags in disjoint formulas. It removed 31 fit rivals at development truth keys.
The resulting fit/development tables contain 569,982/33,013 rows and 1,527,874/88,828 physical
candidate/acquisition pairs. Maximum width is 50. The projection used 0.76 GiB peak anonymous
memory and 0.27 CPU-s in the transformation scope, with six lease seconds including process startup.
[Projection receipt](../../data/tmp/iso_unfreeze_20261124/projection.json).

The five-file focused suite passed 37 tests (job 25271). It includes native backward checks with
finite nonzero final graph, cleavage and emission gradients, exact checkpointed values and gradients,
and trained-backbone loading under the frozen scoring API. The existing optimizer fixture was slightly
over its 2 CPU-s and 300 MB advisory budgets. No CUDA was visible in the fixture lease.

The producer sealed 2,313,136 physical counts at widest match width 16 using the registered cap 32.
CPU job 25274 fitted 6,846 training microbatches and 404 development batches from those counts.
The planner used 2.43 CPU-s and 0.97 GiB scope peak anonymous memory. Both arms load this same plan.
The two GPU profiles share one source snapshot. Admit the frozen control at 13.5 GiB VRAM and
5 GiB host, then the checkpointed treatment at 19.5 GiB VRAM and 6 GiB host after control success.
Keep the first common optimizer order, no initial validation, and one issued-score list CE.

### 2026-11-24 · Profile halted before admission

The queue cancelled frozen job 25275 before its first attempt during wider job cancellations.
Treatment job 25276 skipped its unmet success dependency. Neither job initialized CUDA. The CPU
gradients and fixture parity above are the measured mechanism, with no device profile or fit result.
The signed one-epoch plan and matched driver remain available for a new authorized admission.

### 2026-11-24 · Resume on corrected RowContext

Mainline fix `05d57bcb` exports the physical formula validity mask and excludes zero-padded
`formula_mol = 0` rows from RowContext pooling. Stage 2 headline scores preceding that fix were
retracted. This arm starts from guarded Omni-NP `ema_3209` and fresh axial weights. It does not
read the historical Stage 2 checkpoints.

Before requeueing, exercise checkpointed `top-gnn` through the native collator with the same
molecules in opposite order, so the physical molecule at index zero changes while the invalid
formula rows continue to point to zero. Predict finite scores and residuals agreeing within
`1e-5` after aligning candidate slots, and finite, matching gradients under the same loss.
The fixture requires under 8 CPU-s and .6 GiB anonymous memory, with zero GPU.

Reuse the exact signed lists, one-epoch plan, acquisition rows, schedule and warmup for the two
50-update profiles on one corrected snapshot. The existing useful-work and memory predictions
apply. Keep 13.5 GiB VRAM / 5 GiB host for frozen and 19.5 GiB / 6 GiB for checkpointed `top-gnn`.
The treatment depends on successful frozen execution. Neither arm needs a new geometry pass.

The native permutation fixture passed in 5.15 seconds. Reversing the collator's candidate order
changed the physical molecule at slot zero. At least 64 invalid formula rows still mapped to zero.
Live scores, `r_iso`, and finite nonzero gradients through the graph, cleavage, row and emission
parameters agreed at `rtol=2e-5`, `atol=2e-6` after alignment. There was no edge overflow.

Frozen job 25317 completed 50 updates at 298.8 ms/update over its 45-update timed window.
Median device window was 288.4 ms. The 62-second lease peaked at 4.10 GiB device and 3.84 GiB
anonymous host memory, with zero nonfinite gradient values. Whole-lease attributed GPU busy
was 7%, with startup and compilation included.

Reprice the queued treatment before admission from the measured 4.10 GiB common footprint.
The treatment adds 2,056,158 trainable backbone parameters. Checkpointed structure and emission
recompute their working arrays for one microbatch at a time with the same fitted caps. Allow
up to 6 GiB of incremental activation/replay storage plus the common footprint and allocator
margin. Keep 6 GiB host and declare a conservative 12 GiB device for the first treatment profile.
The compute, sealed snapshot and 50-update recipe stay the same.

### 2026-11-24 · Matched CUDA result

Jobs 25317 and 25318 completed on snapshot `92d3af461e04`. The signed plan (`9df48756…`),
batch order (`00be5650…`), and initial issued-score digest (`bea33ad0…`) matched across arms.
Both timed windows covered the final 45 updates after five warmup updates. The GPU declaration
in the top-GNN process log retains the snapshot's original environment value. The controller
admitted it at 12 GiB after the resource amendment.

| BF16 arm | Wall ms/update | Median CUDA event ms | Peak allocated/reserved GiB | Peak device GiB | Host anon GiB | Whole-lease GPU busy |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 298.8 | 288.4 | 2.81 / 3.38 | 4.10 | 3.84 | 7% |
| Checkpointed top-GNN | 362.4 | 341.5 | 5.94 / 7.16 | 7.9 | 3.90 | 10% |

No nonfinite gradients or edge overflows were reported. Median pre-clip top-GNN norms were .475
for the molecule GNN, 3.572 for the kinetic group and .330 for emission, each nonzero on all 50
updates. The treatment used 75 lease-seconds versus 62 frozen. Its measured hot wall cost was
21% higher in this pair, which ran alongside other work. Data-iterator waits were 1.63 and 1.95
ms/update. Clock events and whole-lease attribution alone cannot establish the warm utilization
gate. Collect the registered short dispatch trace before using these measurements to admit a fit.
[Profile summaries](../../data/tmp/iso_unfreeze_20261124/matched-clean-profiles.json) ·
[Dispatch trace](2026-11-24_iso-unfreeze_dispatch-trace.md).
