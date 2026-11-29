---
date: 2026-11-28
line: ideate-prior
arm: forward-stock-ensemble
status: stopped
result: "All three full-data stock-seed jobs cancelled before start. The geometric centroid teacher and student passed five CPU fixtures. No full-data ensemble or student GPU outcome."
topics: forward-model, training-recipe, eval-protocol, speed
---

## 2026-11-28 · Independent full-data draws from the Forward stock recipe

The lead's ensemble comparison on the locked 1,181 W1 same-formula bags reports +.02485 [+.01194,+.03794] for the mean LL from stock and the four 75% endpoints. Smaller training sets change coverage as well as learned weights. Three independently initialized full-data stock fits distinguish the benefit of stochastic initialization on the same data from the larger training roster and fold-specific variation. Keep 12 passes, 9,744 updates, native monoisotopic likelihood, identical batches and order, CE dropout salts, and all signed V4 vetoes. Only the PyTorch initialization changes, with seeds 2604–2606. Evaluate each alone followed by the fixed arithmetic mean of their native LLs and stock, before looking at the panel outcomes. Report competitive W1, H1 and NP500 plus original SwapGuard. H2 stays sealed. The existing sweep retains its separate kill rule. [Stock recipe](2026-11-27_codex-fwd-cascade_v4-cascade-normuon.md) · [Dose and width sweep](2026-11-28_ideate-prior_forward-scaling-sweep.md)

**Prediction.** Each endpoint is centered at .457 W1 with planning range [.439,.475]. Predict +.018 [.003,.034] paired W1 for the four-full-data mean, +.008 [−.019,+.035] H1 K128 and +.006 [−.010,+.022] NP500 K128. Put .55 on a positive lower paired W1 interval and .65 on passing the original NP500 SwapGuard. The four-model mean should retain a gain in small candidate-score margins. If improvements in high-margin cases account for most of the difference, inspect retrospective population shifts and repeated acquisitions before trusting a variance mechanism. A better individual capacity or duration recipe would call for its own matched ensemble.

The pure-training floor per member is roughly 667 warm GPU-s and about 700 s at archived stock load, rising to 1,450 s at the observed shared 135–140 ms step tail. Cap each fit at 1,800 s. The real 12-pass path requires 19,220,376 draws. The same stock shape profile supplies 11.16 GiB Torch reserve and 2.76 GiB anon. Declare 13 GiB VRAM and 4.5 GiB scope host, four CPUs and priority 3. Held replay compares 1,213,070 terms per member. Estimate 220–480 GPU-s per member from native timing receipts, 3 CPUs, 5G scope host and 6 GiB VRAM, 560 s budget. CPU reducers reuse the sealed native outputs.

**Student prediction.** A single stock-size student trained on physically matched teacher distributions and measured peak NLL should recover 50–80% of a reproducible ensemble W1 gain. For +.018 upstream, predict +.011 W1 [.000,+.022], with one normal forward pass at deployment. Distillation needs its own bounded qualification. It must preserve the difference between mean log-likelihood and an arithmetic probability mixture, and the stock noise-aware support where actual intensity is present. Preserve per-acquisition loss normalization, the original signed roster and no held optimization.

Fit → held → paired jobs are 30172 → 30173 → 30174, 30175 → 30176 → 30177 and 30178 → 30179 → 30180. All use the pinned native14 law and the same physical digest as stock. The lead placed the two width profiles on hold for active composition inference. The 3× stock continuation and the three stock-size members retain ordinary priority-3 admission.

### 2026-11-28 · Distillation target and compute admission

The equal-weight ensemble reducer is job 30185. It binds each member's exact signed schedule, native coverage, model SHA, and original physical drawing and acquisition IDs. The teacher writes a normalized geometric pool of the four native mixture densities on each acquired scan's retained centroids. Each positive physical row has an original-CE and an all-masked-CE view. Average the complete per-centroid mixture log density across teachers before normalizing within the scan. This addresses the mean-LL ensemble; arithmetic pooling would target a different distribution. It is a finite-centroid KL, not a claim about unmatched m/z intervals or the full ion probability measure. Stock measured intensity-weighted NLL anchors the scale and unmatched support. Add .25 times the mean per-scan teacher–student KL, selecting the CE view with the same signed stock dropout key. Keep student compute and serving shape at stock width/depth.

The compact target contains 111,446,308 peaks × two CE views × two bytes, about 446 MB plus its array header. A temporary FP32 accumulator occupies 892 MB and is removed before publishing. Reuse one capture and one active teacher at a time with strict parameter-address and per-peak likelihood checks. There are 6,496 forward-only native tiles (812 × 4 × 2). The archived inference rates imply about 160–300 useful GPU-s, with file staging and cold graph qualification giving a 260–600 s estimate. Declare 8 GiB device, 5G scope host, four CPUs and an 840 s budget. The student validates its extra objective on both fit shapes at zero learning rate before any full fit. Use 14 GiB provisional device, 5.5G scope host and four CPUs for this profile, estimated 90–350 s including compile. Allow 450 s. No model or held targets emerge from the profile. [Ensemble reader](../../data/tmp/forward_scaling_sweep_20261128/ensemble.py) · [Teacher and student implementation](../../data/tmp/forward_scaling_sweep_20261128/distill.py)

Teacher export 30189 waits for 30185 and CPU physical/gradient fixture job 30188. Student profile 30190 depends on the complete signed teacher tape. CPU job 30191 uses its true resource measurements to admit the complete student fit and same held checks under the 1,800 s fit cap. No fit runs from partial teacher output.

### 2026-11-29 · CPU checks

The five centroid distribution, loss/gradient and signed physical alignment fixtures passed (30188). The core hook and record checks passed 108 with one GPU test skipped (30186), with .70 GiB peak anonymous memory. [CPU fixtures](../../data/tmp/forward_scaling_sweep_20261128/test_distill.py)

### 2026-11-29 · Queue disposition

The three seed jobs 30172, 30175 and 30178 were held and then cancelled before execution. Their held scores, paired reducer, teacher export and student profile consequently skipped. There are no new member or student accuracy results. The earlier +.02485 W1 gain applies to the stock-plus-75%-complement committee. Keep the complete fixture-qualified recipe and exact source seals available for authorized scheduling. [Existing committee](2026-11-28_ideate-system_forward-checkpoint-ensemble.md)
