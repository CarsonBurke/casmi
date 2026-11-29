---
date: 2026-11-28
line: ideate-system
arm: forward-ensemble-full-v2
status: running
result: 'Full-shelf jobs cancelled before GPU work. Priority-4 lanes 0 and 2 score the top 64 by the signed held-family parent, with all score fields null elsewhere.'
topics: forward-model, kaggle-serving, eval-protocol, speed
---

## 2026-11-28 · Prioritized full-shelf score replay

User-authorized priority 3 covers the seven valid v2 Stage-2 lanes, lane 0 first. Preserve each lane's signed raw candidate and ordered physical acquisition geometry, the W1 C3 simulation, and stock inputs to the incumbent. Use five exact Forward-v4 checkpoints from the [verified transfer](2026-11-28_ideate-system_forward-ensemble-transfer.md). Open candidate graphs through the shared molstore. Build one physical pack per batch and evaluate all five checkpoints sequentially before advancing. Use FP64 per-checkpoint accumulation then average raw log-likelihoods. Publish `fwd_ens_ll` and `fwd_v4_stock_ll` only, in exact source order and with its SHA-256 in `v8-stage2-reader-v1`. Score selection uses no label; missing geometry uses a common intrinsic null mask. External K128 tapes are already available. No new fit or H2 access.

The measured slate has 1,371,310 candidate rows and 3,374,429 candidate-acquisition terms per model (16,872,145 total). Lane 0 has 195,456 candidates, 458,904 terms per model, and needs 2,294,520 forward evaluations. Historic exact-external endpoint timings project 420–935 GPU-lease seconds for those terms. Allow 1,600 s for the first live geometry, candidate cache and cold programs. The one-pass logical packing and transfer are reused; five model evaluations per valid candidate-acquisition are the model-work floor. The existing live stage path measured 9.08 GiB reserved on a heavy H1 physical shard and 10.86 GiB for the multi-engine local 400-query path. Declare 11.5 GiB device initially and revise from actual lane 0. Predict 2.5–6 GiB host anon, floor 2 GiB for the runtime and mapped candidate views, 8 GiB gpuscope and 10 GiB mlq cap, two CPUs. The approved GPU host budget is 32 GiB at the active slice. Lane 0 decides resources for the remaining six lanes.

Predict >=98% finite common support for lane 0 (P=.90) and <=11.5 GiB reserved device (P=.80). Report any difference between live and historical numerical paths; the complete live score is the feature contract. Kill publication for changed source bytes, any misordered row, model/checkpoint mismatch, or nonfinite score on any physically scoreable row.

### Lane 0 admission

CPU job 30149 verifies lane 0 query bytes, all five checkpoint IDs and recipes, and the frozen spectrum corpus files. It writes current per-file identities to avoid rehashing the full corpus in each lane. GPU job 30150 depends on that seal. The system slice has 32 GiB MemoryHigh and 36 GiB MemoryMax. The launcher uses the authorized global host budget without overriding scheduler ordering or hard-capping unrelated jobs. [Shared-pack scoring launcher](../../data/tmp/ideate_system_20261128/v8_forward_ens_live.py)

All seven source manifests independently validate with 2,750 owners and 1,371,310 distinct within-lane candidate keys. The signed native scores are finite on 1,370,794 rows, providing a study of stock replay parity across the full shelf without a label join. Measure median and 95th-percentile absolute deviations plus the within-query Pearson correlation.

Before scoring, an audit of 16,943 older locked W1 rows matching the literal drawing, formula and ordered acquisition bag found median absolute difference .649 and p95 2.388 between the incumbent's native `fwd_ll` and the archived Forward-v4 score. The two are distinct measured compares. Bring the new stock channel and the ensemble through the same pack and backend for a paired replay. Keep the release feature as supplied.

After the lane 0 manifest lands, CPU dispatch 30187 uses 1.25 times its measured host anon peak for the remaining lanes, with a 3 GiB floor for the runtime. Round VRAM upward in half-GiB increments from the measured device reserve, plus 0.6 GiB for the CUDA context and at least 1 GiB additional headroom. Time limits scale the measured store, packing and model wall by lane candidate-acquisition count, add 55% variance and 75 seconds for startup. The GPU dependencies 1→3→5 and 2→4→6 bound the line to two concurrent lanes when admission permits. A final CPU audit depends on both final lanes. [Receipt-driven dispatch](../../data/tmp/ideate_system_20261128/submit_v8_fwdens_rest.py) · [Tape audit](../../data/tmp/ideate_system_20261128/audit_v8_fwdens_v2.py)

## 2026-11-29 · Served K64 and two-lane futility gate

Kaggle-v8's accepted serving contract selects the first 64 rows per query by the already frozen `stage2_score` descending, ties by `ik14` ascending. Score no rows beyond that mask. Restore original file order for the complete slate and publish the Boolean `fwd_ens_k64` selector alongside `fwd_ens_ll`, `fwd_ens_explained` and `fwd_v4_stock_ll`. Set scores outside the mask to null. Within the mask, intrinsic geometry failures have all three scalars null. Explained intensity averages the member and acquisition dimensions with the native model output. Keep the same raw slate digest and pinned checkpoint geometry.

Cancel original jobs 30150, 30153 and 30187. All were cancelled before their first attempt. Lead approved priority 4 for lanes 0 and 2, with the measured lane 0 receipt before lane 2 dispatch. Do not score lanes 1 or 3–6 until Kaggle-v8's own pooled issued versus shelf-only read passes its recorded futility rule. Lane 0 has 25,032 selected from 195,456 rows and 58,760 candidate-acquisition terms per model. Lane 2 has 25,152 from 196,300 and 64,512 terms per model. The inference floor is 616,360 terms for the two lanes across all five. Prior throughput predicts 111–251 total GPU-lease seconds before startup and cold geometry, with a 480 s lane 0 cap. Use the original conservative measured-comparator-derived 11.5 GiB device and 8 GiB gpuscope host declaration for lane 0, then revise from the result. With smaller output vectors and identical tile budget, predict ≥98% usable selected rows (P=.95) and ≤11.5 GiB PyTorch reserve (P=.85). No threshold, hyperparameter or query eligibility depends on outcome labels.

Queue lane 0 as 30318 after the same preflight seal. Dispatch 30319 depends on 30318 and releases only lane 2, also at priority 4, from the measured lane 0 receipt. It schedules the paired CPU audit. Kaggle-v8 has the fit-ready output directory.

### Correct the W1 selection source before inference

The frozen slate's original `stage2_score` comes from parent boosters that trained on W1 queries. Its top-64 presence could leak approximate correctness to the residual fit. Hold 30318 before its first attempt. Read `w1-refit-v2/control-lane-N.parquet` and the matching `v8-w1-held-parent-control-v1` manifest instead. Check its bytes and slate digest, require identical row order, rank NaN/null last, and bind both the control and its manifest under `mask_source`. Parent inference on the hidden queries is already out of sample.

The held masks exactly match the serving function `fwd_ens_rows` on all 391,756 source rows. They share 21,659 of 25,032 and 21,914 of 25,152 selected rows with the superseded masks. Every row selected by either corrected mask has a finite incumbent geometry score. Candidate counts and model-work forecasts are unchanged. Require finite scores on every selected row and a common null outside the mask. Otherwise fail before publication.
