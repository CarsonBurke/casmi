---
date: 2026-11-28
line: ideate-system
arm: forward-ensemble-full-v2
status: completed
result: 'W1 lanes 0 and 2 pass tape audit and meet futility. Forward shelf increment vs native −.00040 [−.00401,+.00327], writer-aware vs v7-fix −.00003 [−.00648,+.00659]. Remaining five lanes closed.'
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

### Launcher correction

Job 30318 stopped in `gpuscope` before checkpoint or data load. The submitted command omitted the wrapper's internal `--` delimiter. Job 30349 corrects that delimiter and retains the same signed source and resources. CPU job 30350 replaces the skipped lane 2 dispatch, and the dependent launcher now passes the delimiter too.

The lead later submitted the corrected lane 2 directly as priority-4 job 30366. It uses the same 11.5 GiB device reference and 8 GiB wrapper declaration. Cancel automatic dispatch 30350 before it runs so each lane has one job. CPU audit 30367 depends on 30349 and 30366.

Failure locus: launcher. The first K64 attempt performed no inference.

## 2026-11-29 · Signed K64 tapes delivered

| Lane | Source rows | Selected / finite | Terms per checkpoint | Pack + model wall (s) | Torch reserve (GiB) | Host anon peak (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (30349) | 195,456 | 25,032 / 25,032 | 58,760 | 156.30 | 1.98 | 2.18 |
| 2 (30366) | 196,300 | 25,152 / 25,152 | 64,512 | 148.90 | 1.82 | 2.18 |

CPU audit 30367 verifies every source and output hash, row order, mask source, all three scalar support masks and the common five checkpoint hashes. All 341,572 off-mask rows have null scores. Across 7,377 scored lane-0 rows with the same old literal drawing, formula and ordered acquisition, the new stock replay differs from archived stock-v4 by median .00234 nats and p95 .01395. Against frozen native `fwd_ll`, median absolute differences are .615 and .682, with within-query Pearson .9603 and .9605. Preserve the native feature and use the paired replay stock column for the ensemble comparison.

The quality and reserve forecasts both held. The total model-plus-packing time exceeds the archived throughput projection, which omitted packing and cold geometry. Store lookup adds about one second per lane. Process VRAM samples were 2.60 and 2.44 GiB, including context. The 11.5 GiB device declaration was conservative by more than 4× on this geometry. Host anon is low, with 8.92/9.50 GiB scope peaks including file cache. Measured times are RTX 5090, separate from earlier T4 projections. CPU audit used .27 scoped CPU-s and .211 GiB anon.

Delivered lanes 0 and 2 to Kaggle-v8 for the preregistered pooled issued and shelf read. Remaining lanes are held pending that decision. No ranker fit or issued result is part of this record. [Both signed tape directories](../../data/tmp/kaggle_v8_composition_20261128/w1-features-fwdens/) · [Paired custody, timing and parity audit](../../data/tmp/ideate_system_20261128/v8-fwdens-k64-audit-0-2.json)

Failure locus: none. This run establishes the score contract and cost.

## 2026-11-29 · Futility decision

Kaggle-v8 reused both tapes and confirmed exact held-mask parity. The paired read has 783 judged owners in 700 families across the two lanes. Forward's shelf increment over the native residual in the same fit is **−.00040 [−.00401,+.00327]**. Writer-aware fusion gives **−.00003 [−.00648,+.00659]** versus v7-fix OOF and **+.00364 [−.00070,+.00826]** versus the same-fit native writer-aware arm. The intervals use 5,000 paired family bootstrap draws. Both the shelf and writer-aware upper bounds fall below +.01. Kaggle-v8 reported standalone K64 MRR .445 for the ensemble LL, .797 for the parent and .664 for C2.

Close lanes 1 and 3–6. No scoring or dispatch jobs remain active or queued, so the five lanes hold no GPU allocation. The two completed tapes remain available for reproduction. [Same-fit shelf RR tape](../../data/tmp/kaggle_v8_composition_20261128/w1-refit-v2/fit-02-fwd/shelf-rr.parquet) · [Writer-aware RR tape](../../data/tmp/kaggle_v8_composition_20261128/w1-refit-v2/fitw-02-fwd/fused-rr.parquet)

Failure locus: comparison. Standalone Forward ordering gains did not carry through the held-parent K64 residual.
