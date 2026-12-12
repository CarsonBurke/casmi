---
date: 2026-12-12
line: discovery
arm: observed-tail-power
status: completed
result: "39705–06 frozen 39151 repeats power, 1,438 prospective .719153 vs .718066, Δ+.001087 simultaneous family 95% [−.003527,+.005701]. History 845 mixed Δ+.000170 [−.002974,+.003313]. Unit-dose all .460816 prospective."
topics: inverse, architecture, dev-panels
code: scripts/discovery/observed_tail_power.py, scripts/discovery/observed_tail_power_issue.py
scratch: data/tmp/discovery_observed_tail_power_20261212
---

## 2026-12-12 · More acquired evidence in the independent path reader

Searches for 39151, 39332, observed-early and writer-input found [the frozen independent reader](2026-12-12_discovery_observed-path.md), [recipient physical evidence](2026-12-12_discovery_observed-ion-tail.md) and [the earlier observation bottleneck](2026-12-11_discovery_writer-input.md). No extra fitting or selecting policies after grading. Raw products history/prospective only. No protected, reserved or test data. Use the deterministic BF16 reader 39151, cfe23ba5, under the same products orders. The source baseline on 1,438 is .718066 and historical mixed .481198. Use the same all-roster family-bootstrap RR@25 comparison, exact availability masks and independent source scoring as 39213/14.

One directed K1 posterior pool across original and appended pages for every (virtual row, candidate slot, physical boundary, orientation). Every active measurement contributes log1p(total physical rate) minus log1p(all potential rate), weighted by the learned exposure and divided by the original scan count's square root. No renormalization of the observed fractions. K2 independent of K1 messages. Compare the following prespecified auxiliary policies with zero extra evidence. All preserve the original 96 slots at unit strength. For a measured additional peak with per-acquisition fractional power f, dose d = min(1, sqrt(96*f)). A cap scales the added doses uniformly within the original virtual owner so their effective extra exposure cannot exceed 25% of original exposure. The K1 sent message scales with the corresponding dose. Repeats are defined by 39254, no model outcomes.

| Policy | Added measurement treatment |
|---|---|
| zero | No additional marks or messages |
| all | All, unit dose |
| repeat | Repeated only, unit dose |
| other | Nonrepeated only, unit dose |
| first | Repeat only in the first additional 96 positions, unit dose |
| power | All, dose d, capped |
| repeat_power | **Primary.** Repeats only, dose d, capped |
| flat | Same as primary, unit reliability instead of learned exposure on additional marks, capped |
| uncapped | Same as primary, with no exposure cap |
| no_feedback | Same as primary, suppress the new messages while keeping new mark scores |

Predict primary +.003 to +.012 on raw prospective and −.003 to +.009 historical. Predict indiscriminate all unit dose harm by ≥.015 prospective from exposure shift. Separate controls test the repeat restriction, strength, calibration, feedback and added page count. Check the unmodified reference and weighted-zero control against 39185 at ≤3e−5 maximum, ≤1e−6 RMS and identical displayed order. Report both drift and decisions. Apply physical increments as the signed 39185 independent output plus the within-batch difference to zero. A zero difference restores the original reference bitwise. Test identity splitting of retained observations across two pages at full strength with common directed messages. All sparse decisions are issued before grade access. Compare all policies against zero and each nonprimary control against primary with simultaneous family intervals.

CPU synthetic and shape tests via cpujob 2 CPUs 3 GiB 45 s .004 CPU-h / .8 GiB vs .001 CPU-h / .45 GiB imported runtime. Approved GPU profile priority 2 via mlq + gpuscope, deterministic CUBLAS_WORKSPACE_CONFIG=:4096:8, 2 CPUs 4 GiB host and 8 GiB VRAM, 35s cap. Estimate 15–25 GPU-s, .006 CPU-h, 2.4 GiB mapped RSS, 1.6 GiB anonymous and 5 GiB device vs ~9 CPU-s original authenticated loads both roles in 39355, 3 GPU-s launch, ~1 GiB device static incidences and >1 GiB projected activations. First profile uses a representative subset of complete prospective owner groups, including a heavy case. No calibration or outcome inspection. Communicate measured full-launch costs before further GPU use.

### 2026-12-12 · Input validation

39400 and 39443 passed all three synthetic power, schedule and split/zero controls (≤.47 GiB anonymous). 39444 stopped before GPU execution under an extra assertion that every raw virtual row has a nonempty first scan. An owner may have no eligible monomer scans. Recheck occupancy against all 39332 retained addresses and the original model, and require exact first-scan count for each added page. CPU via 2 CPUs 4 GiB 42 s .003 CPU-h 2.8 GiB RSS 1.6 GiB anonymous vs .0024 CPU-h and 1.5 GiB for the authenticated input release. GPU profile retry under the original 35 s total scoring budget and no extra grade access.

### 2026-12-12 · Guarded profile read

39467 confirmed exactly 12/2,466 prospective virtual rows empty and no mismatches between first-scan counts and the retained addresses for all other owners or any added page. 9.03 CPU-s 1.96 GiB RSS 1.18 GiB anonymous. 39472 profiled 129 evenly spaced prospective virtual owners including maximal event and 291-page groups, holding out all grades. 1,876 rows, 9,444,765 K2 events, 866,875 K1. Combined table 2.48s, scoring 2.37s. Peak 3.74 GiB RSS 2.11 anonymous, 3.67 GiB device reserve, 13.89 CPU-s total including imports. Numerical controls exceeded tolerance. Maximum / RMS correction drift vs 39185 is .00623 / .000276 zero, .00798 / .000817 empty extension, .01284 / .000299 split, each with zero changed displayed positions over this sample. Apparent shape-dependent BF16 remains a hypothesis. No issued scores or grading.

### 2026-12-12 · Numerical hypothesis

Distinguish the original direct reader under a new batch shape from the shared-message arithmetic by capturing linear-layer inputs, outputs and active row addresses for the largest unlabeled discrepancy on the same 129 groups in 39472. Predict a BF16 fused-bias boundary on a small matrix. Test exact rounding and aligned matrix shapes in isolation before introducing any padding. Approved priority 2 GPU via mlq + gpuscope 1 CPU 4 GiB host 6 GiB device 26s limit, estimated 11–17 GPU-s .004 CPU-h 2.3 GiB RSS 1.7 anonymous 2.7 device vs 7 CPU-s authenticating 39472 and 1.65 GiB original 39185. No outcomes.

### 2026-12-12 · Rounding traced to one exposure kernel

39581 cost 9.41 CPU-s, 2.65 GiB RSS 1.90 anonymous and 1.07 GiB CUDA reserve. Original and shared-message readers agreed exactly across all 9,508 no-append physical placements. The first 94 virtual owners also reproduce 39185, while on the 35-row remainder 2,561 scores differ by up to .007984. All molecule and assignment projections in worst case 1824 match exactly. First differing outputs at the exposure network's first 16→16 BF16 linear projection. 620 differences with identical inputs. They equal one separately rounded BF16 bias addition at M=35×96. The M=128×96 source fuses bias before rounding. The separate rounding occurs at lengths 2048, 3072, 3360 and 4096, and the fused path at 1024 and 6144 through 524288 among the lengths probed. Fix just this operation by computing the entire owner-independent exposure function once in 128-row batches. Retain the original 96-wide axis, permitting at most one partial block. No molecular work, incidence or policy comparisons are padded for shape.

### 2026-12-12 · Full numerical controls and issuance

Apply the identical prespecified 10 controls using fixed 128×96 exposure batches, simultaneously checking no addition and exact 48+48 acquisition splits. Numerical and displayed-order gates unchanged. Approved priority 2, mlq + gpuscope, 1 CPU 4 GiB host 6 GiB device 38s cap. Predicted 25–28 GPU-s, .008 CPU-h, 3.8 GiB RSS 2.3 anonymous 4 GiB device vs ~9s source authentication, ~.92 GiB appended measurements and events transferred and ~2–6s on device from warm scoring in 39472. Persist only all-owner physical corrections and control statistics, no query or grade inspection. Grade only after verification under 2 CPUs 4 GiB 60s .006 CPU-h each, ~2 GiB peak RSS 1.5 GiB anonymous vs original frozen references, 8192 family draws and formation of all 17 paired contrasts in the same call.

### 2026-12-12 · Residual drift

39611 stopped prepublication after 10.09s. No exposure-fit drift was permitted. Historical empty extension retains 184 discrepancies out of 108,096 (max .004764 RMS .0000326). Combined and split controls show almost identical drifts. No displayed-order differences on the role. Use the balance of the authorized numerical work for the same layer trace on all historical owners with fixed reliability. Priority 2 GPU 1 CPU 4 GiB host 6 GiB device 21 s cap vs 39581, predicted ~9 GPU-s .003 CPU-h 2.4 GiB RSS 1.6 anonymous 2 GiB device. No grades.

### 2026-12-12 · Second residual trace and conservation

39622 isolated a second change at the final 32→1 K1 event output. Worst historical owner 964 had one changed score of 128. Event, message, hidden and K2 inputs were identical. Two event logits differed by .015625 at flattened length 627,200 vs 117,760. Probing the identical inputs at each shape, differences vanish at 65,536, 98,304, 117,760, 131,072 and 262,144, recur at 2,048…49,152 and 524,288. No change in scores or training weights. Balance 32→1 projections into chunks from 65,536 to 196,608 with no graph padding. The 48+48 conservation control now restores the original 96-mark reduction order after the joint posterior and mark evidence, avoiding an additional subtract-and-add of the same normalizer. Both original and augmented scoring paths retain their declared response strengths. Preserve the numerical thresholds and all policies unchanged. Approved 32s priority 2 GPU with 4 GiB host, 6 GiB device and 1 CPU, 18–25 GPU-s full, .0065 CPU-h, 3.8 GiB RSS 2.3 anonymous and ≤4.8 GiB device based on 39611's 10.09s and 39472. CPU fixtures same as 39608. No grading until issued.

### 2026-12-12 · Preserve the original kernel shapes end to end

39648 reduced drift on the first role, but one rare score still exceeded tolerance (max .00274, RMS .00000834, no displayed changes). No grade. Replace all matrix-specific mitigations for the reference with the actual 39185 scheduler, batch size and every original shape. Additional pages compute their own marks in variable-capacity windows. Map their sparse sent messages to the shared original directed cut positions before any response is integrated. Keep one original reference pass per policy, requiring unanchored zero-weight response to match bitwise. Direct no-append and disjoint 48+48 mark-space replay share the actual source geometry. The two pages have independent per-peak K1 competition keys and K2 rate sums, with common directed K1 messages. Reassemble only for the final 96-wide conditional sum. Every added occurrence of an unmasked owner is charged once. No policy changed.

39694 exercised exact compact and partitioned conditional arithmetic and exposed an incorrect synthetic cost budget for the masked duplicate test. Raise only the synthetic third row cost and target to create the intended two windows. CPU fixtures same as 39608. Priority 2 GPU via mlq + gpuscope, approved 38s limit, 1 CPU 4 GiB host and 6 GiB device. Estimate 22–30 GPU-s .008 CPU-h 3.8 GiB RSS 2.3 anonymous and peak 5 GiB device incl additional sparse per-block states vs ≈10 CPU-s original readers, ≈1.5 GiB resident device input and ≈3 GPU-s warmed scoring. If another discrepancy exceeds the declared limit, preserve the failure and keep grades closed until after FIT issuance.

### 2026-12-12 · Final exact publication

39696 passed all five fixtures, including equality to the source reader when the first 96 measurements move to two separate mark spaces. [39698 issue](../../data/tmp/discovery_observed_tail_power_20261212/issue/receipt.json), b5f057ad. The actual path uses [source-shaped owner batches](../../scripts/discovery/observed_tail_power_native.py), avoiding changes to the GEMM algorithms by retaining all original measurement positions under the original 39185 batch schedule. The variable-sized path remains a numerical diagnostic alone. Of 108,096 historical and 180,580 prospective live placements, all were bitwise identical to original independent 39185 in each of the following controls.

1. Unmodified original with no added information.
2. Split retained 48+48 with separate peak key spaces, common directed messages and final original exposure order.
3. Every added measurement present with its dose and added message set to zero, before applying the signed offset.

Measured 13+20 original source blocks and 81+222 additional windows, peak grouping 1,583 virtual rows. The reference stayed active while the extra blocks were streamed. 3.76s combined scoring for all ten policies and both independent controls, 4.22s combined setup, 15.53 CPU-s total including authentication, 2.72 GiB anonymous, 4.29 GiB mapped RSS, 2.37 GiB device reserve. Peak host memory reflects simultaneous measured and direct event blocks during staging. The original caps did not require allocating the largest additional group as a dense batch.

[39705 history](../../data/tmp/discovery_observed_tail_power_20261212/history_grade.json), 2f88366a, and [39706 prospective](../../data/tmp/discovery_observed_tail_power_20261212/prospective_grade.json), 639bb6de. CPU 15.37/13.90s, peak RSS 3.00/2.92 GiB and anonymous 1.31/1.35 GiB. All raw rosters, candidate order, family clusters, answer aliases and the original correction were authenticated independently. Simultaneous 95% limits over 17 comparisons with 8,192 family bootstraps on each role. Historical score uses the original mixed exact protocol. Prospective scores use all 1,438 eligible owners including misses. Conditional NLL is measured only on retained answers.

| Dose | History mixed | Prospective | Δ prospective vs zero, simultaneous 95% | Retained NLL prospective |
|---|---:|---:|---:|---:|
| zero | .481198 | .718066 | 0 | .9583 |
| all | .321351 | .460816 | −.257250 [−.287591,−.226910] | 22.4951 |
| repeat | .428161 | .516916 | −.201149 [−.229057,−.173242] | 12.8163 |
| other | .360702 | .638173 | −.079893 [−.099702,−.060083] | 7.5689 |
| first | .468713 | .717138 | −.000928 [−.009064,+.007208] | 1.0375 |
| power | .477881 | .717198 | −.000868 [−.006030,+.004295] | .9767 |
| **repeat_power** | .481367 | .719153 | +.001087 [−.003527,+.005701] | .9590 |
| flat | .482249 | .718665 | +.000600 [−.004239,+.005438] | .9580 |
| uncapped | .473335 | .708278 | −.009788 [−.020318,+.000742] | 1.2522 |
| no_feedback | .480841 | .719000 | +.000934 [−.003535,+.005403] | .9607 |

Primary historical Δ+.000170 [−.002974,+.003313], one top-1 rescue and one spoil. Prospective nine rescues and six spoils, well below the predicted point gain. Preserving the exposure cap vs the same repeats without the cap improves prospective RR by .010875 [.001759,.019992]. Allowing the added K1 messages improves point RR by .000153 [−.002860,+.003167]. The effect of the cap is identifiable here. Unit power incurs very high conditional NLL despite the repeated physical matches. One likely failure is that the observation model was fit to the largest retained marks and treats repeated physical witnesses as new independent draws. Exposure scale, conditioning on the retained acquisition and the selector bias all remain candidates, as they were not fitted or separately identified by this experiment. This is evidence against direct extra likelihood accumulation under the frozen reader. It leaves open fitting acquisition-level reliability and conditional novelty from all measured responses. No promotion or outcome-based tuning.
