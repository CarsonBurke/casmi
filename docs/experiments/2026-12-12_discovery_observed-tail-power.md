---
date: 2026-12-12
line: discovery
arm: observed-tail-power
status: running
result: unknown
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
