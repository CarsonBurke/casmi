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
