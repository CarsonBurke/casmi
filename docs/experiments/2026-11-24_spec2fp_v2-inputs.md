---
date: 2026-11-24
line: spec2fp
arm: v2-inputs
status: completed
topics: inverse, eval-protocol, shortcut-leakage, training-recipe
code: scripts/spec2fp/v2_lists.py
result: 62,542 lists (4,085 native, 58,457 added); v1 shuffle broke 99.57% of assigned-or-reassigned formula pairings and 98.42% of weights; mass control moved 99.84% of peaks by >.02 Da.
---

## 2026-11-24: v2-inputs (spec2fp)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

## 2026-11-24 · Expanded fit lists and spectral controls

[Resident v1](2026-11-24_spec2fp_resident-fit-pack.md) supplies the audited training-only owner bank, existing bits and the 4,085 native hard lists. Metadata gives 12,501 NP and 49,140 other-public distinct anchors with a metric-key-distinct measured same-formula rival before removing native anchors. Keep the native lists as an exact prefix and add approximately 57,000 fit-only public anchors using same-formula measured rivals. Select by cached Morgan r2 proximity, verify archive, role, exact formula, key and external embargo before publishing. Reuse the existing bit bank. About 1.92M fingerprint intersections and signed index/table reads give a 2–5 CPU-s analytic floor. Forecast 15–40 CPU-s and .5–.9 GiB anon, with a 1.5 GiB cap, two CPUs and 120 s attempt.

For the [v1 association-shuffle arm](2026-11-24_spec2fp_held-ranking-gates.md), audit exact physical acquisition lanes and the fraction of valid peaks whose intensities or annotations change. Predict more than 85% of annotated peaks lose their original pairing. The additional control randomizes within 25 Da bins, with precursor side preserved, and reannotates under the same fixed formula. Expect .80 or more of valid m/z values to move by >.02 Da with unchanged numbers of peaks, acquisition metadata, and weight values. CPU floor is about 1 CPU-s for 3,569 top-peak selections and reads plus the existing annotation kernel. Forecast 2–16 CPU-s, .8–1.3 GiB anon and less than 5 MiB new evidence. Use two CPUs, 2.5 GiB cap and a 60 s attempt. All preparation uses zero GPU.

## 2026-11-24 · Input and association audit

CPU jobs 25144 and 25143 completed in 1.92 and 3.70 measured CPU-s, with .78 and .53 GiB peak anon. The sidecar has 4,085 native lists followed by 10,136 measured NP and 48,321 measured other-public lists. Their 513,494 measured rivals reuse original bit rows. Among the added NP lists, 3,148 nearest rivals have r2 Tanimoto at least .6, and 1,568 at least .8. The larger direct supervision includes all these lists without resorting to held queries or fingerprint re-derivation.

The v1 within-acquisition shuffle changed 79,055 out of 80,321 valid intensity attachments (98.42%) and 74,386 out of 74,707 instances annotated before or after (99.57%). It preserves raw measured m/z and the separate channel marginals. High rank correlation cannot be attributed to an accidental whole-token reordering. The mass control moves 80,192 m/z values beyond .02 Da (99.84%) with median move 7.018 Da, holds observed precursor side and coarse mass bin, and reduces annotation support from .8454 to .2098 of square-root-intensity weight. Keep this stronger but distribution-shifting intervention separate from the association test.
