---
date: 2026-11-24
line: analog-ctx
arm: peak-attribution
status: completed
topics: analogs, shortcut-leakage, eval-protocol
result: "Fixed-reference peak shuffle preserved np500 MRR (.3246 right, .3269 shuffled) and the ≥.8 near-isomer advantage (.2474, .2513). Fused right−shuffle lost .0169 [−.0324,−.0004]."
code: scripts/analog_ctx/attribution.py
scratch: data/tmp/analog_ctx_20261124/peak-attribution.json
---

## 2026-11-24 · Isolate the peak-specific score

The [held-out gate](2026-11-24_analog-ctx_held-out-gate.md) measured .981 median within-list rank correlation on np500 when the retrieved analog roster, exact formula/precursor compatibility and graph mapping remain fixed and the donor peak associations are cyclically shuffled. That control disrupts alignment at specific query peaks while preserving donor choice and each channel's evidence distribution. `casmi.records find 'held-out-gate'` identifies the frozen fit and comparisons.

**Prediction.** The fixed-roster shuffled score stays within ±.02 MRR of the right score on np500. Right minus shuffled has standalone MRR below .25 and adds less than +.01 over the unfitted kin2 + S1-P xe fusion. Report full and near-isomer reads. Keep these as diagnostics from already scored predictions, with no new model fit or selection.

**Compute.** One projected read of the signed np500 scores and score archive, then grouped expected RR@25. Forecast <.003 CPU-h, 0 GPU-s, peak anon .65 GiB, minimum .15 GiB for projecting and grouping 303,162 rows. Use the existing read code.

### 2026-11-24 · Result

Job 24996 measured fixed-reference shuffle MRR@25 .3269 versus .3246 on np500. Right minus shuffled was .2822, above the registered .25 bound. Fusing that difference with kin2 and S1-P xe lost .0169 [−.0324, −.0004]. At nearest-rival Tanimoto ≥.80 the original score was .2474 and its shuffle .2513, against the guarded scalar's .1903. The standalone near-isomer advantage survives the intervention. The measured gain is consistent with reading the donor graph and aggregate match evidence. The learned score does not establish a gain from assigning shifted ions to specific atoms. This defined shuffle preserves donor choice and the multiset of matched ion features, so it cannot separate those two surviving channels. [Read receipt](../../data/tmp/analog_ctx_20261124/peak-attribution.json)
