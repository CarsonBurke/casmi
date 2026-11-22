---
date: 2026-11-21
line: omni-full
arm: cross-model-np-losses-the-held-row-guard-and
status: completed
result: forward models share the NP gap (omni-kin2 RR synthetic .694 vs NP-like .402; failure Jaccard .62-.71); held-row guard costs board mix -.0047 [-.0093,-.0009]; conditioned c2_q null (served weights 5/5)
topics: omni, np-chemistry, shortcut-leakage, decision-layer-2q
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26823 at b2b89c7b
---
### 2026-11-21 · omni-full: cross-model NP losses (forward models), the held-row guard, and conditioned c2_q · results

**Cross-model split (pre-registration dbfdb77), forward models only.** Regime: S1 non-e180, synthetic (NP-likeness < -0.5, n 115) against NP-like (> 1, n 237), "all" rivals, u alone, Morgan r2/2048 Tanimoto to the truth (every cell has SMILES). Script `data/tmp/omnifull_20261120/xmodel.py`, 19 CPU-s. inv_v3 is not read; it still needs its GPU scoring.

| model | RR syn / NP | gap [95%] | gap, rivals < .5 only | unrelated (≤ .2) pair-beat rate, syn / NP | close (≥ .5) pair-beat rate, syn / NP | NP truths beaten by a close rival |
|---|---|---|---|---|---|---|
| omni-kin2 | .694 / .402 | +.293 [.214, .378] | +.148 [.067, .229] | .031 / .045 | .082 / .184 | 63% |
| kin2 | .615 / .339 | +.276 [.195, .355] | +.169 [.086, .252] | .048 / .083 | .118 / .200 | 67% |
| fwd-v2 | .668 / .363 | +.305 [.220, .388] | +.197 [.116, .276] | .038 / .096 | .097 / .195 | 65% |

Jaccard of failing NP-like truths (RR < .5): omni/kin2 .71, omni/fwd-v2 .62, kin2/fwd-v2 .67.

Against the predictions:
- **Hit:** all three gaps lie within ±.06 of omni's (+.28 to +.31).
- **Miss:** unrelated-structure losses at ≥ 5× synthetic's rate. On S1 the NP/synthetic ratio is 1.4× (omni), 1.7× (kin2) and 2.5× (fwd-v2).
- Diagnosis of the miss: S1's synthetic baseline is high. Rivals at ≤ .2 beat synthetic truths 3-5% of the time on S1, against 0.2% on S2. The 25-50× ratio in the omnifit correction came from S2. fwd-v2 trained on S2's molecules and omni is warm-started from that lineage, so S2's synthetic truths are probably not unseen by these models. That is a hypothesis, untested.
- Revised reading: on never-trained molecules, NP-like truths lose more to both close and unrelated rivals, by about 2× in each case, and about two-thirds of NP-like truths are beaten by a close analogue. Ranking only against rivals below .5 keeps half the gap. The forward family's failures overlap heavily. The family shares a lineage, so this does not separate identifiability from architecture. That needs inv_v3.
- The unrelated-structure audit drops from "sharpest lead" to one lead among several.

**The held-row guard (readout.held_rows).** The S2o-nbL refit without held and confirmation-key negative rows dropped 2,557 rows; the training-query count is unchanged at 2,437 (1,095 CPU-s, peak 4.38 GB). Both arms read + 2q, as served. Read is guarded minus the unguarded fit that shipped (`data/models/ranker_s2o_nbl_omnikin2`), paired, 2,000 stratified draws:
- Board mix -.0047 [-.0093, -.0009]. Bench mix -.0014 [-.0035, +.0008].
- The loss is on np: C2 -.0135 [-.030, .000], C3 -.0185 [-.034, -.005].
- Control: the same refit dropping the same number of random non-truth, non-held negatives from the same queries (`nblg_ctrl.py`, 1,105 CPU-s, one draw). Board mix -.0001 [-.0023, +.0022]; np C2 +.0002, np C3 -.0082 [-.025, +.009].
- So most of the loss is the guard, not refit perturbation. It is one control draw, so the np C3 part is partly noise. The held negatives were informative hard negatives for NP queries: held panels are NP-heavy.
- The strict model is the guarded one. The shipped S2o-nbL trained on 2,557 rows that the exclusion forbids, including 3 confirmation keys, none of them truths. Its dev numbers overstate the strict model by about .005 on board mix.

**Conditioned c2_q (pre-registration 09f48b3).** This run used the unguarded S2o-nbL scores; 787 CPU-s.
- cq-row picks (w_nr 2, w_lo 2, tau +inf) in all 5 folds. That is exactly the served fusion, so every cell's delta is 0. The in-sample best is also the served fusion.
- cq-gate deviates in one fold: board -.003 [-.009, +.001], C1 pooled -.012 [-.027, .000].
- The decision rule fails on all three conditions. The w_lo < w_hi direction is never chosen in cq-row (0/5 folds). + 2q stays.
- Diagnosis (`cq_diag.py`): the grid never reached the boundary the mechanism needs. cq-row's taus were percentiles over np/pub library rows: -6.5, -4.2, -2.0. Most library rows are rivals that already rank below the truth (pub C2 median lm_llr -4.0).
  - Library rivals ranked above the truth sit higher: pub C2 median -1.8 (IQR -3.2 to -0.1), pub C3 -3.1.
  - Library truths (C1) sit at np +1.2, pub +2.4.
  - lm_llr does separate library truths from library rivals above them: AUC .84 (pub C1), .88 (np C1).
  - At tau ≤ -2, a w_lo discount hits mostly rows that are already harmless and spares about half of the harmful ones. So this null does not test the mechanism.

