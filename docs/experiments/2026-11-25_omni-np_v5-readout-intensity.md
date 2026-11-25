---
date: 2026-11-25
line: omni-np
arm: v5-readout-intensity
status: running
result: V4 R loss crosses over by likelihood selector. W1 V4-selected pairs 1060 vs 673 adverse V4/Kin2, Kin2-selected 710 vs 1079. NP500 180 vs 130 and 140 vs 176 respectively. Wrong-spectrum subtraction lowers V4 NP500 R .05193. Controlled treatment pending.
topics: omni, forward-model, training-recipe, eval-protocol, shortcut-leakage, architecture
---

## 2026-11-25 · Locate the remaining readout loss and test continuous intensity evidence

The [V4 read](2026-11-25_omni-np_v4-two-stage.md) finds NP500 R-only .50416 versus Kin2 .57872, W1 .30711 versus .33749 and a heavy/minor H1 penalty on 24/34 of V4's own likelihood rivals. V4 likelihood plus Kin2 R reaches .60934 on NP500 and .35257 on copy-qualified W1. These fixed swaps establish some gross readout headroom, with different margins by panel. Historical Kin2 training and the V4 clean recipe also differ in source mix, exposure and optimization. The [Kin2 audit](2026-11-25_omni-np_kin2-gap.md) and [V3 donor audit](2026-11-25_omni-np_v3-same-ion.md) constrain those interpretations. The [Stage 3 gauge study](2026-11-25_gemini_isoformer-stage3-libv2.md) shows why reducing a mean squared pin over many absent-truth columns can hide residual truth-column bias. Its head and population differ from native Omni.

The [24-arm W1 autopsy](2026-11-25_w1-autopsy_family-refits.md) reaches .34748 with a family-OOF LightGBM refit on the exact K128 support and 2,736 copy-screened bags. Its 18 columns are raw, gap, percentile, formula-gap, formula-max-gap and formula-mean forms of `fwd_ll`, `fwd_explained` and `fwd_readout`. The latter includes measured intensity and spectrum-relative rival density. This is evidence for the combined forward family. Raw log-likelihood already weights peaks by their measured sqrt-intensity in both historical forward and native Omni, so the new test concerns the conditional discrepancy between a predicted intensity pattern and observed marks at independently assigned m/z. The [matched guarded forward read](2026-11-24_simdata_matched-forward-read.md) records historical pretraining overlap on NP500. Keep its historical weights out of the new fit.

**Before the saved-score diagnosis.** Join signed FP16 native channels on exact physical rows and count one best drawing per metric key for each rank. On W1 and NP500 use the same truth and best rival selected by either native LL, score both readers on each pair, and show rescues and spoils, source and chemistry cells and same-formula slices. Compare the half- and double-R coefficients as diagnostics only. NP500 additionally has paired wrong-spectrum inputs on the same structures. Measure per-query right/wrong candidate correlation and the rank effect of subtraction at fixed score scale. Predict a positive V4 excess of adverse R comparisons on both NP500 common-rival selections and the largest W1 excess in the public pool. Predict that single wrong-spectrum subtraction recovers less than half the NP500 R gap. Shared wrong-query offsets can cancel under this diagnostic while useful R and wrong-spectrum noise can also cancel. Keep any inference about the optimization cause conditional.

CPU NP500 forecast .002–.006 CPU-h (minimum .0015), .7–1.3 GiB anon (minimum .5), 2.75 GiB cap and two slots. W1 .005–.014 CPU-h (minimum .003), 2.0–3.2 GiB anon (minimum 1.1), 4.5 GiB and three slots. Both use zero GPU and published scores only. The next training registration will depend on the signed data and gradients, without fitting coefficients to these outcomes.

### 2026-11-25 · Physical-rival crossover audit

| Frozen pair selection | Pairs | Kin2 adverse R margins | V4 adverse R margins |
|---|---:|---:|---:|
| NP500, selected by V4 likelihood | 495 | 130 | 180 |
| NP500, selected by Kin2 likelihood | 495 | 176 | 140 |
| Full W1, selected by V4 likelihood | 2,218 | 673 | 1,060 |
| Full W1, selected by Kin2 likelihood | 2,218 | 1,079 | 710 |
| Public W1, selected by V4 likelihood | 1,342 | 485 | 788 |
| Public W1, selected by Kin2 likelihood | 1,342 | 795 | 522 |

V4's estimated loss is strongly conditional on the likelihood used to pick the rival. All NP500 pairs in the comparison have the truth's formula. The same crossover holds within truth formula on W1. Holding the documented shared copy exclusions fixed, 2,103/2,196 W1 V4-selected rival pairs are same-formula and the adverse margins remain 1,047 V4 versus 666 Kin2. This is a comparison on the same physical truth/rival drawings within each row. The frozen selectors produce different pairs, so the crossover measures complementarity and leaves the training cause unresolved.

Median within-query correlation of raw R across right and wrong spectra on NP500 is .20993 V4 and .15099 Kin2. Subtracting the single observed wrong-spectrum R from the right-spectrum R moves V4 R-only from .50416 to .45223 (−.05193 [−.07563,−.02868]) and native joint from .60316 to .58484 (−.01832 [−.03502,−.00361]). The correction does not rescue the mismatch. That subtraction does not identify a pure candidate bias because the wrong observation retains its own spectral variation. Half-R gives .60358 NP500 and .33329 W1 versus native .60316/.33176. Doubling R gives .59255/.32965. A global scale change does not approach the swap gains.

V4 directly supervised only the strongest raw-LL rival on its guarded training lists. Its matched two-member term sees the sum of two physical margins. The centred objective and raw serving score can therefore disagree on individual rivals. The crossover motivates a controlled head-only continuation with broader, query-leading challengers, keeping native LL and gauge fixed across arms. It cannot distinguish insufficient hard-rival coverage from loss dynamics. The 18-column historical forward result mixes family-OOF ranking, likelihood, explained fraction and slate-relative readout. The new continuous-intensity experiment will use an explicit mark prediction from frozen fragment states and physical acquisition inputs, with its own held read.

CPU `26151` used 4.95 scoped CPU-s and .96 GiB anon. CPU `26152` used 9.45 scoped CPU-s and 1.73 GiB anon. Both audited the full archived tables without a refit. [NP500 audit](../../data/tmp/omni_np_v5_20261125/np500-audit.json) · [W1 audit](../../data/tmp/omni_np_v5_20261125/w1-audit.json)
