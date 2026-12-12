---
date: 2026-12-11
line: v33
arm: endpoint-choice
status: completed
result: "126 held training moves. Path model .56746 vs .57341 local. Site ratios .77183 vs .80754 shared calibration, −.03571 [−.06202,−.01172]. On 537 training moves cross-fit −.00652 [−.01772,.00378]."
topics: forward-model, training-recipe, eval-protocol, neural-ranker
---

## 2026-12-11 · Before the fit

Can [paired displacements](../ideas/counterfactual-ion-shifts.md) predict which site is correct from one measured acquisition? Records search found [fixed analog shifts](2026-11-26_codex-modifinder-align_site-diff.md) winning 12/18 positional pairs with no incremental W1 gain, and [local direction](2026-12-11_v33_ion-direction.md) at .57341 single on 126 one-end neighbours, .50798 on 94 with equal one-cut sets. [Historical SMILES audit](2026-12-11_discovery_np-structures.md) found countervailing correct incumbents. No historical queries or answers enter this comparison.

Use only the signed [16,850 matched training pairs](2026-12-11_v33_paired-ion-teacher.md) with global fold one, same scan, roster and held local component 0 as [the projection](2026-12-11_v33_response-inputs.md). Fit on folds 1–4 exact one-end pairs with both scans nonempty. Include eligible low-similarity training pairs. Freeze the 126 near one-end fold-zero pairs, 94 equal one-cut plus 32 differing. Recover exact bridge witnesses from H-capped marked graph certificates and derive the alternate attachment on each candidate independently. On paths separating the two sites with intact moving group, compare observed support at the candidate mass to the counterfactual displaced by the residue minus H under the same valid ion channel. Include the local chemistry and intensity of products cutting the changed bond. Keep alternative scan and co-detection labels out of the feature computation and avoid using the in-sample teacher as a predictor.

Train signed, origin-free ridge logistic models on one scan at a time with both orientations. An odd linear margin forces exact sign reversal. Compare a query objective to a joint training objective also rewarding correct ordering of the two measured scans. Use physical-only unlocalized match channels, displaced paths alone, full evidence, deletion of local shifted-ion contrasts, count-only, and one-cut controls. Primary standalone full evidence. Choose ridge penalty and auxiliary ordering weight on training folds only, family-disjoint out-of-fold directional accuracy on near pairs breaking ties by lower logistic loss. Keep all ablation reads. Compare against locked local_query, chance and zero evidence, reporting half-credit single, exchange and both. Include component paired 95% intervals and the conditional equal-one-cut set. Expect ~.60 primary, ~.55 equal-one-cut. The uncertainty of 126 pairs can swamp these differences. No release decision.

Run scripts.v33.endpoint_choice via cpujob 3 CPUs with 5 GiB cap, no GPU. Roster and cached graphs are the floor, one exact bridge certificate per eligible atom orientation after cheap graph rejection and one joined scan per eligible pair and candidate. Lower bound ~9 CPU-s and 1.2 GiB including imports. Predict 25–95 CPU-s (.007–.027 CPU-h), 2.8 GiB process RSS and <2 GiB anonymous using mapped stores. Unit fixtures ~5–20 CPU-s and ~.8 GiB with Numba builds. CPU-only, no protected roster, persistent data product or shared file edits.

### 2026-12-11 · Coverage check correction

36754 passed four synthetic tests in 8.41 s with .57 GiB anonymous. 36757 stopped before matching ions or fitting, 5.78 CPU-s, 1.18 GiB process RSS. The anatomical check expected all 538 near training moves to have two nonempty scans, but only 537 passed. One of the five previously registered empty training scans has similarity .62069. Verify all 538 structurally, then remove any pair with an empty scan per protocol. Retain the exact 126 held. Same job budget.

### 2026-12-11 · Path results and registered follow-up

36765 took 5.20 CPU-s in scope, 1.253 GiB process RSS and .504 GiB anonymous. Cached Numba code and the graph rejection filter made the predicted floor too conservative. Training comprised 614 moves including 537 near after excluding one incomplete near pair. Training-only CV picked ridge .5 and auxiliary exchange .5 with .56704 near accuracy. On 126 held moves in 116 formula-skeleton components, 233/252 directions had at least one observed peak admitting a feasible displaced fragment. Full .56746 single, .22222 both correct, .61111 exchange and .01587 ties. Single minus local_query .57341 was −.00595 [−.05385,.04104], 2,048 component resamples. Removing auxiliary exchange gave .56349, removing localization .56548, shifted terms alone .52579, removing displaced mass comparison .57937, dropping intensity .58730, one cut .56151. Full minus no counterpart −.01190 [−.03841,.01210]. Among 94 equal one-cut moves full .51330 vs .50798 local_query. Other 32 full .72656 vs .76563. Path availability alone scarcely tells us which site accounts for an observed peak, especially when either graph can give it.

New control [36744](2026-12-11_v33_physical-correction.md) raised raw FoldA from .76389 to .80754 on the same 126 by calibrating shared intensity. The [response transformer](2026-12-11_v33_response-judge.md) gave .74008. Use their frozen scores as controls, never fit features. This is follow-up on an already exposed development population. Keep every held measurement outside all fitting and normalization.

Repeat the conditional 36744 objective on the same 13,646 training pairs and require equivalence of the unmodified fit to its frozen scores. Add interactions only for the 614 valid training moves. Compare predicted and observed relative intensity of ions from the changed site, first against shared ions from the same scan, then specifically against observed displaced companions of the moved group. Apply symmetric weights, keep candidate-specific evidence signed and make any pair without usable ions contribute zero. Primary model adds whole-scan relative calibration plus site-specific and exact companion terms to the shared 100-coefficient basis. Use the original ridge gradient 16 and 4x more shrinkage on extra features scaled by endpoint training RMS. Compare deletion of localization, deletion of exact companions and a separate midpoint penalty on training acquisitions to discourage scan-invariant structural preference. Use a fixed .05 times squared midpoint in each weighted endpoint pair loss. Preserve all first-read strata and paired intervals. Predict .80–.83 single on endpoint and a small gain, if any, over the strong control.

CPU-only via cpujob with the same caps as before. Minimum ~7 CPU-s, 1.3 GiB RSS for the original path extraction plus one reduction over the shared tape and one solver. Predict 16–50 CPU-s (.005–.014 CPU-h), 2.1 GiB RSS, <1.4 GiB anonymous using mapped stores. Fixtures including solver gradients and symmetry ~5–20 CPU-s and 1 GiB RSS.

### 2026-12-11 · Nested fit and variance check

Job 36839 passed all six tests in 5.11 s, .49 GiB anonymous. 36842 took 6.88 CPU-s in scope, 8.02 CPU-s process, 1.36 GiB process RSS and .614 GiB anonymous. Replay of the shared correction matched all frozen control signs and margins within 1e−5 mixed tolerance. 596/1,228 training and 106/252 held acquisitions had an observed displaced companion with positive predictions for both ions from both structures. Across the 106 held scans there were 468 such pairs.

| Signed decision | Single 126 | Both | Exchange | Equal 94 single | Other 32 single |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local query | .57341 | .21429 | .61905 | .50798 | .76562 |
| Response transformer | .74008 | .52381 | .80952 | .69947 | .85938 |
| FoldA raw | .76389 | .55556 | .84127 | .71543 | .90625 |
| Shared correction 36744 | .80754 | .63492 | .85714 | .76330 | .93750 |
| Add endpoint whole-scan relative intensities | .78770 | .61111 | .85714 | .73670 | .93750 |
| Also localize to sites | .77976 | .58730 | .83333 | .72606 | .93750 |
| Also compare exact companion ratios, primary | .77183 | .57143 | .83333 | .72074 | .92188 |
| Plus train midpoint penalty | .78373 | .58730 | .83333 | .73670 | .92188 |

Primary minus 36744 was −.03571 [−.06202,−.01172], 1 improved versus 10 worsened pairs, −.04255 [−.07880,−.01077] among 94 equal one-cut. Primary minus relative-only was −.01587 [−.04000,.00806], minus no-companions −.00794 [−.03073,.01230], minus raw +.00794 [−.02842,.04400]. Intervals resample components. Most of the deficit appears on the equal subset where both candidates can explain the same masses.

To distinguish a check on 126 moves from a systematic failure, retain the five nested fits exactly as specified, now cross-fit each within the 13,646 training pairs, always excluding the entire validation fold from fitting shared and local moments and coefficients. Report single, exchange, mean Bernoulli loss, absolute pair midpoint and the training resubstitution gap on 537 complete near moves. A weak conditional signal predicts improved in-sample loss alongside flat or worse out-of-fold loss relative to 36744. The held block remains excluded from this diagnostic. No new model selection. Same resource caps. Predict 10–30 CPU-s (.003–.009 CPU-h), 1.7 GiB process RSS and <1.2 GiB anonymous. Original job plus 20 shared solves sets a floor near 8 CPU-s and 1.36 GiB.

### 2026-12-11 · Four-fold check and interpretation

36864 passed seven tests in 2.31 s, .47 GiB anonymous. 36866 replayed the held results and ran all cross-fits in 5.09 CPU-s in scope, 6.20 CPU-s process, 1.72 GiB process RSS and .599 GiB anonymous. Reusing the same features for all fits and compiled kernels brought this under the rough floor. Reproduce with `scripts/host/cpujob --mem 5G --threads 3 --name v33-ep-nested-cv --time-limit 56s -- env CUDA_VISIBLE_DEVICES='' NUMBA_NUM_THREADS=3 POLARS_MAX_THREADS=3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PWD/.venv/bin/python" -u -m scripts.v33.endpoint_choice`.

| Training cross-fit on 537 moves in 475 components | Single | Exchange | In-fit loss | Validation loss | Mean absolute midpoint |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared calibration | .77561 | .86778 | .42389 | .42735 | .81612 |
| Add whole-scan relative intensities | .78026 | .85661 | .42139 | .42615 | .89657 |
| Also localize to sites | .77188 | .86592 | .41835 | .42600 | .92709 |
| Also exact companion ratios | .76909 | .85661 | .41634 | .42485 | .93266 |
| Plus midpoint penalty | .76816 | .86034 | .42435 | .43175 | .66778 |

For all ratio terms together, the contrast with shared calibration was −.00652 [−.01772,.00378] single and −.00250 [−.00652,.00161] loss. In-fit loss improved by .00755. The acquisition-invariant component of the signed margin grew in absolute value, and penalizing it reduced magnitude without improving decisions. The training cross-fit did not replicate the entire held deficit. Both checks give little support for the new terms as a decision override. These intervals condition on predictions, so omit uncertainty in training new fits.

Keep 36744 as the stronger development control. A displaced ion can coexist with unrelated explanations from either graph. This implementation assigns the full measured intensity to each eligible displaced pair, even where a high-probability competing cleavage could explain it. A stronger test would split an observed peak among competing reactions with calibrated responsibilities, then score the change in expected contribution of the moved substructure including absent products. We did not test that allocation. This study only measures internal matched training acquisitions. It provides no estimate for a submission population or for moving the generated candidate ahead of a catalogue candidate.

Code [fit and replay](../../scripts/v33/endpoint_choice.py), [alignment](../../scripts/v33/endpoint_choice_geometry.py), [path joins](../../scripts/v33/endpoint_choice_ions.py), [signed model](../../scripts/v33/endpoint_choice_fit.py), [nested intensity fit](../../scripts/v33/endpoint_choice_calibration.py), [tests](../../tests/test_v33_endpoint_choice.py).
