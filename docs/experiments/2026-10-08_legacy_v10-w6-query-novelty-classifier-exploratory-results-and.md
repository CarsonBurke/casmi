---
date: 2026-10-08
line: legacy
arm: v10-w6-query-novelty-classifier-exploratory-results-and
status: completed
result: query novelty classifier AUC ~0.815 (weighted .79); fixed nest mixture +0.0078 (SE .0056) vs classifier-free nest mixture, +0.0057 on bag of 8; below +0.013 bar, not adopted
topics: decision-layer-2q, c3-absent-truth
moved_from: ABLATIONS.md line 1100 at b2b89c7b
---
### v10 W6: query novelty classifier, exploratory results and continuation audit (2026-10-08)

Existing completed results in `data/tmp/v10_novel/e7.log` compare a query-level LightGBM classifier and a
known/novel nest mixture on the guided shortlist. Features pool score shape, source-score gaps, counts,
top-candidate similarity and per-peak fit surrogates. The mixture preserves within-nest order. These are
historical exploratory results, not a new independent validation at continuation.

| stage-2 input | np+pub AUC (weighted) | fixed mixture vs classifier-free nest mixture, calibrated diff (query SE) | cross-fitted mixture vs same control |
|---|---|---|---|
| single fit | 0.815 (0.799) | +0.0078 (0.0056) | +0.0085 (0.0048) |
| bag of 8 | 0.813 (0.789) | +0.0057 (0.0057) | +0.0027 (0.0066) |
| environment-prior bag | 0.818 (0.779) | +0.0028 (0.0062) | -0.0040 (0.0071) |

Against the weaker novel-constant control, fixed-mixture gains appeared to be +0.0186 / +0.0157 / +0.0182.
Classifier-free nest normalization explains much of that difference. Its own gains over the raw incumbent
were about +0.011 for the single and bag inputs. Adding it to the environment arm loses on np/pub C3;
complementarity is not established. The earlier all-feature AUC 0.850 fell to 0.810 after popularity/routes
were removed; the experimental module excludes those fragile predictors.

The 106-query hard-C3 slice means nearest **COCONUT/LOTUS seed** Tanimoto below 0.6, not nearest structure in
all databases. Fixed-mixture unweighted RR differences on it were +0.027 / +0.027 / -0.008 against the weaker
control. The PubChem-inclusive distance gate remains unmeasured.

**Validation limits.** Historical fitting and fusion selection used np labels. Globally OOF stage-2 inputs
do not make stacked OOF evaluation independent: other-fold source scores can depend on outer-test labels.
Valid stacking needs nested source-model fitting and inner-only calibration. The three input arms are not
eight paired classifier/baseline refits. Query SEs omit fit variation, composition uncertainty and selection
over the explored arms. The harness also omitted one empty-shortlist pub C2 query and renormalized available
weights, slightly overstating absolute scores. Calibration uses the fixed posterior mean composition.

**Decision: not adopted or submitted.** Incremental evidence against the stronger control is below the
+0.013 bar, and the frozen-np/nested/adoption protocol has not been met. This does not establish that query
novelty detection cannot help. Reusable experimental code remains in `.worktrees/omni/src/casmi/novelty.py`.
Continuation fixes remove zero-weight excluded pools from LightGBM datasets, preserve missing evidence,
validate counts/peak bounds, and require an explicit stage-2 query-fold map so subset queries cannot silently
change folds. New classifier defaults use pub/e180; saved historical models are unchanged and need refitting
before use. **Validation completed:** mlq 12139 passed 25 tests; 12141 reproduced all six saved fixed-mixture
RR arrays exactly (2,749 queries, including all 250 np; 1,371,319 finite candidate rows per arm). Corrected
single-arm features matched the historical values within 1e-12 with no infinities. Local feature computation
took 8.4 s; this is not a T4 end-to-end timing. Ruff also passed. Detailed evidence:
`data/tmp/v10_novel/HANDOFF_REPORT.md` and `handoff_audit.json` in that directory.

**Calibration provenance clarified.** The fixed composition above comes from `v10_eval/cal_heldout.log`:
it holds out only the npv_s2 LB result, uses 102 np queries plus pub/e180, and omits the e7/v2base cleared-score
extras. The fixed obscurity 0.75 approximates its posterior mean; it does not average over the joint
composition/obscurity posterior. These limitations do not alter the decision against deploying W6. The
continuation reconstructs and retains the frozen posterior for the new candidate-prior comparison, with
corrected cleared-score handling reported as a separate sensitivity rather than selected on the new result.

