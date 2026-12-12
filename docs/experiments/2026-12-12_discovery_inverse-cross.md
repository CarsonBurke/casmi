---
date: 2026-12-12
line: discovery
arm: inverse-cross
status: completed
result: "38257 exposed 845, Stage A .16658 vs historical .28198 (Δ−.11540 simultaneous [−.15390,−.07340]). 38277 exposing separate score slopes by source changed 839 library-held decisions by −.00009 [−.00210,+.00174]."
topics: inverse, eval-protocol, architecture, dev-panels
code: scripts/discovery/inverse_cross.py
scratch: data/tmp/discovery_inverse_cross_20261212/
---

## 2026-12-12 · Does the earlier head and width conclusion generalize to the real retained rivals?

[38073](2026-12-11_discovery_refit-model-history.md) found a strong gain on a supplied-formula population from replacing the original Stage A head with a jointly trained inverse, and using 9,216 instead of 2,048 bits. [38215](2026-12-11_discovery_inverse-live.md) instead showed that the catalogue joint model trails the old Spec2FP-v4 on the 845 historical retained lists with search and writer rivals. They differ in architecture, data and training schedule. No record surfaced for the matched Stage A test on these offers. Reproduce the earlier comparison at fixed inputs before using these directions to improve the model. Split the spectrum score into explicit fingerprint and learned embedding parts to see which actually transfers. Key precondition is a verified physical projection across all four arms and both representations. Prior [density check](2026-12-11_discovery_refit-model-density.md) is strong reason to test raw and normalized bit-only scores separately. Include the incumbent and 38057 native scores. No optimization, no reordering of offers or candidate selection by label.

Predeclare matched contrasts for changing the objective/head at 2,048 and 9,216 bits and changing width under either objective. Include catalogued negatives versus the basic joint model, refitted Stage A vs legacy at the same width and catalogue vs legacy. Compare embedding-only and explicit-only at each endpoint. Include prior-inclusive raw logits at 38057 for a test of explicit prevalence. The prediction, before opening these new scores, is .149 M2 Stage A, .169 M2 joint, .136 wide Stage A, .164 wide joint, .17768 known catalogue and .28198 known historical Spec2FP-v4. The head gain at fixed 2,048 bits should survive but widening should lose most of its gain because the live retained slates contain far more near rivals. Expect at least .065 difference between M2 Stage A and the native incumbent from factors outside the head. Predict the learned embedding alone outperforms explicit in 38057, and raw bit logits alone are below .120. Report family-bootstrap simultaneous contrasts on all historical cases and member, masked and other strata. Hold 839 as a sensitivity. Never interpret as blind or public score.

Use the signed scoring inputs from 38197, no protected data, exactly 34,615 slots and 34,387 distinct literal drawings. CPU tests synthetic, cpujob 1 CPU 3G 30s, forecast 2–6 CPU-s and .78 GiB RSS against 1.5s/.4 GiB minimum. Single GPU issue via mlq and gpuscope 2 CPUs 4 GiB host 4 GiB device 28s. Predict 4–11s lease, .003 CPU-h, 2.2 GiB RSS and 2.8 GiB GPU, vs ~3s authentication, 1.2 GiB RSS and 1.1 GiB GPU based on 38205. Share decompositions in the same scoring pass. No duplicate candidate encodings within a model. Score and grade in separate processes. CPU grade cpujob 2 CPUs 4 GiB 36s, predict 4–14 CPU-s and 1.8 GiB RSS vs 2s/.6 GiB imports, fixed panel reconstruction and checksums. Keep only compact frozen predictions and aggregate summaries.

## 2026-12-12 · Transfer of separately refitted components

38253 passed the synthetic checks. 38255 issued `issue.json` SHA-256 `f8be261924c9dc6ecebc1248563613141d0f5375f0170925d46eff45735cbafb` and reproduced all 34,615 prior catalogue scores exactly. 5.901 CPU-s, 1.831 GiB RSS, 1.242 GiB sampled anonymous, 2.572 GiB device reserved. 38257 graded [the frozen output](../../data/tmp/discovery_inverse_cross_20261212/grade.json) at `a067c6a9bd004ff21edbe3235041b581333f90f834a29c95a1e00fbaa6f05242`, 4.746 CPU-s, 1.449 GiB RSS and 1.009 GiB sampled anonymous.

| Model | Full 845 | Fingerprint only | Vector only | Full after six exclusions |
|---|---:|---:|---:|---:|
| Stage A, 2,048 | .166579 | .160867 | .053008 | .167557 |
| Joint, 2,048 | .168591 | .166377 | .150900 | .169620 |
| Stage A, 9,216 | .151966 | .147771 | .041728 | .152933 |
| Joint, 9,216 | .162528 | .154623 | .147971 | .163184 |
| Catalogue, 9,216 | .177682 | .158800 | .167121 | .178802 |
| Historical Spec2FP-v4 | .281984 | .303626 | .099448 | .282173 |

The previously promising head change yields +.00201 [−.02179,+.02825] for 2,048 and +.01056 [−.01412,+.04010] for 9,216 on these proposals. Joint widening changed −.00606 [−.03166,+.01747]. Training on catalogue draws added +.01515 [−.00579,+.03805]. Stage A at the old width trails historical Spec2FP by .11540 [.07340,.15390] and catalogue by comparison with the historical scorer trails by .10430 [.06268,.14347]. Intervals simultaneous 95%. Raw catalogue bit logits .154492 refute the prediction below .120. Its embedding advantage over normalized bits was only .00832 [−.01833,+.04110].

Historical weights, training data, encoder, upstream selection and possible exposure remain confounded. The larger gain on the supplied-formula development panel does not establish superiority on the lists the system actually judges. See [expanded rivals](2026-12-11_discovery_inverse-live.md) for the independent tail analysis.

### Decision test before fitting

The old fingerprint-only advantage is exploratory after 38257. The [38264 analysis](2026-12-11_discovery_inverse-live.md) reverses it on database-only comparisons. A conditional decision should be allowed to weigh the two channels separately for search-only, generated-only and shared candidates. This is a component test inside the existing [proposal comparison](../ideas/cross-proposal-geometry.md). Use the complete Direct design as control. Compare its old scalar-only and fingerprint-only scalar variants, removing its cosine term from all three retrieval columns while retaining auxiliary evidence, dropping cosine everywhere, and learning the two separate slopes for each proposal source. Preserve the original scaling on bit logits, prior search gaps, fallback, candidate set, regularization and folds. The upstream search is unchanged even when deleting cosine from the final fit. Include fingerprint-only vs full standalone as a descriptive interval. Primary 839 after family contact exclusion, sensitivity 845. Crossfit by ordinary folds and separately by acquisition library with family purging and all registered views. Prediction .779 after full removal, .785 source-specific vs .78118 Direct and .78534 scalar, within .005 of Direct on held libraries. This is a test of the layer, no public or prospective claim.

CPU via cpujob 2 CPUs 4 GiB 45s, estimate 6–16 CPU-s .0045 CPU-h, 1.55 GiB peak RSS against 3.5s and .91 GiB based on 38259. Fixtures 1 CPU 3 GiB 28s, forecast 3–6 CPU-s, 1.1 GiB peak RSS vs import floor 1.5s/.5 GiB. Also run all touched tests after the final worker changes via cpujob 2 CPUs 5 GiB 96s, forecast 30–65 CPU-s ≤.019 CPU-h, peak 2.4 GiB RSS based on 38166, floor 22.44s and 1.48 GiB anonymous.

### 2026-12-12 · Source input schema

38273 passed two fixtures (.48 GiB sampled anonymous). 38274 stopped at the shape guard before fitting, .95 GiB sampled anonymous. The archive contains seven channels including match fractions and bit count, four of which enter Direct. Check all seven for finite values and validate the full shape in tests. Same projections, contrasts and budget. The independent 38275 source decomposition has now become available, the decision protocol remains frozen.

### 2026-12-12 · 38276–77 decision ablation

38276 passed the seven-channel projection checks. 38277 [source-specific decision](../../scripts/discovery/inverse_source.py) release `978d003b3b63638c794d316518c0cd129f2e9bdfabf462186743eb1bcca2c187`, 5.92 CPU-s, 1.470 GiB RSS and 1.029 GiB sampled anonymous. All prior scalar and Direct controls reproduced exactly.

| 839 after family exclusions | Ordinary | Held libraries |
|---|---:|---:|
| Direct | .78786 | .78118 |
| Joint scalar | .78897 | .78534 |
| Fingerprint scalar | .78965 | .78315 |
| Replace scalar, keep auxiliaries | .78882 | .78222 |
| Drop cosine everywhere in final fit | .78935 | .78323 |
| Separate slopes on fingerprint and cosine by source | .79010 | .78108 |

Ordinary gain of +.00224 with separate slopes has simultaneous interval [−.00162,+.00620]. Held-library delta −.00009 [−.00210,+.00174]. Dropping cosine in the final fit gave +.00205 [−.00121,+.00573] on held libraries. Every interval includes zero. On full 845 the separate slopes gave .78731 vs .78721, .77876 vs .77812 on libraries. Search already depends on legacy retrieval. The old model remains a comparison instrument. No such terms enter the standalone training experiments.
