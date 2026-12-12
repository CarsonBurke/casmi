---
date: 2026-12-11
line: v33
arm: response-intensity
status: completed
result: "278,449 valid training-only intensity labels on 12,599/13,646 pairs. Query amplitude alone predicts query-relative sign AUROC .66595 vs .50068 after conversion to X minus Y (.49651 near). No fit."
topics: training-recipe, forward-model, shortcut-leakage
scratch: data/tmp/v34_intensity_20261211/
---

## 2026-12-11 · Signed intensity on shared ions

The [paired study](2026-12-11_v33_paired-ion-teacher.md) fixed 16,850 paired measurements exclusively inside training skeleton fold 1. The [teacher](2026-12-11_v33_ion-teacher-fit.md) observed 322,244 shared training rows and a small overall change from an exploratory abundance model. [Ion direction](2026-12-11_v33_ion-direction.md) used exclusive detections. Here create signed intensity labels for shared ions only. This is a supervision audit with no model fit or ranking comparison.

Call `scripts.v33.ion_direction.checked_inputs` and require the unchanged peak and presence digest on all 1,475,125 rows. Derive targets only on internal training components (fold 1–4). The 3,204 internal fold-zero pairs have zero targets and false validity flags. No protected competition split access. Use each query's own ordered top 48 peaks and compare with all positive packed peaks in the paired scan. Retain unique matches in both directions under the exact 30 ppm, .003 Da minimum window, with both m/z values above 1 and below their own precursor minus 1.5. This excludes ambiguous competing peaks even if a competitor was cut from its query list.

The [packer](../../scripts/forward_v6/build_libopen2_epoch.py) uses power .5. Recover relative fragment intensity from squared packed weights normalized within each acquisition over eligible packed fragments, before the top-48 limit. Emit float32 natural log of query fraction minus natural log of other fraction clipped to [−5,5] and boolean validity. The sign is local to the current query. Reverse it for the second acquisition when fitting a fixed X-versus-Y comparison. No alternate observation can be used as a model input. Each two-sided detection supplies one label to each query, unlike an ambiguous many-to-one match. Count unique physical matches separately and require opposite signed labels whenever both directions were selected.

Predict >250,000 valid training rows, <20% clipped and a stronger positive sign imbalance for singly selected rows than reciprocally selected rows. Quantify coverage on the near Tanimoto ≥.50 subset, clipping, query-weight association and reverse symmetry. Predict near support remains above half of training pairs in that stratum. No inference of a useful trained gain from target variation alone.

One CPU fixture job and one production label build using the frozen checks, sorted windows, no graph enumeration. Floor ~3 CPU-s and .55 GiB imports in tests, expect 5–15 CPU-s, .95 GiB RSS, cpujob 3G/2 CPUs/48s. Production minimum ~5 CPU-s and .8 GiB plus mapped scan pages. Forecast 8–23 CPU-s (.007 CPU-h), 2.7 GiB RSS, .9 GiB anonymous, cpujob 4G/2 CPUs/55s. Zero GPU-s. Keep two arrays and the receipt under data/tmp/v34_intensity_20261211/.

### 2026-12-11 · Target issue and shortcut prediction

36674 passed 5/5 [CPU fixtures](../../tests/test_v33_response_intensity.py), .49 GB peak anonymous. 36676 ran `python -m scripts.v33.response_intensity` in 3.14 CPU-s, 1.82 GiB RSS, .49 GB anonymous, 4s job. [Receipt](../../data/tmp/v34_intensity_20261211/receipt.json) SHA-256 `983221cf9639eaf9863ef2f41935de1eeb2c096c95ad31522e6de54ee1b0f4a0` binds [the builder](../../scripts/v33/response_intensity.py), pair roster, observations, role split and both arrays.

| Fit subset | Pairs with labels | Shared rows | Valid rows | Distinct matched peaks | Both selected, directional rows | At clip boundary | Median absolute log ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 12,599/13,646 | 322,244 | 278,449 | 183,337 | 190,224 | 10,124 | 1.319 |
| Tanimoto ≥.50 | 1,163/1,199 | 67,480 | 57,139 | 33,530 | 47,218 | 432 | .580 |

21,442 rows had multiple positive matches on the other scan. Another 22,353 failed exact reciprocal uniqueness. No accepted row crossed the fragment boundary. Both selected directions were exactly antisymmetric, 50% positive. In 88,225 valid rows where the other peak fell outside its top 48, 92.66% were positive (94.11% near). This selection raises overall positive prevalence to 63.52% (57.66% near). Pearson correlation with log query weight is .4255 (.1976 near). Interpretation depends on the order convention. An unconstrained query-relative intensity head can partially solve this target from query salience alone.

As a second check against the [issued V34 input arrays](2026-12-11_v33_response-inputs.md), verify the hashes and role mask. On valid training rows estimate the AUROC of query log weight for the unsigned graph ordering (positive when the query is stronger) and for the fixed X-minus-Y target after reversing t. Predict >.6 for the former and .47–.53 for the latter. Report the same on near. AUC measures only an association, without component independence. Minimal work ~.5 CPU-s, <.2 GiB, forecast 1–4 CPU-s, .4 GiB anonymous, CPU only, 2G/1 CPU/25s.

### 2026-12-11 · Independent input and target check

36680 bound [input receipt](../../data/tmp/v34_response_20261211/receipt.json) `cd481f51` and target receipt `983221cf` by their complete digests. It verified hashes for q, y, off, ratio, valid, the pair roster and observed labels. Every valid index maps to a co-detection and a training component. All invalid ratios are zero. Using q column 4 alone to rank the 278,449 valid rows with half credit on equal query weights gave sign AUROC .66595 for query-relative and .50068 for X-minus-Y. Over 57,139 near rows, .56011 and .49651 respectively. The X-minus-Y positive shares were .49831 and .49360. No target sign ties. .238 CPU-s and .146 GiB peak RSS.

Convert the ratio with +1 on s and −1 on t only in the training objective. Preserve the graph-swap sign constraint and exclude the validity mask from model inputs. This conversion removes the simple pooled query-amplitude association here. It cannot control additional shortcuts through acquisition or pair order. Targets describe relative intensity among retained packed fragment ions. They provide neither uncensored absolute abundance nor biological replication. Ranking effects require a trained comparison.
