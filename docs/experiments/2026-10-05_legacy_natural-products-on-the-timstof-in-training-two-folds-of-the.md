---
date: 2026-10-05
line: legacy
arm: natural-products-on-the-timstof-in-training-two-folds-of-the
status: completed
result: releasing np structures into training (2 folds, 95 np queries, ~200 structures): joint_mean RR .088 -> .249 (spectra as unknown), .359 own library (+.271, 90% +.210..+.332); largest test-like effect seen, transfer to hidden test unproven
topics: np-chemistry, instrument-shift, data-sources
moved_from: ABLATIONS.md line 1739 at b2b89c7b
---
### Natural products on the timsTOF in training: two folds of the np pool (2026-10-05)

The np structures in five folds stratified by class (`data/tmp/npfold/folds.parquet`, `data/splits_npf{k}`); fold
k's inverse model is the `v3_frag` recipe with the other folds' np structures released into training (about 200
structures, about 950 `enveda-np-examples` spectra) and boosted (`boost_lib=enveda-np-examples boost=20`: 20
entries an epoch, half with one of that library's spectra; unboosted they would be drawn a few dozen times a
run). Scored on its own fold's whole pool (database and generated candidates), against `v3_frag`, which trained on
none of them. Folds 0 and 1 only (2-4 cancelled for GPU time): 95 np queries with the truth in the pool.
`data/tmp/npfold/analyse.py`.

| score | `v3_frag` RR | fold model, spectra as `unknown` | fold model, spectra as their own library |
|---|---|---|---|
| `joint_mean` | 0.088 | 0.249 (+0.161, 90 % +0.111..+0.214) | **0.359** (+0.271, +0.210..+0.332) |
| `inv_mean` | 0.037 | 0.161 | 0.310 |
| `xe_mean` | 0.119 | 0.261 | 0.342 |

`joint_mean` by class (own library): C1 0.039 -> 0.419 (n 16), C2 0.123 -> 0.366 (46), C3 0.062 -> 0.320 (33); top 1
0.021 -> 0.242. The isomer validation barely moves (fold 0: `val_mrr` 0.764, `val_hard_mrr` 0.680, against
0.760 / 0.672): it holds no natural product on the timsTOF.
- The largest effect measured on the test-like pool so far, from 200 structures. It supports the data-hole reading
  of the audits.
- Not established: how much of it reaches the hidden test. The np structures may be more closely related to each
  other than to the test's (21-23 % of np C2/C3 queries' best analog is another np structure), which a fold cannot
  tell from learning the instrument x chemistry regime; raw inverse scores are not the headline (stage 1 and 2
  add priors, analogs and the forward model); two folds, one recipe, no unboosted or other-instrument-only control.
- Consequence for the final models: train on all 250 with the boost, and condition test spectra as
  `enveda-np-examples` (`--own-library`), which then has a trained embedding. The eval's np pool then no longer
  measures them: folds are the only honest reading.

