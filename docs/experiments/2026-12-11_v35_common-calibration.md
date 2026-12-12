---
date: 2026-12-11
line: v35
arm: common-calibration
status: running
result: unknown
topics: eval-protocol, forward-model, shortlist, prior-shift
code: scripts/v35/common_calibration.py
scratch: data/tmp/v35_common_calibration_20261211/
---

## 2026-12-11: common-calibration (v35)

### 2026-12-11 · Registration before numerical reads

Records search for Part-5 weights, full-data prior, factorised_params and common-calibration located [the original v32 architecture](2026-12-11_v32_e-grid-same-formula.md), [family-split calibration](2026-12-11_v32_c2-decomp-and-c3-arbitration.md), [live replay](2026-12-11_discovery_live-replay.md) and [37873](2026-12-11_v35_likelihood-proxy.md). No earlier common-calibration assay. On retained search keys the V34 approximation preserved just 41/328 hidden ll_E leaders. Can we apply the original six-term Part 5 projection to actual common-support E and v8 results? This experiment is replay and score transport, with no truth, labels, grade, identification metric, private data, reserve or tuning.

Source inspection found two different estimators. The released 559f7d91 coefficient file came from export_v32_params_only.py d9c81a7a fitting on both eval_1012_v13cond and extra_2148 labels. It is an engineering control only. In v31_prior_head_and_loco.py 9150d33e the archived OOF six-term output uses a separate fit outside each of five folds. Those weights were never separately exported. Recover their linear action by exact inversion on authenticated OOF predictions and independently verify on untouched rows. Require maximum absolute error below 1e−9 over every known retained score. Use only the visible 845-owner prediction projection. Read no answer identifier, query class, or unneeded prior component. Use the existing fold-only projection. Do not infer query regime from any answer. If measured regime fields are unavailable, eliminate the one owner-constant E slope analytically to recover the three shared auxiliary coefficients within each fold, then identify each owner's E coefficient on independent anchors. Check identification and coefficient support before applying to new rows. Test prediction arithmetic, held-out verification, clipping at ±20 and missing auxiliary terms.

Issue one vector per original Direct slot from the signed common v8 Forward summaries and the newly issued E tape. Compare against the original 24,230 measurements by source and writer overlap, including likelihood leader preservation. Predict that exact coefficient replay will be possible, but changed E rivals and physical conditions will keep recalculated ll_E above .1 MAE. OOF calibration used other development outcomes. It is suitable for engineering diagnostics only. Preserve log_L_E as the separate raw alternative without Part 5 or any new calibration. Report residual exposure to model selection and fixed-support conditioning.

All runs use cpujob and zero GPU. Digest / schema census one CPU/1G/16s, minimum one hash pass and interpreter .2 CPU-s/.08 GiB, estimate .3–3 CPU-s (.00084 CPU-h)/.24 GiB RSS. Synthetic fixtures one CPU/2G/24s, floor .6 CPU-s/.2 GiB, estimate 1–6 CPU-s (.0017 CPU-h)/.55 GiB RSS. Archive inversion plus validation two CPUs/3G/34s, floor 1 CPU-s/.4 GiB for signed projection and joins, estimate 2–13 CPU-s (.0037 CPU-h)/1.25 GiB RSS. Publication and comparison of each pre-issued common arm two CPUs/3G/32s, floor .5 CPU-s/.17 GiB for digest pass and matrix products, estimate 1–10 CPU-s (.0028 CPU-h)/.9 GiB RSS. Retain only coefficient and comparison receipts and the requested score vectors.
