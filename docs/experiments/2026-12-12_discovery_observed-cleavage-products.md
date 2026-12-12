---
date: 2026-12-12
line: discovery
arm: observed-cleavage-products
status: completed
result: Products + paired .676445 on all 1,438 prospective vs .666123 full (+.010322 simultaneous [.00199,.01865]), history 85/15 .449293 vs .441400 (+.007893 [−.00191,.01769]).
topics: inverse, architecture, dev-panels, formula-adduct
code: scripts/discovery/observed_physical_products*.py, scripts/discovery/observed_physical_resolve.py
scratch: data/tmp/discovery_observed_physical_early_20261212/products/
---

## 2026-12-12 · Do composition and bond evidence duplicate one another?

Search for [38971 and composition-evidence](2026-12-12_discovery_composition-evidence.md) finds raw measured precursor and fragment likelihood fitted on declared FIT opportunities with one unsupported outcome excluded from that loss, every raw opportunity scored. The products-only head improved the pre-128 uncorrected joint rank per 39003/04. [39011/18/19](2026-12-12_discovery_observed-cleavage-early.md) then found strong physical benefit with the original early menu, +.050765 prospective. Both predictors examine matching products. Their useful incremental information may overlap strongly on shared candidates.

Use exactly 38971 monomer products, a follow-up selected from exposed nonphysical results. Compare paired/free vs 39011 at fixed order-128 and physical reader, new products alone, preservation of formula mass and rewired. Authenticate every monomer, owner order, blocked mask and parent release before conditioning. No alternative dimer treatment, changes to thresholds, outside outcomes or touched label data. Consume existing drawings and corrections for each owner-address pair across the original and early releases, with one owner-independent-of-outcomes control per row for numerical differences. Same deterministic 0.01 rejection tolerance and audit as 39011. Score both roles before grading. Include simultaneous family uncertainty on the four contrasts in each panel, and counts on contact-free subsets when available.

Forecast .447 historical 85/15 and .670 prospective vs .441400 and .666123, with half of the earlier composition increment lost to overlap, and shared-menu outcomes contributing more than new admissions this time. Predict a gain on the early formula-preserving control but smaller gain on free cross-formula moves. Negative control ≥.04 below physical.

Resource forecast from 38997/39011/39018/39019. New sparse projection no more than 35k drawings. 2 CPUs 5 GiB 47s, expected 10–21 CPU-s .0058 CPU-h and 2.6 GiB RSS / 1.35 GiB anonymous against ~6s .85 GiB imports and partial columns. GPU deterministic lease 2 CPUs 4G host 2 GiB VRAM priority 2 24s, 5–10 GPU-s / 6–9 CPU-s .0025 CPU-h, 2.3 GiB RSS / 1.65 anonymous, .35 GiB VRAM vs 3s model load and authentication, .25 GiB device for ragged storage. Grades each 2 CPUs 4G 37s 13–17 CPU-s .0048 CPU-h, 2.8 GiB RSS 1.3 anonymous vs 9s / .8 minimum source reopening and uncertainty. Independent full virtual reconstruction from shared plus extension indices for context/K2 consumption. 2 CPUs 4G 32s, 6–14 CPU-s .0039 CPU-h, 2.5 GiB RSS / 1.8 GiB anonymous vs 4s .95 GiB minimum. Compact fixtures 2G 1 CPU 25s ~5 CPU-s .0014 CPU-h ~.7 GiB RSS vs import floor 2s and .45 GiB. No external sends.

## 2026-12-12 · More evidence survives the shared measurements than forecast

[39041 extension](../../data/tmp/discovery_observed_physical_early_20261212/products/inputs/receipt.json) d82b0c4c5bba49162d1862cbb00da2253899d8c399f280312f150568fc597b24. 13.20 CPU-s / 2.10 GiB RSS / .92 anonymous. 36,078 novel drawings slightly above forecast, 22,484 reused K1 prefixes. Newly needed 14,959/27,277 owner pairs after reusing 4,190/6,513 late-only pairs as well as all shared early pairs. [39054 sealed both roles](../../data/tmp/discovery_observed_physical_early_20261212/products/scores/receipt.json) 9a80cf5f7dc930277907e374c32c2fa1b59dbe2ec20e087360acac8a494ecbac. 6.34 CPU-s / 2.20 GiB RSS / 1.52 anonymous / .225 GiB VRAM reserved. 11 of 2,257 audit pairs changed paired FP32 values by ≤2.87e−6; zero changed prefixes at rank 25.

[39058 history](../../data/tmp/discovery_observed_physical_early_20261212/products/history_grade.json) a128b3e39e4dcc54e88e700830df707fb40d2d5983d7c20f9ad0b00cffecc91e, 16.03 CPU-s / 2.81 GiB RSS / 1.16 anonymous. [39059 prospective](../../data/tmp/discovery_observed_physical_early_20261212/products/prospective_grade.json) 4e5cdc383f1ab6628799b02316409779448ceabef560503937fe6682b547bf5f, 13.19 CPU-s / 2.77 GiB RSS / 1.26 anonymous.

|Treatment|Exposed history 85/15|All prospective|
|---|---:|---:|
|Prior physical early|.441400|.666123|
|Products only early|.360772|.559876|
|Products with independent events|.441703|.672426|
|Products with rewired pairs|.384876|.567455|
|Products with formula preservation|.430754|.661772|
|Products with unrestricted pairs|.449293|.676445|

Paired history +.007893 simultaneous 95% [−.00191,.01769], prospective +.010322 [.00199,.01865]. Paired vs preserving formula +.018538 [.00300,.03408] / +.014673 [.00755,.02179]. Vs before physical +.088520 [.05207,.12497] / +.116568 [.09712,.13601]. Vs rewired +.064417 [.04330,.08553] / +.108990 [.09080,.12718]. Historical original 845 owner mean .379701. New/lost 13/11 historical and 16/9 prospective, with 36 of 44 and 57 of 71 wins on shared admissions. The shared support improved .00968 and .00894. Restored admissions compensate for 5 leaders lost in the nine dropped prospective addresses. FIT-clear 1,433 went .665947→.676305, TRAIN-clear 1,430 .666295→.676674 and TRAIN-and-v13-clear 1,367 .670757→.681093. No independent holdout or public conclusion.

39069 reconstructed both complete virtual orders from the signed incidence addresses in 6.55 CPU-s, 1.76 GiB RSS / 1.01 anonymous. 125,771 history and 212,268 prospective representative dictionary entries including -1. 1,293,956 and 1,924,737 events on full, 1,323,642 and 1,961,381 on products. The sparse overlay suffices to recover both inputs for subsequent readers without another graph pass.
