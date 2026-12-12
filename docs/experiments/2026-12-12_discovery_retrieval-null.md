---
date: 2026-12-12
line: discovery
arm: retrieval-null
status: running
result: unknown
topics: inverse, training-recipe, kaggle-serving
code: scripts/discovery/retrieval_null.py
scratch: data/tmp/discovery_retrieval_null_20261212/
---

## 2026-12-12: Isolating the measurement from structure prior

Search for hubness found [formula hub regularization](2026-12-01_stage1-unified_v5.md), query centering [K16](2026-11-28_ranker-union_clean-writer-formula-center.md), and density ratio [observed background](2026-12-12_discovery_observed-residual-background.md). Search for null query and counterfactual prior found no direct Duplex treatment. [41244–46](2026-12-12_discovery_retrieval-free.md) Duplex .166/.050/.054 on historical W1/H1/NP500 raw, .386/.244/.300 listed-only and listed-hit conditional. The full fitted joint logits contain both FFN and 9,216-bit terms. Early suppression of frequent training decoys could distort both when extrapolated to new generated chemistry. The same apparent suppression can result from deployment feature or protocol mismatch, so separate the two heads first.

Use the original [40921](2026-12-12_discovery_retrieval-production.md) model with 41174 signed raw control. All 70,902 protected training owners as a fixed input measure. No answer-conditioned selection. Compute exact FP32 mean query for each head, FP32 explicit bit component and subtract it from signed total for exact conservation. Compute log mean exp of the score over all FIT queries by streaming FP16 vectors with FP32 accumulation. With unit norm heads the absolute true score is bounded by 64, hence direct exp and sum safe in FP32. Compare FP16 against full FP32 using fixed witnesses spanning background and drawing axes, require max absolute raw error ≤.04. Output frozen background and observed components only. FIT supplemental production owners excluded from background to keep the isolated corpus and permit a subsequent held test. Whole panels W1, H1, NP500 retain known exposure. No public claim.

Predict learned path carries the largest decoy preference, and removing the mean background improves native raw RR by ≥.035 on two panels. Test each channel alone, both mean residuals, combined mean and log mean exp removals, and both background scores alone. Evaluate ±.25 against v13 preserving every formula and listed/hypothesis position. Secondary formula-only measurement and top-window conditional calibration declared before opening grades. Predict selective source preserving gain ≤.002 on mixed W1 before calibration. No training-role questions or outcome associations in issuance.

Profile and issue together in one gpuscope job. First 8192 candidates measured, retained and used to project remainder. Compare witness errors against full precision. Total work ~1.06 PFLOP in mixed precision for 730k × 70.9k pairs, ~5s peak ideal at 200 TFLOP/s. ~.8 TB reading and reduction, ~4s full model encoding and 5.2s offer axis validation/forward from [41243](2026-12-12_discovery_retrieval-free.md). Estimate 23–45 GPU-s .016 CPU-h, 3 GiB RSS and ~1.8 GiB anonymous vs .55 GiB imports, .4 GiB one projection, .81 mapped weights. Minimum device 1.35 GiB half background, .76 weights, .32 candidate tile, .5 logits, projection workspace. Use 2 CPUs 4 GiB host 8 GiB device, 65s permitting contention. Avoid materializing full [70902,751943]. Hash inputs and check 41174 signed control.

### 2026-12-12: 41268 gather types

2.54s setup 1.5 GiB anonymous. Before scoring the first tile, gather rejected the unsigned authenticated owner index. Explicitly cast positions to int64, same admission. No tape emitted or labels accessed.

### 2026-12-12: 41269 exact control and conditional read plan

[Signed issue](../../data/tmp/discovery_retrieval_null_20261212/issue/receipt.json) 8ea4e4cebcd1b1ea97a0fa8d77cdb23e376d93c9f783bd83679e5a0d924d2657. Maximum discrepancy vs all 751,943 original FP32 scores exactly zero. Mixed background witness max .00742 logit. Setup 2.46s, 8192-candidate first tile .337s cold/.063s warm. All 412,999/73,274/252,878 distinct panel literals priced in 4.22/.74/2.65s. 12.92 CPU-s 2.63 GiB RSS, 4.88 GiB device reserved. No label association yet.

Search for conditional logit returned [37838](2026-12-11_discovery_rival-field.md), in which ordinary folds overstated benefits. Keep this exercise historical. For each of total, fixed and learned channels, fixed and learned marginal means, total mean, partition, two mean residuals, total mean residual and partition residual, measure native, listed-only, +.25 and −.25 source+formula position updates. Formula-only .25 on total and two total residuals. Primary scientific contrasts standalone total versus mean and partition residuals. Primary operational contrast within-source .25 total mean residual vs v13. Also test two top-25-only models. Within each listed or hypothesis source and formula, nominate exactly those competitors already in the first 25 original positions before canonical deduplication. Fit a conditional softmax using the score and minus log rank already assigned by v13, with separate foreground bit and learned components. Second adds the two mean components and log partition. Unstandardized Gaussian regularization at v13 coefficient 1 with SD 1, minus log rank coefficient 0 with SD .5, new coefficients 0 with SD .2. Fit on W1 top-25 hits conditional on their group, each merged family held out of the calibration using eight partitions. Assign the original positions after within-group swaps. Never condition prediction on whether a hit exists. Apply the full W1 fit directly to H1 and NP500 without fitting those outcomes. This is a historical transfer exercise with possible overlaps and prior exposure, not evidence of independence. Expect negative learned propensity or partially offsetting mean and ≥.001 incremental native benefit on mixed W1.

Validate control, tied swaps and held calibration by fixture cpujob 2 CPUs 3 GiB 29s .002 CPU-h 1 GiB RSS (.6 imports). Actual panel read via cpujob 2 CPUs 5 GiB 89s each, .012 CPU-h, RSS ~3 GiB, .8–1.7 anonymous vs 41244–46 10–17 CPU-s and ~18 extra sorts, ~25k retained slot fits and simultaneous bootstrap. Use all supplied panels and family resampling as in 41244–46.
