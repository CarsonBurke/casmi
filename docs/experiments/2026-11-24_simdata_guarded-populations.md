---
date: 2026-11-24
line: simdata
arm: guarded-populations
status: completed
result: "Guard v2 removes 447 eligible fit and 4 validation acquisition copies from the initial exact-key embargo; 1,676,597 fit scans remain (350,511 NP). The measured-free, series-audited mass index contains 391,095 NP metric keys."
topics: eval-protocol, shortcut-leakage, data-sources, np-chemistry, forward-model
---

## 2026-11-24: guarded-populations (simdata)

The simulator needs a single measured fit embargo for np500, clean z, H1 and W1 dev. The unlabelled pool also needs to exclude all library measurements and the synthetic keys held by the novel-z protocol.

**Prediction before the measured population build.** The full signed H1 release will cover all 154 served H1 truth keys. Every exactly equivalent measured owner of the 500 np500 truths, every novel-z structure and twin, and all W1 dev truth owners will be outside the fit and checkpoint selection sets. Corrections from recomputing W1, H1 and np500 keys will affect fewer than 5% of their truth drawings. Fewer than 25% of eligible measured fit scans will belong to COCONUT or LOTUS catalogue anchors, and the surviving NP spectra will show more scans with at most 32 peaks than e180.

**Method.** Reuse the bench `CLEAN_SERIES` signed owner and physical scan guard, the prior audited corpus metric keys, and the standard split. Rekey the np500, H1 and W1 dev truth drawings. Bind `novel_z` structures and twins to their corpus rows, and include its prior variants and synthetic-near entries in the synthetic-only veto. Measure representatives through the signed catalogue anchors. Build a disjoint validation subset from standard validation. The measured census counts the high-resolution scans with at least two peaks and a known adduct ID. Count source and NP membership jointly, and report finite CE count and peak sparsity. See [validation](../validation.md#holdouts), [the H1 read](2026-11-24_lead_h1-e2e-bet-a-falsifier.md) and [the GeMS gate](2026-11-24_lead_gems-spectra-per-molecule-gate.md).

**Measured build budget.** Predict 0.013 CPU-h and 0 GPU-s. Minimum about 0.003 CPU-h to project and join the 274,194-key owner index and 2.18M scan offsets/metadata, and read the signed key tables. Estimated peak 0.85 GiB anon, minimum about 0.15 GiB for the loaded projections and masks. The extra cost is recomputing panel and library-extension keys on cache misses, verifying signed files, and recording the training exposure. Use two CPU threads and a 2 GiB hard cap.

### 2026-11-24 · measured fit population

Job `24785` admitted 1,677,044 scans and 248,723 owners. COCONUT/LOTUS anchors account for 350,788 scans (20.9%) and 16,718 owners (6.7%). Enveda-180 accounts for 786,836 scans (46.9%). It has 11.4% of scans at at most 32 peaks vs 61.8% on non-e180 NP anchors. The acquisition amounts vary by source. The eligible NP counts are 120,938 for RIKEN (median 10 peaks), 72,472 for GNPS (median 43, all CE missing), and 62,726 for Pluskal (median 22, 35% stepped CE). Enveda-180 has no missing CE and 26.1% stepped CE. The full [exposure table](../../data/tmp/simdata_20261124/guard-v1/exposure.parquet) gives the remaining sources.

The audited joins exclude all 500 np500 and 2,750 W1 truth owners. All 156 H1 keys cover the 154 served H1 truths and have no measured corpus owner. None of those three panels changed key on recomputation. All 1,681 novel-z structure/twin records bind their measured owner and its metric key. Fit and selection owners are disjoint, and selection retains 13,899 scans. The shared guard excludes 406,175 physical scans/owners before scan eligibility. The serving library contributes 146 further exact drawings to the measured veto. [Build manifest](../../data/tmp/simdata_20261124/guard-v1/manifest.json)

The actual 1.18 CPU-s (0.00033 CPU-h) was below the forecast minimum because these projections were cached and string joins were vectorised. `casmi.usage` sampled 0.55 GiB peak anon and 1.88 GiB peak with page cache. `cpujob` saw 0.26 GiB anon and 1.46 GiB with page cache at its sample times. Use the larger observations for reuse.

### 2026-11-24 · candidate catalogue registration

**Prediction before the build.** About 400–470k NP representatives survive measured and exact-key exclusions. The registered typed Murcko and clean-z half-core embargoes will remove another 10–25% of those keys. The final index will have one row per metric key, bind each physical drawing to its catalogue row and carry zero measured and protected keys.

The palette is the existing isomer-store `np` representative stratum with its exact key cache. Use the active shared NP-series v2 scaffold guard (1,318 specific cores). For clean z, additionally veto candidate single-cut cores matching any registered half-core of its 921 metadata-eligible truths before spelling/acquisition filtering. This is conservative for the smaller scored subset. Missing cut records are withheld. The physical mass axis comes from the registered formula group. The pool check uses deterministic key deduplication and an ordered exact-mass index. No GeMS scans are read in this build.

**Catalogue build budget.** Predict 0.9 CPU-h and 0 GPU-s with 3 workers, allowing up to 2 CPU-h if the exact-key cache is cold. The minimum is one exact key per NP representative missing a shared/cache lookup, one typed scaffold per remaining drawing, plus one streaming projection of ~0.27 GB of cut parts. At 3–6 ms per cold key the 450k-key worst case alone costs 0.38–0.75 CPU-h, with heavier NP tails contributing variance. Estimate peak anon 1.9 GiB and minimum 0.35 GiB for indexed arrays, lookup keys, candidate/cut columns and three workers. Use a 4 GiB hard cap.

### 2026-11-24 · catalogue result and acquisition-copy correction

Job `24786` found 457,762 NP representatives with no key failures. Measured and protected keys together remove 47,415 rows, leaving 410,347. The active typed scaffold list removes 19,252 keys. Every remaining row had a signed core record and zero matched the clean-z half-core embargo. This agrees with the original clean-z series census. The final 391,095 rows have distinct metric keys and catalogue identities, zero overlap with the measured/protected keys, and finite ordered neutral masses. The predicted 10–25% additional scaffold/core veto was too high at 4.69%. CPU was 698.6 s (0.194 CPU-h), peak anon 1.16 GiB, inclusive peak 3.80 GiB. [Pool receipt](../../data/tmp/simdata_20261124/pool-v1/manifest.json)

An independent review found 31 registered mirror scans in the v1 compact fit, including five direct W1 evaluation acquisitions, plus one in its selection. No GPU job used that fit. Its catalogue key sets remain valid. The measured guard v2 closes every held-out corpus acquisition over connected mirror groups using the established `forward.refit.selection_copy_mask` rule at `n >= 1`. It also checks the complete H1 input against the reference library by the same direct rule before taking the closure. Inputs now verify the corpus release at the join with the existing forward fit and reread frozen panel/library digests before catalogue reuse.

**Prediction before v2.** Expect at least the 447 fit and four selection mirror scans identified by the independent audit to be excluded. Fewer than 0.5% of v1 eligible fit scans should change, with the catalogue exact-key population intact. The CPU minimum is 0.01 CPU-h to load the registered connected components, match 2,022 independent H1 acquisitions and rebuild the split. Forecast 0.07 CPU-h, 1.4 GiB peak anon (0.6 GiB minimum), zero GPU, with a 4 GiB hard cap and two CPUs.

### 2026-11-24 · measured guard v2 and scaffold cache consolidation

`24799` removed exactly 447 previously eligible fit scans and four selection scans. Mirror closure adds 918 corpus scans before other eligibility filters. H1's 2,022 known scans had no direct copy under the registered rule. The guard retains 1,676,597 eligible fit scans from 248,716 owners and 13,895 selection scans, with the same 18,969 outer keys. The guard stage took 4.33 CPU-s with peak anon 1.04 GiB and inclusive peak 3.80 GiB. [Guard v2](../../data/tmp/simdata_20261124/guard-v2/manifest.json)

The first catalogue build wrote its Murcko results outside the cache's RDKit-versioned directory. Consolidate the values into the registered store, then rebuild the same catalogue against the v2 receipt and verify exact identity/mass parity. Predict zero candidate changes and no graph recomputation. Forecast 0.015 CPU-h and 1.5 GiB peak anon, minimum ~0.008 CPU-h and 0.6 GiB for the join and writes (plus any existing legacy cache import if pending). Use two CPU threads, 3 GiB cap, and no GPU.

`24803` transferred 267,844 previously uncached scaffold rows and verified all 410,347 known values against the registered versioned store. The v2 candidate table and mass array match v1 byte-for-byte. Catalogue rebuild 10.29 CPU-s, peak anon 1.56 GiB, inclusive 2.85 GiB. The pool is ready for the simulation and GeMS gate. The assignment's quoted 53.76% MIST reference is the withdrawn test-informed vFRIGID figure. The repository's MassSpecGym audit records 40.31% for the clean MIST augmentation result. [Pool v2 receipt](../../data/tmp/simdata_20261124/pool-v2/manifest.json) · [MassSpecGym corrections](../papers/README.md)
