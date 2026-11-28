---
date: 2026-11-27
line: specworld
arm: substructure-v5-listwise
status: planned
result: unknown
topics: architecture, training-recipe, retrieval-recall, shortcut-leakage
code: scripts/specworld/pack_substructure_v5.py, scripts/specworld/train_substructure_v5.py
scratch: data/tmp/specworld_substructure_v5_20261127/
---

## 2026-11-27 · Learn retrieval weights from signed formula lists and swaps

The [v4 source read](2026-11-27_specworld_substructure-v4-source.md) reached .71921 W1 disjoint, .85200 NP500 and .77922 H1. [V4 projection/variance](2026-11-27_specworld_substructure-v4-swap.md) passed rho but lost same-formula recall and missed archived permutation MRR. [Direct analog Tanimoto](2026-11-27_specworld_substructure-v5-direct.md) is a separate frozen baseline to quantify how much intact donor conjunctions explain.

Initialize from the frozen 8,192-bit v3 EMA. Keep the identical sparse fingerprint dot product for inference. Train four owner-complete signed traversals under B192 with a truth plus up to 16 distinct real same-formula rivals. Use signed mined/near roles and measured fit owners of the exact formula, including those in other V4 subgroups. Only admit exact cached fingerprints. BCE sees all 240,400 signed positive owners, including singleton lists. Measured same-formula support alone covers 218,167 owners; the signed mined groups cover 88,221 before cache filtering.

Use pair blocks of compatible primary adduct and domain for copy-disjoint different-formula swaps. Check keys and scan-copy roots across both measured views and the opposite donor contexts. The wrong spectrum supplies its own guarded analogs and the right candidate formula. Each physical spectrum trunk is encoded once, with a second bit head applied by indexing its paired state. These controls aim to match the held archive's different-formula nulls. Report active bag, full-width and swap coverage and mass-gap distributions.

Train observed formula-list cross-entropy on candidate dot products divided by a fixed 8.0 loss temperature. Add a relative null dispersion loss with detached right variance, squared right/null Pearson on lists with at least three candidates, and a hinge forbidding above-mean null truth evidence. Ramp the swap weight from 0 to .5 over the first 300 updates. Add 4× the sum of prior and posterior BCE, with the prior detached from the posterior loss. Mask singleton ranking losses and unmatched swaps. Predict larger preservation of the dense bit signal than in the earlier K17 random-start arms. Uniform ties do not guarantee the .095 gate, since the known archived permutation expectation is .10099.

Use only registered V4 resident/role assets and cached Morgan r2/r3/AP presence, never PubChem SID features. H2 sealed. Evaluate pure archived NP500 perm MRR ≤ .095 and matched fixed-slate rho ≤ .12 before any source application. Run all 8,261,601 held drawings side-by-side pure/source calibrated with a refit on the same independent reserve as v4. Compare to v4 (.71921, .85200, .77922) and legacy (.69060, .96000, .81818) on W1 disjoint/NP500/H1. The four signed epochs must fit within six minutes and report scoped busy %, throughput and memory.

### Compute

Role preparation starts from the resident 240,400-owner bank and signed mined LMDB-scale pools. Store a single CSR on-bit index per distinct drawing and a compact K17 row tape, with four 192-wide visit/partner tapes. Estimate 200–600 MB of signed-index data, with about 60–150 CPU-s for exact cached lookup, pair matching and packing. The hot path will read at most B192 × K17 × max-onbit-width gathered residuals per right/null view. Keep the CPU prep outside GPU admission. Declare 4.5G host, four CPUs, five minutes, with bounded parquet projections and cache lookups.

The first CPU role pass (28309) packed about 194 MiB of bit indices/offsets but stopped when NumPy 2 removed the row-stack alias. The retry changes only the stack call and recomputes the bound roles. The first pass took 53 s and 1.25 GiB anon. Use the same five-minute cap with a 3.5G declaration. Keep finite cached-width validation in the signed receipt.

The fit warm-starts the 8,192-bit v3 EMA at peak learning rate .00015, with 100 warmup updates and cosine decay. The composite null loss is .5 times log-relative variance, .5 times squared Pearson (K≥3) and .25 times the above-mean null-truth hinge. The ramp's final weight is .5. Retain float32 score sums and a fixed rank-only division by eight.

Profile 48 real signed B192 steps with CUDA graph capture. V3 used 0.55 TFLOP/update of trunk arithmetic, about 5.5 ms at 100 effective BF16 TFLOP/s before padding and launch costs. The paired list path adds a second bit head and up to twice B192×17×max-onbit scalar reads while reusing the single spectrum forward. Declare 3.5G host, 6 GiB VRAM, four CPUs and a five-minute limit for cold capture. Use the measuring profile before admission of the full six-minute capped fit.

The CPU retry (28310) completed in 59 s at 1.26 GiB anon. Its exact cached lists covered 218,167 competitive owners and 135,627 K17 owners. Of 196,935 selected mined drawings, 145,547 had both exact cache keys and 7,935 were recovered by exact spelling plus physical catalogue row. The remaining 43,453 were masked, with no new fingerprints generated. Guarded swap coverage was 231,492–231,594 owners per epoch (about 96.3%). Median precursor gap was about .007 Da, with p95 .85 Da.

The first GPU profile (28315) found that NumPy serialized the CSR memmap's scalar shape as a Python-call string. No forward pass ran. Change the builder to pass a plain integer and repair the existing v1 NPY header in place. The 199,290,232-byte index payload has identical SHA-256 before and after this repair; the role receipt binds the corrected file. Retry the profile without rebuilding the cached rows or changing the fit recipe.

The repaired profile 28317 completed 48 real updates, with 45 captured replays at 17.31 ms wall and 16.18 ms CUDA timeline per update under shared admission. Its 19.03 s startup included cold compile; scoped wall was 27 s, 1.9 GiB peak anon, 4.1 GiB peak device and about 8% full-lease sampled busy. With 5,012 updates the profile implies approximately 81–87 s before co-tenancy and final save. Admit the full job with 3.5G host, 5.5 GiB device, four CPUs and a six-minute cap. Encode both the existing held spectra and independent source-calibration reserve after the checkpoint freezes, with 3G host, 2.5 GiB device and three-minute allowance. Fixed and complete candidate scoring remain CPU-only.

The CPU held job scores sparse catalogue odds once and reads the same frozen source-calibration reserve as v4. After the lead requested the direct extension, add a separately fit direct score from that reserve. Compare native v5, separately fitted V4 source offsets, direct-only additive calibration, and jointly fitted source plus direct offsets. The direct feature uses raw weighted Tanimoto scaled by a prespecified 16 for ridge optimization. Held sources are never read by either pure SwapGuard arm. The new calibration input spectra are byte-identical to those already encoded. Allow 3G host, two CPUs and three minutes for the combined CPU stage. It streams the existing 5.55 GB packed/CSR candidate assets as in v3 and adds the exact guarded r2 intersections.
