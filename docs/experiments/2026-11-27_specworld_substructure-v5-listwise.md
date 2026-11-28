---
date: 2026-11-27
line: specworld
arm: substructure-v5-listwise
status: completed
result: Native V5 source-adjusted R@128 .87756 W1, .84472 donor-disjoint, .92000 NP500 and .74675 H1. Pure archive perm .095157 and fixed-right rho .28203 miss both gates.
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

## 2026-11-27 · Held result

The pure native fit improved W1 and lowered both SwapGuard measures from frozen v3 formula odds. It missed both prespecified SwapGuard gates. The source-adjusted fit beats legacy on both W1 panels, narrows the NP500 gap from .108 to .040 and gives up five H1 hits against v4.

| Whole-slice R@128 | Legacy Stage-1 | V4 pure | V4 source | V5 pure | V5 source | V5 + direct | V5 source + direct |
|---|---:|---:|---:|---:|---:|---:|---:|
| W1 strict (2,736) | .76535 | .71784 | .77485 | .79313 | .87756 | .78728 | .87573 |
| W1 donor-disjoint (1,713) | .69060 | .66900 | .71921 | .76941 | .84472 | .76591 | .84297 |
| NP500 (500) | .96000 | .82200 | .85200 | .83600 | .92000 | .84400 | .92200 |
| H1 (154) | .81818 | .77273 | .77922 | .73377 | .74675 | .72727 | .73377 |
| Legacy W1 prune misses recovered (111) | 0 | 80 | 86 | 71 | 91 | 70 | 91 |
| Donor-disjoint prune misses recovered (91) | 0 | 56 | 67 | 55 | 73 | 55 | 73 |

Source-adjusted v5 versus source-adjusted v4 gave 322 gains and 41 losses on W1 and 242 gains and 27 losses on W1 donor-disjoint. NP500 gained 37 and lost 3. H1 gained 5 and lost 10. Paired formula-cluster 95% intervals for R@128 deltas were [.08994, .11609], [.10763, .14319], [.04600, .09400] and [−.08001, .01316], respectively. Against legacy, the v5 source lane recovered 489 W1 misses and lost 182 legacy hits. This measures candidate inclusion, with formula fixed.

| Spectrum-only score | Right K64 MRR | Archive perm MRR | Fixed-right null MRR | Matched median rho |
|---|---:|---:|---:|---:|
| V3 formula odds | .28704 | .12120 | .15941 | .55765 |
| V4 k32 projection + exact z | .29400 | .10412 | .14061 | .07825 |
| V5 native | .33337 | .095157 | .13259 | .28203 |
| V5 + reserve-calibrated direct | .32743 | .095269 | .13197 | .28682 |
| Acceptance thresholds | — | ≤ .095 | — | ≤ .12 |

The direct similarity coefficient from 352 competitive independent V4 reserve queries was −16.548 in the pure additive fit and −1.701 in the joint source fit. The source-only fit reduced reserve listwise NLL from 5.03348 to 3.37764 including ridge. Joint source and direct gained one net NP500 hit over source alone and lost three W1 donor-disjoint and two H1 hits. Retain the source-only read as the best W1 lane and the direct arms as diagnostics. No held coefficients were fit.

### Compute and interpretation

GPU job 28321 completed four epochs in 105.5 s and visited all 961,600 signed owner-epoch rows in 5,012 updates. The 5,009 captured updates took 18.973 ms wall and 18.962 ms CUDA timeline per update. Job-attributed sampled GPU busy was 57.9%, host anon peaked at 1.73 GiB and device memory at 4.14 GiB. The median listwise CE of the last five logged batches was .563 versus 1.285 at step 250. The median squared training correlation from those five batches was .181, consistent with substantial null agreement remaining despite the penalty.

GPU job 28322 encoded held and independent calibration queries in 12.1 s at 1.56 GiB anon and 1.26 GiB device peak. CPU job 28324 fit the independent coefficients, scored all 8,261,601 drawings plus the frozen K64 tables and finished in 50 s scoped, at 1.31 GiB anon and 1.37 GiB resident peak. The whole-slice stage reported 38.03 s in process across all four comparison lanes.

The objective jointly changes the discriminative ranking and swap losses relative to v3. The experiment establishes their combined effect and leaves each term's contribution unresolved. Native archive permutation fell by .02604 while fixed-right replay stayed at .13259 and rho stayed above twice the gate. This arm remains a retrieval result and does not qualify as a pure-spectrum serving replacement. H2 stayed sealed. No PubChem SID count was used.

[Training measurements](../../data/tmp/specworld_substructure_v5_20261127/fit/fit.json) · [Scoped GPU receipts](../../data/tmp/specworld_substructure_v5_20261127/usage.jsonl) · [Whole-slice report](../../data/tmp/specworld_substructure_v5_20261127/eval/report.json) · [Paired bootstrap](../../data/tmp/specworld_substructure_v5_20261127/eval/paired.json) · [Native SwapGuard](../../data/tmp/specworld_substructure_v5_20261127/eval/fixed.json) · [Direct additive SwapGuard](../../data/tmp/specworld_substructure_v5_20261127/eval/direct-fixed.json) · [Digests](../../data/tmp/specworld_substructure_v5_20261127/artifact-digests.sha256)

### Replay integrity

Review found that a reused calibration directory could enable a stale direct file by filename alone. Add receipt verification for role contents, ordered calibration choices, declared direct values, and the encoded spectral inputs and weights. Replay with the existing EMA and identical calibrated data. Expect identical scores. The narrow replay requires one held and reserve forward pass (4,743 acquisitions; 12.1 s measured including setup) and the existing 50 s scoped CPU score. Use 2G host, 1.75 GiB device and two CPUs for encoding, followed by the same 3G/2-CPU score stage.

CPU 28331 rebuilt the reserve proof, GPU 28334 re-encoded in 13.2 s, and CPU 28337 reproduced the held score tables in 50 s scoped at 1.41 GiB anon. Both query-weight files and all four held score parquets were byte-identical. All five fit role-array digests matched their original receipt. A same-size replacement of a calibration candidate tape was rejected. The 31 focused tests and both registries passed.

The 11 shared-card samples during 28321 averaged 91.4% utilization and 404.6 W, with two other jobs visible in SM sampling. The fit's job-attributed 57.9% is the throughput figure for this fit. Its recorded CPU time was 99.3 s (.0276 CPU-hours).
