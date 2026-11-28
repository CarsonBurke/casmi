---
date: 2026-11-27
line: specworld
arm: substructure-v7
status: completed
result: L2 K32 V7 source R@128 .90936 W1, .88616 donor-disjoint and .94000 NP500. H1 falls to .71429. Native archive perm .10503 and rho .21818 miss .090/.12.
topics: training-recipe, retrieval-recall, shortcut-leakage, analogs
code: scripts/specworld/train_substructure_v5.py, scripts/specworld/evaluate_substructure_v5.py
scratch: data/tmp/specworld_substructure_v7_20261127/
---

## 2026-11-27 · Candidate normalization, wider formula lists and missing CE

[V6](2026-11-27_specworld_substructure-v6.md) reached native archived NP500 permutation MRR .093356 and matched rho .25449, with V4-reserve source R@128 .86457 W1 donor-disjoint, .928 NP500 and .74675 H1. All H1 acquisitions lack CE. The [frozen V6 check](2026-11-27_specworld_substructure-v7-frozen.md) reduced nnz dependence in null score magnitude after candidate L2 normalization but increased matched rho to .28407. Thus L2 alone is not an inference fix. Test whether training the query law on this candidate geometry with better sampled rivals reduces residual shared directions.

Fully unfreeze V6 with fresh AdamW state and peak .00025, a 2.5× increase over V6's .00010. Train six epochs with signed guarded view rotation across the 1,601,698-scan resident bank. Keep V6's 30% independent analog-slot dropout. Use 50% query-complete CE dropout throughout. Preserve the entire CE triplet format and reuse each physical swap partner's augmented state and its own guarded donors. The two added passes advance the primary scan per owner, with natural repeats for owners with fewer eligible scans. Keep H2 sealed and zero PubChem SID features.

Use up to 32 distinct cached signed same-formula structures per list, giving a full-width permutation r² baseline 1/31 instead of 1/16 at K17. Report the exact aggregate finite-list chance baseline after masking. Train the same listwise CE and dense BCE auxiliary on all 240,400 owners. Divide both correct and swap candidate scores by sqrt(nnz) over the full 8,192-bit fingerprint. A fixed global factor 16 preserves the scale near the median fit norm (sqrt(248)). The same factor applies at held score time and before fitting reserve source offsets. Use swap weight 2.0 on the mean relative dispersion and squared Pearson, with the existing .125 wrong-truth hinge. Use native K64 archive MRR ≤.090 and fixed-right matched rho ≤.12 as the SwapGuard criteria. Report pure and independent V4-reserve source readouts across the same 8,261,601 held drawings, against V5/V6 and legacy. Source targets are W1 donor-disjoint ≥.86, NP500 ≥.93, and H1 ≥.80. The fit combines a candidate geometry, larger bags and acquisition-robust training, so attribution needs a controlled follow-up.

### Compute

Reuse all resident peaked scans and cached catalogue bits. The [wider signed role preparation](2026-11-27_specworld_substructure-v7-roles.md) adds exact sparse slots and two guarded acquisition passes without copying the resident peak bank. Store one inverse L2 scale per distinct training drawing from signed CSR offsets. In held scoring accumulate additional-feature presence counts in the existing shard pass, while the resident r2 words supply the rest. This adds one scale calculation per drawing and a multiply per score, without a second catalogue read or fingerprint store. The reserve scores use one packed popcount per slate drawing.

The principal GPU cost is still one B192 spectrum trunk per positive batch (v5 reference .55 TFLOP/update) plus two bit-head and masked sparse candidate gathers. The K32 gather upper bound increases to B192 × 32 × max-onbit-width per right/null path. V6 captured 23.54 CUDA ms/update on a shared card, implying a 176.9 s six-epoch floor at the same pace. Expect K32 to add sparse-gather traffic. Use a representative 48-update capture profile before the six-epoch fit, with 3.5G host, 6 GiB VRAM, four CPUs and three minutes for cold compilation. Expect host anon near 2 GiB and GPU memory no more than 5.2 GiB. Size the full fit from the profile. Leave the existing held and calibration packs bound and score entirely on CPU after one BF16 encode.

The wider signed role tape (CPU 28433) has 167,396 full K32 owners, median K32, and 218,167 competitive owners. The mixed-width random permutation r² baseline is .073011–.073034 over roughly 198,300 eligible lists per pass, compared with .1060 on K17. K32's .03226 applies only to full lists. Six passes visit 1,043,234 distinct primary scans. The final two bring 195,748 new primary scans relative to the first four, within the 1,601,698-scan bank. The tape uses 413 MiB of rows and exact CSR slots and peaked at 1.48 GiB anon while preparing.

## 2026-11-28 · Capture and admission

GPU 28435 completed the 48-update signed profile in 35 s scoped, with 27.0 s setup and 45 replayed steps at 27.82 ms wall and 27.00 ms CUDA timeline. It peaked at about 1.9 GiB host anon and 4.3 GiB VRAM. At that pace the six complete traversals (7,518 updates) require approximately 203 s of captured timeline before startup and final save. Admit the fit at 2.6G host, 5 GiB VRAM and four CPUs, with a 4m30s bound for shared contention. Encode the 4,743 frozen held and calibration acquisitions at 2G host, 1.75 GiB VRAM and two CPUs. Evaluate fixed and whole-slice candidate scores in one CPU stage (3G host and two CPUs).

## 2026-11-28 · Held comparison

V7 reached both the W1 donor-disjoint and NP500 source-calibrated targets and recovered 93 of 111 legacy-pruned W1 queries. H1 fell and both pure SwapGuard gates missed.

| Whole-slice R@128 | Legacy | V5 source | V6 pure | V6 source | V7 pure | V7 source |
|---|---:|---:|---:|---:|---:|---:|
| W1 strict (2,736) | .76535 | .87756 | .81177 | .89474 | .83260 | .90936 |
| W1 donor-disjoint (1,713) | .69060 | .84472 | .79043 | .86457 | .82195 | .88616 |
| NP500 (500) | .96000 | .92000 | .83800 | .92800 | .85200 | .94000 |
| H1 (154) | .81818 | .74675 | .72727 | .74675 | .72078 | .71429 |
| W1 legacy-pruned recovered (111) | 0 | 91 | 71 | 90 | 69 | 93 |
| W1 legacy-pruned disjoint recovered (91) | 0 | 73 | 55 | 71 | 55 | 75 |

Relative to V6 source calibration, V7 gained 90 and lost 50 W1 queries (R@128 difference .01462, formula-cluster 95% interval [.00625,.02297]), gained 72 and lost 35 donor-disjoint (difference .02160 [.00931,.03330]), and gained 13 and lost 7 on NP500 (difference .01200 [−.00400,.03000]). H1 gained 3 and lost 8 (difference −.03247 [−.07843,.01282]). The independent V4 reserve fit reduced competitive NLL from 4.23690 to 2.57560 including ridge on 352 reserve queries. Its nonconstant coefficients were 6.08733 and 6.61897.

In H1, the 31 queries with at most two admitted analogs held at .64516 source R@128. The net loss of five hits came from queries with 3–8 donors. The W1 CE-present group gained 49 net hits and the CE-missing group lost 9. All six net NP500 gains came from CE-present acquisitions. The joint higher-LR continuation, wider rivals and 50% CE dropout delivered no held evidence of a selective missing-CE gain.

| Spectrum-only NP500 K64 | Right MRR | Archived perm MRR | Fixed-right null MRR | Matched median rho |
|---|---:|---:|---:|---:|
| V6 native | .34350 | .093356 | .13224 | .25449 |
| V6 frozen candidate L2 | .34082 | .091517 | .13286 | .28407 |
| V7 trained candidate L2 | .36839 | .105030 | .14925 | .21818 |
| V7 gates | — | ≤ .090 | — | ≤ .12 |

The frozen density assay reduced median within-slate Spearman between nnz and absolute null score from .18158 to .07049. Yet matched rank rho rose by .02958 (paired 95% interval [.00005,.05012]). The joint V7 fit reduced matched rho by .03631 against native V6 but raised archive perm by .01167 and fixed-right null MRR by .01700. Candidate density affected null scale and this change failed to remove shared rank. Larger bags reduce the training statistic's permutation baseline and do not force the held fixed slate to agree less. Baselines, score domains and effect directions differ across the two tests.

### Throughput

GPU 28445 completed 7,518 updates and 1,442,400 signed owner visits in 132.9 s, six complete epochs. Its 7,515 captured steps averaged 16.381 ms wall and 16.375 ms CUDA timeline. Fit-attributed GPU busy was 69.9%. Fourteen shared-card samples averaged 91.4% utilization and 410.0 W. Peak host anon was 1.63 GiB and VRAM 4.35 GiB. CPU time was 82.5 s. The first-ten full logged batch medians were rank CE .94003, squared Pearson .15428 and log relative null dispersion .30845. The last ten were .50903, .12035 and .24486, respectively. Squared Pearson remained above the realized .0730 random-permutation benchmark.

GPU 28446 encoded 4,743 frozen held and reserve acquisitions. CPU 28452 completed the fixed and 8,261,601-drawing reads in 64 s scoped, 52.43 s in the whole-slice and source stage, with 1.20 GiB peak anon and 1.27 GiB resident. V6's whole-slice stage took 36.95 s under a different shared workload, so that comparison does not isolate the cost of normalization. H2 stayed sealed and no PubChem SID features were used. All 33 focused tests passed.

[Fit report](../../data/tmp/specworld_substructure_v7_20261127/fit/fit.json) · [GPU receipts](../../data/tmp/specworld_substructure_v7_20261127/usage.jsonl) · [Fixed NP500](../../data/tmp/specworld_substructure_v7_20261127/eval/fixed.json) · [Whole-slice report](../../data/tmp/specworld_substructure_v7_20261127/eval/report.json) · [Paired intervals and acquisition subgroups](../../data/tmp/specworld_substructure_v7_20261127/eval/paired.json) · [Artifact digests](../../data/tmp/specworld_substructure_v7_20261127/artifact-digests.sha256)
