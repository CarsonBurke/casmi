---
date: 2026-11-27
line: specworld
arm: substructure-v7
status: planned
result: unknown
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
