---
date: 2026-11-27
line: specworld
arm: substructure-v6
status: planned
result: unknown
topics: training-recipe, retrieval-recall, shortcut-leakage, analogs
code: scripts/specworld/train_substructure_v5.py, scripts/specworld/evaluate_substructure_v5.py
scratch: data/tmp/specworld_substructure_v6_20261127/
---

## 2026-11-27 · V5 continuation with stronger native swaps and missing-acquisition training

The [v5 listwise record](2026-11-27_specworld_substructure-v5-listwise.md) measured source-assisted R@128 at .84472 W1 donor-disjoint, .92000 NP500 and .74675 H1. Pure native K64 archived permutation MRR was .095157 and matched rho .28203, with final-five logged median squared Pearson .181. The [v4 null projection](2026-11-27_specworld_substructure-v4-swap.md) cleared rho with K32 at a material recall cost and missed archive perm. Measure lighter linear projections on frozen V5 in the independent v6-projection arm.

Continue the exact V5 EMA on its verified signed role tape, with the same sparse inference, B192, ranking temperature and BCE weights. Increase summed relative null dispersion and squared Pearson weight from .50 to 1.75 over 300 steps and hold the effective wrong-truth hinge weight at .125. The hinge retains pressure on the truth's wrong-spectrum rank because an all-ties archive MRR of .10099 exceeds the .090 target. Matched training squared Pearson is computed on paired K≥3 lists and its small-list chance floor differs from held fixed-K64 Spearman. Target training squared Pearson below .03, with listwise CE and held right K64 MRR as signal-preservation controls.

Mask all CE values for an acquisition with probability .35 via the native NaN path. Drop each live guarded analog slot independently with probability .30 before trunk encoding and fingerprint transfer. This is additional to the signed resident similarity-radius augmentation. Wrong branches reuse each swap partner's exact augmented state and guard mask with the receiver's formula. Peak LR .00010 with a 100-update warmup. Use up to six complete owner epochs with fresh dropout randomness, revisiting the first two signed acquisition-view plans for epochs five and six. No extra bank rebuild or data access. Record the early and late fit trend. The combined continuation tests coverage robustness and native suppression together. It does not identify their individual effects.

Keep H2 sealed. Use no PubChem SID features. Report pure native fixed right K64 MRR, archived perm MRR (goal ≤.090) and matched fixed-right rho (goal ≤.12). Score all 8,261,601 held drawings under pure and independent V4-reserve source calibration. Target source-assisted W1 disjoint ≥.84, NP500 ≥.93, H1 ≥.82. Compare to V5 pure and source and to frozen legacy, including the exact 111 pruned W1 roles.

### Compute

Reuse 240,400 signed positives, exact 215 MiB CSR and role arrays, and resident signed guarded acquisitions. No candidate neural pass. Each step still costs one B192 spectrum encoding plus two bit-head and sparse score passes, each reading at most B192 × 17 × 1,238 selected bit values, before optimizer work. Additional random masks cost below B192 × (1+L) draws. Previous captured 18.962 ms CUDA/update implies 142.5 s of GPU timeline across 7,518 updates, excluding startup. Predict under 175 s scoped, close to the 1.73 GiB host and 4.14 GiB VRAM peaks of v5. A 48-update real profile will establish any extra compilation or replay cost. Declare 2.6G host, 5 GiB VRAM, four CPUs and three minutes for potentially cold profile. Source-heavy evaluation stays on CPU after holdout encoding. The v5 measured baseline was 12.1 s encoding all 4,743 acquisitions and about 50 s scoped CPU scoring, including direct comparison arms omitted here.

Before held scoring, measure the last two windows of eight logged full batches during fit epoch four. Run epochs five and six only if median CE falls by more than .015 or median squared Pearson falls by more than .005. Early stop and the warmup/decay horizon are determined from signed fit data alone.

The frozen held acquisition masks show 154/154 H1 have complete CE missing, versus 338/500 NP500 and 878/2,736 W1. H1 is not an analog-sparse panel overall: 8 median donor slots versus 6 NP500 and 5 W1. Compare H1 with 0–2 donors (31 queries) and 3–8 donors (123) separately. Dropout remains a joint treatment.

Profile 28370 completed 48 signed updates. It took 33.9 s scoped including 24.9 s setup, with 45 captured updates at 28.87 ms wall and 27.24 ms CUDA timeline each under contention. Peak anon was 1.98 GiB and VRAM 4.12 GiB. Full fit GPU timeline should be approximately 137 s for four or 205 s for six at that measured rate, with the shared-card mix as a source of variance. Declare 2.6G host, 4.75 GiB device, four CPUs and a four-minute limit. The encode uses the manifest-bound v5 calibration tape whose candidate and input spectra are byte-identical to v4's. Omit the optional direct channel in v6.

The exact finite-list random-permutation benchmark for the fit's squared Pearson statistic is .1060 on its eligible K≥3 lists. The .03 target asks for substantially less shared direction than ordinary random order.
