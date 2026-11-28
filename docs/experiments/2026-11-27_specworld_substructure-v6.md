---
date: 2026-11-27
line: specworld
arm: substructure-v6
status: completed
result: V6 source R@128 .89474 W1, .86457 donor-disjoint, .92800 NP500 and .74675 H1. Pure archive perm .09336 and matched rho .25449 miss .090/.12.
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

## 2026-11-27 · Native held result

The continuation improved W1 in both scoring lanes and picked up four net NP500 queries after source calibration. Source-calibrated H1 stayed at 115/154. The pure score improved both fixed NP500 null measures from V5 but missed the new SwapGuard gates. Neither [the frozen light projections](2026-11-27_specworld_substructure-v6-projection.md) nor the continuation qualified as a full legacy replacement.

| Whole-slice R@128 | Legacy | V5 pure | V5 source | V6 pure | V6 source |
|---|---:|---:|---:|---:|---:|
| W1 strict (2,736) | .76535 | .79313 | .87756 | .81177 | .89474 |
| W1 donor-disjoint (1,713) | .69060 | .76941 | .84472 | .79043 | .86457 |
| NP500 (500) | .96000 | .83600 | .92000 | .83800 | .92800 |
| H1 (154) | .81818 | .73377 | .74675 | .72727 | .74675 |
| Legacy-pruned W1 recovered (111) | 0 | 71 | 91 | 71 | 90 |
| Legacy-pruned W1 disjoint recovered (91) | 0 | 55 | 73 | 55 | 71 |

Source-calibrated V6 versus V5 gained 85 and lost 38 W1 queries, with a paired formula-cluster R@128 delta of .01718 (95% interval [.00964,.02507]). On donor-disjoint, 62 gains and 28 losses yielded .01985 [.00883,.03083]. NP500 had 9 gains and 5 losses, delta .00800 [−.00600,.02200]. H1 had 2 gains and 2 losses [−.02615,.02548]. V6 met the .84 donor-disjoint target and came one net NP500 query short of .93. The H1 target was .82.

| Spectrum-only fixed NP500 K64 | Right MRR | Archive perm MRR | Fixed-right null MRR | Matched median rho |
|---|---:|---:|---:|---:|
| V5 native | .33337 | .095157 | .13259 | .28203 |
| V6 native | .34350 | .093356 | .13224 | .25449 |
| V6 gates | — | ≤ .090 | — | ≤ .12 |

The independent 352-query source calibration reduced rank NLL from 3.77612 to 2.51190 including ridge. The nonconstant source coefficients were 5.38927 and 5.61693. Those features never entered either fixed-slate law.

The H1 group with 0–2 guarded donors gave .64516 versus .67742 source-calibrated V5 (one fewer hit among 31). The 3–8 donor group gained one net hit among 123 (.76423 to .77236). In W1, the CE-present subset gained 45 net queries and the CE-missing subset gained two. In NP500, all four net gains were in the CE-present subset. These descriptive splits provide no evidence for a selective gain on missing-CE or sparse-analog queries. Swap weight, dropout and further training changed jointly.

### Fit and compute

Job 28378 completed four signed epochs, 961,600 visits and 5,012 updates in 131.7 s. The preregistered final-fit-window comparison produced ΔCE +.06390 and Δsquared Pearson +.00023, ending before the optional extra epochs. The last ten full logged batches had median rank CE .63980, squared Pearson .17666 and log relative null dispersion .26134. Their corresponding first-ten medians were .82386, .19689 and .30803. The trained squared Pearson did not approach .03.

The 5,009 captured replays averaged 23.550 ms wall and 23.535 ms CUDA timeline. Fit-attributed sampled GPU busy was 48.8%. Thirteen shared-card samples averaged 97.8% utilization and 459.9 W. Host anon peaked at 1.79 GiB and device memory at 4.14 GiB. CPU time was 82.9 s. GPU job 28379 encoded the frozen 4,743 held and reserve acquisitions in 9.5 s scoped, with 1.34 GiB anon and 1.26 GiB VRAM. CPU job 28388 completed both K64 controls and all 8,261,601 whole-slice drawings in 47 s (36.95 s in the source and whole-slice stage), peaking at 1.14 GiB anon and 1.20 GiB resident.

The 31 focused tests passed. H2 stayed sealed and no PubChem SID counts were used.

[Fit report](../../data/tmp/specworld_substructure_v6_20261127/fit/fit.json) · [Scoped GPU receipts](../../data/tmp/specworld_substructure_v6_20261127/usage.jsonl) · [Fixed NP500](../../data/tmp/specworld_substructure_v6_20261127/eval/fixed.json) · [Whole-slice report](../../data/tmp/specworld_substructure_v6_20261127/eval/report.json) · [Paired and acquisition-stratified comparisons](../../data/tmp/specworld_substructure_v6_20261127/eval/paired.json) · [Artifact digests](../../data/tmp/specworld_substructure_v6_20261127/artifact-digests.sha256)
