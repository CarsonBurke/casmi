---
date: 2026-11-26
line: codex-fwd-gap
arm: np-kernel-density
status: completed
result: On 141 informative W1 NP pairs, legacy retains 5.67 pp [−4.08, 15.49] with a flat common tight kernel. Kernel swap changes zero v3.1 decisions. Legacy has denser fit analogs, but truth-relative nearest coverage has rho −.071 raw and −.116 flat.
topics: forward-model, spectrum-density, shortcut-leakage, eval-protocol
code: scripts/fwd_gap/common_kernel.py
scratch: data/tmp/codex_fwd_gap_20261126
---

## 2026-11-26 · W1 NP common mass kernel and fit coverage

Freeze exactly the 143 W1 NP pairs and 351 query acquisitions from the sealed differential autopsy. Compare relative product yield after tight support intersection across both candidates and checkpoints. Reuse v2 per-edge gate-free allocated mass and replay the signed v3.1 checkpoint only for 702 eligible candidate acquisitions. Reuse stored graph and spectrum addresses, with no new molecular derivation. Apply each checkpoint's mass error kernel to both emitters, and use a flat unit kernel on the same 5 ppm/.001 Da edge windows as a sensitivity. Aggregate allocated ions to observed coordinates first, renormalize over the shared product peaks, then compare truth and rival weighted by measured linear intensities. Require two distinct support peaks per scan and preserve each bag equally. Record signed native per-peak parity, edge geometry agreement, and the family-paired W1 NP interval. If common kernels erase most of the native tight gap the mass-law hypothesis survives. If a similar gap persists even with exact common support and a flat kernel, relative abundance allocation is the source of this comparison's gap. This would leave learned representations, fit inventory and objective confounded.

Independently use exact archival fit memberships and one shared Tanimoto representation on both corpora. Measure nearest-neighbor and density for truth and rival with molecules counted once. Test directional association of corpus coverage differences with the paired raw and conditional score gaps, preserving families and fit owner/scope denominators. A favorable legacy neighbor advantage should predict relative legacy wins if fit breadth explains much of the fixed-pair gap. Treat the analysis as observational and report thin or missing coverage. No GPU. One replay of 702 candidate acquisitions is the analytic minimum, about 60 CPU-s from the upstream 7,911-instance reference, plus retile and archive I/O. Plan 65–140 CPU-s, 1.4–2.3 GiB anonymous, 3 CPU slots and a 5.5 GiB cap. This companion reuses the unchanged v2 edge table and the peak-gate checkpoint authenticated by the [differential autopsy](2026-11-26_codex-fwd-gap_differential-autopsy.md).

## 2026-11-26 · Reciprocal kernel read

| Kernel applied to the two frozen allocations | Fwd-v2 | Forward-v3.1 | Legacy lead, family 95% CI |
|---|---:|---:|---:|
| Each checkpoint's own kernel | 61.70% | 55.32% | 6.38 pp [−2.11, 15.44] |
| Legacy kernel on both | 61.70% | 55.32% | 6.38 pp [−2.11, 15.44] |
| v3.1 kernel on both | 62.41% | 55.32% | 7.09 pp [−1.43, 16.18] |
| Flat unit kernel on both | 63.83% | 58.16% | 5.67 pp [−4.08, 15.49] |

All rows use the same 141 informative bags from 143 signed NP pairs, across 125 families. Of 351 acquisitions, 341 have at least two distinct tight shared product peaks. All 12,391 tight common peak slots have exactly equal sorted residual multisets, with multiplicity, across checkpoints for each candidate. They cover 70.16% of measured product TIC on average over acquisitions. Each model has 105,789 tight match edges. In this cell the inference-time kernel swap flips **zero** v3.1 pair decisions and moves **one** v2 decision in v2's favor. The broad-support 11.19 pp gap is a different support restriction. Tight support lowers the point estimate to 6.38 pp, and the flat kernel preserves eight of the nine net legacy wins under native tight kernels. The tight interval is wide. This intervention isolates inference-time weighting and leaves open whether historical mass kernels influenced learned allocation during training.

The initial job 27361 and precision-aligned job 27362 give identical decisions and uncertainty summaries. The final run uses the same float32 boundary mask for all three kernels on both models. v2 kernel recomputation agrees within 0.000000954 nats. Retiling into 18 CPU tiles preserves all signed weights, masses and tight support against the previous replay. v3.1 tight per-peak drift is .00027 mean and .00123 p95, with max .03722 nats against the previous BF16 tile layout. Final job cost 30.15 CPU-s, 1.17 GB peak anonymous and zero GPU. [Kernel receipt](../../data/tmp/codex_fwd_gap_20261126/np-kernel-exact/report.json) · [Kernel pair margins](../../data/tmp/codex_fwd_gap_20261126/np-kernel-exact/pairs.parquet)

## 2026-11-26 · Fitted analog coverage

Fwd-v2's step-5180 fit ledger contains 263,236 corpus owners. Forward-v3.1's signed epoch covers 240,400, all within the legacy owner set. The 22,836 legacy-only owners are 8.7% of its fit inventory and supply 50.7% of its truth neighbors at Morgan r2/2048 Tanimoto ≥.70, averaged per held truth. Neither corpus contains exact matches to either endpoint under the two archived key definitions. Use 286 exact held drawings, exact fit spellings, and cached descriptors throughout. Repeating with the same corpus spelling for both models also separates owner inclusion from the v3.1 catalogue drawing choice.

| W1 NP endpoint and descriptor | Fwd-v2 actual | v3.1 owners with corpus spelling | v3.1 actual |
|---|---:|---:|---:|
| Truth mean nearest Tanimoto | .7319 | .6630 | .6564 |
| Rival mean nearest Tanimoto | .6562 | .6187 | .6102 |
| Truth mean neighbors ≥.70 | 7.73 | 3.81 | 3.80 |
| Rival mean neighbors ≥.70 | 3.10 | 1.47 | 1.42 |

The truth nearest loss is .0755, of which .0689 is already present when dropping only the legacy-exclusive owners under the common spelling. Actual v3.1 training drawings use different spellings for 226,241 shared owners, with 11,180 fingerprint changes. The remaining .0066 truth nearest loss follows the drawing change. These are descriptor differences, rather than estimates of causal model impact.

Define relative nearest advantage as the legacy-minus-v3.1 nearest similarity difference at the truth minus the same difference at the rival. The native legacy win gap is +7.84 pp on 51 legacy-advantaged pairs, +20.00 pp on 65 tied pairs, and +22.22 pp on 27 v3.1-advantaged pairs. Spearman rho against the paired win change is −.071 [−.233, .093] for the native gap, −.028 [−.218, .154] for the broad shared conditional gap, and −.116 [−.277, .061] for the common-tight flat gap. Relative log neighbor count at .70 gives rho −.025 [−.212, .155] native and −.131 [−.301, .060] flat. The equivalent flat sign split is 0/51, +2/64, +6/26 net legacy wins. Thus nearest and count coverage differ markedly across fit inventories, while their per-pair contrasts do not predict wins in the expected direction. Family intervals and a single fingerprint representation limit the inference. The comparison leaves training source/acquisition frequencies, chemically specific analogs, and objective effects unresolved.

This CPU read rules out a direct mass-kernel replacement as a repair for the measured difference. The surviving difference concerns fragment allocation with equal tight support. A matched fit would hold guard-approved owners, scan identities, kernels and observation law fixed, then vary fit weighting/objective and drawing convention independently. The observed coverage gradient supplies no basis to restore embargoed analogs. No next model was fit.

Job 27363 reached the fingerprint census before Numba rejected a tuple-unpack shape in parallel lowering. The explicit output dimensions ran in job 27364 at 16.65 CPU-s and 0.90 GB peak anonymous inside the measured scope with zero GPU. [Density receipt](../../data/tmp/codex_fwd_gap_20261126/np-density/report.json) · [Density pair rows](../../data/tmp/codex_fwd_gap_20261126/np-density/pairs.parquet)
