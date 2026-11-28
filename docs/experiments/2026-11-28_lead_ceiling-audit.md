---
date: 2026-11-28
line: lead
arm: ceiling-audit
status: completed
result: "z_np native catalogue 0/204; expanded catalogue and tested local edits still miss 173/204 (84.80% [79.60, 89.22]); W1 v6 R@128 88.68% [87.21, 90.15] given catalogue presence. W1 Forward-v4-to-lattice mass support +6.77 pp [6.28, 7.31]; only 9.69% [8.35, 11.15] qualify for the replicate assay. Gen-v3 requires 32.74/39.98/40.45 mean zero-filled fixed-slot edits on W1 parent misses/NP500/z_np. Physical accuracy ceiling and full release loss attribution remain unresolved."
topics: eval-protocol, retrieval-recall, c3-absent-truth, forward-model, library-matching, kaggle-serving
---

## 2026-11-28: ceiling-audit (lead)

### Summary

Values are percentages with 95% intervals, except the two bond-count rows. W1 mix reweights the signed W1 donor-disjoint C1/C2/C3 classes to .16/.45/.39. The unmasked W1 C3 class contains simulated absences whose keys can still exist in the current catalogue. NP500 and H1 lack the corresponding signed class partition. z_np supplies catalogue-absent C3 evidence.

| Measure | W1 disjoint (1,713) | NP500 (500) | H1 (154) | z_np (204) | W1 class mix |
| --- | ---: | ---: | ---: | ---: | ---: |
| Truth-formula catalogue key observed | 97.49 [96.74, 98.19] | 100.00 [99.24, 100.00] | 100.00 [97.57, 100.00] | 0.00 [0.00, 1.85] | 97.43 [96.44, 98.23] |
| Expanded approved catalogue, z_np exact keys | — | — | — | 11.76 [7.88, 16.51] | — |
| Catalogue if C3 is genuinely absent | — | — | — | — | 59.43 [58.59, 60.11] |
| Legacy stage 1 R@48 given catalogue presence | 66.05 [63.92, 68.15] | 93.20 [90.80, 95.20] | 65.58 [57.69, 73.25] | — | 67.91 [65.73, 70.15] |
| Legacy stage 1 R@128 given catalogue presence | 70.42 [68.38, 72.51] | 96.00 [94.20, 97.60] | 81.82 [75.32, 87.90] | — | 72.31 [70.28, 74.26] |
| Legacy stage 1 R@512 given catalogue presence | 75.87 [73.84, 77.92] | 98.20 [97.00, 99.20] | 94.16 [89.74, 98.00] | — | 78.18 [76.75, 79.57] |
| Substructure-v6 R@48 given catalogue presence | 81.44 [79.59, 83.28] | 86.00 [82.80, 89.20] | 59.74 [51.35, 67.76] | — | 82.22 [79.99, 84.32] |
| Substructure-v6 R@128 given catalogue presence | 88.68 [87.21, 90.15] | 92.80 [90.40, 95.20] | 74.68 [66.88, 82.12] | — | 89.31 [87.67, 90.82] |
| Substructure-v6 R@512 given catalogue presence | 96.29 [95.37, 97.20] | 97.80 [96.40, 99.00] | 88.31 [82.05, 93.84] | — | 96.75 [95.96, 97.52] |
| Fixed graft menu (W1 parent-absent, n=439) | 22.10 [18.24, 26.02] | 6.00 [4.00, 8.20] | — | 0.98 [0.00, 2.48] | — |
| Exact one-site edit, any of up to four V4 donors | 6.15 [4.09, 8.53] | 3.80 [2.20, 5.60] | — | 0.98 [0.00, 2.49] | — |
| Exact one-site edit, nearest V4 donor | 5.01 [3.17, 7.06] | 2.60 [1.20, 4.00] | — | 0.98 [0.00, 2.49] | — |
| Nearest V4 analog, ≤1 tailoring edit, composition upper bound | 23.69 [19.86, 27.89] | 20.80 [17.20, 24.40] | — | 16.67 [11.76, 22.00] | — |
| Nearest V4 analog, ≤2 tailoring edits, composition upper bound | 41.91 [37.53, 46.55] | 43.80 [39.40, 48.00] | — | 41.18 [34.59, 48.02] | — |
| Nearest V4 analog, ≤3 tailoring edits, composition upper bound | 43.51 [39.08, 47.97] | 48.40 [43.99, 52.60] | — | 50.49 [43.28, 57.49] | — |
| Nearest V4 analog, ≤4 tailoring edits, composition upper bound | 43.96 [39.59, 48.51] | 50.60 [46.40, 54.80] | — | 51.96 [44.77, 58.83] | — |
| Archived guarded spectral K8, one edit | — | — | — | 1.47 [0.00, 3.05] | — |
| Archived guarded spectral K8, ≤2 edits | — | — | — | 3.92 [1.46, 6.90] | — |
| Outside tested catalogue, graft and K8 edit union | — | — | — | 95.10 [92.04, 98.03] | — |
| Outside expanded catalogue, graft and K8 edit union | — | — | — | 84.80 [79.60, 89.22] | — |
| V5 at 48 blind attempts (W1 parent-absent, n=439) | 64.46 [59.88, 68.80] | 15.40 [12.50, 18.83] | — | 1.47 [0.50, 4.23] | — |
| One-step AR control at 48 blind attempts (W1 parent-absent, n=439) | 2.05 [1.08, 3.85] | 0.60 [0.20, 1.75] | — | 0.00 [0.00, 1.85] | — |
| Gen-v3 donor initialization, retained bond conflicts per query (count) | 16.20 [15.59, 16.76] | 17.31 [16.43, 18.27] | — | 17.96 [16.76, 19.26] | — |
| Gen-v3 donor initialization, zero-filled fixed-slot edits per query (count) | 32.74 [31.52, 34.03] | 39.98 [38.02, 41.97] | — | 40.45 [37.90, 43.26] | — |
| Gen-v3 explicit conflicts among retained bonds | 67.91 [66.51, 69.38] | 57.90 [55.84, 59.80] | — | 61.81 [58.76, 64.98] | — |
| Gen-v3 explicit conflicts among all atom pairs | 4.67 [4.29, 5.05] | 2.32 [2.17, 2.49] | — | 2.54 [2.30, 2.81] | — |
| Gen-v3 zero-filled edits among all atom pairs | 9.43 [8.80, 10.06] | 5.35 [5.10, 5.64] | — | 5.73 [5.35, 6.17] | — |
| W1 Stage 2 OOF parent misses before C3 | 25.63 [23.24, 28.05] | — | — | — | 23.10 [21.18, 24.84] |
| W1 Stage 2 OOF truth proposed, without unique rank 1 | 15.24 [13.52, 16.94] | — | — | — | 18.13 [15.68, 20.50] |
| W1 Stage 2 OOF unique rank 1 before C3 | 59.14 [56.59, 61.70] | — | — | — | 58.78 [55.98, 61.62] |
| Two cuts, TIC | 68.66 [67.12, 70.14] | 53.41 [51.12, 55.77] | 58.83 [54.48, 63.21] | 55.94 [51.68, 59.85] | 66.71 [64.97, 68.37] |
| Two cuts, bright peaks | 53.71 [52.31, 55.17] | 39.94 [38.01, 42.03] | 39.06 [35.74, 42.42] | 44.13 [40.36, 47.58] | 52.26 [50.74, 53.82] |
| Two cuts with water loss, TIC | 75.53 [74.21, 76.82] | 62.76 [60.42, 65.23] | 71.89 [68.07, 75.64] | 67.13 [63.26, 70.69] | 74.19 [72.55, 75.78] |
| Two cuts with water loss, bright peaks | 63.10 [61.73, 64.47] | 52.27 [50.11, 54.46] | 52.47 [48.79, 56.24] | 57.28 [53.70, 60.55] | 61.98 [60.49, 63.59] |
| Forward-v4 and cascade, TIC | 84.46 [83.38, 85.54] | 75.30 [73.19, 77.54] | 79.07 [75.35, 82.47] | 78.79 [75.52, 81.81] | 83.18 [81.68, 84.57] |
| Forward-v4 and cascade, bright peaks | 75.75 [74.59, 76.92] | 68.09 [65.98, 70.33] | 61.02 [57.04, 64.87] | 72.20 [68.85, 75.25] | 74.47 [73.02, 75.93] |
| Full monoisotopic lattice, TIC | 91.23 [90.30, 92.08] | 86.62 [85.09, 88.16] | 85.24 [81.98, 88.26] | 90.89 [89.08, 92.49] | 90.21 [88.92, 91.40] |
| Full monoisotopic lattice, bright peaks | 87.39 [86.37, 88.34] | 82.70 [81.10, 84.36] | 71.78 [67.92, 75.40] | 86.24 [83.92, 88.40] | 86.28 [84.95, 87.55] |
| Lattice including isotope states, TIC | 93.19 [92.40, 93.90] | 89.62 [88.29, 90.92] | 87.93 [84.95, 90.57] | 93.21 [91.54, 94.58] | 92.55 [91.45, 93.51] |
| Lattice including isotope states, bright peaks | 90.96 [90.13, 91.75] | 87.30 [85.93, 88.68] | 76.93 [73.55, 80.22] | 89.76 [87.80, 91.58] | 90.24 [89.09, 91.23] |
| Outside lattice including isotope states, TIC | 6.81 [6.10, 7.60] | 10.38 [9.08, 11.71] | 12.07 [9.43, 15.05] | 6.79 [5.42, 8.46] | 7.45 [6.49, 8.55] |
| Outside lattice including isotope states, bright peaks | 9.04 [8.25, 9.87] | 12.70 [11.32, 14.07] | 23.07 [19.78, 26.45] | 10.24 [8.42, 12.20] | 9.76 [8.77, 10.91] |
| Residual TIC above the measured precursor | 1.85 [1.60, 2.10] | 3.71 [3.01, 4.44] | 0.31 [0.09, 0.63] | 1.79 [1.27, 2.39] | 1.82 [1.56, 2.08] |
| Residual TIC on incompatible precursor/adduct assignments | 0.50 [0.29, 0.77] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.52 [0.30, 0.75] |
| Residual TIC on scans compatible with an alternate adduct | 0.06 [0.01, 0.14] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.06 [0.01, 0.12] |
| Queries with a qualified same-formula replicate comparison | 9.69 [8.35, 11.15] | 11.60 [9.00, 14.60] | 0.00 [0.00, 2.43] | 0.00 [0.00, 1.85] | 10.33 [8.60, 12.27] |
| Qualified pairs separated at the replicate operating point | 91.16 [84.97, 95.30] | 82.61 [67.82, 93.70] | — | — | 91.24 [83.66, 95.52] |
| Queries with observed replicate-scale overlap | 2.51 [1.81, 3.33] | 2.00 [0.80, 3.40] | — | — | 2.57 [1.76, 3.59] |
| Queries with observed or possible overlap among measured rivals | 80.21 [78.28, 82.02] | 56.60 [52.20, 61.00] | 63.64 [55.84, 71.43] | 62.75 [56.37, 69.12] | 78.94 [76.56, 81.21] |
| Third-repeat placebo separation | 30.67 [26.69, 34.87] | 29.87 [21.44, 41.37] | — | — | 34.01 [28.33, 40.08] |
| Rank replay, no truth key in the audited proposal sets | 13.60 [11.99, 15.32] | — | 18.18 [11.92, 25.00] | — | 12.26 [10.80, 13.71] |
| Rank replay, verified C3 truth omitted by placement | 0.53 [0.23, 0.90] | — | — | — | 0.47 [0.20, 0.81] |
| Rank replay, outranked by an observed separating rival | 1.40 [0.82, 2.06] | — | — | — | 1.80 [0.91, 2.83] |
| Rank replay, all higher rivals overlap at the assay operating point | 0.12 [0.00, 0.30] | — | — | — | 0.10 [0.00, 0.26] |
| Rank replay, all higher rivals are different-formula | 0.47 [0.17, 0.81] | — | 0.65 [0.00, 2.01] | — | 0.41 [0.15, 0.71] |
| Rank replay, outranked with unresolved separation | 20.78 [18.83, 22.74] | — | 40.26 [32.69, 48.67] | — | 22.76 [20.15, 25.41] |
| Rank replay, top ties | 0.00 [0.00, 0.26] | — | 0.00 [0.00, 2.62] | — | 0.00 [0.00, 1.34] |
| Rank replay, unique rank 1 | 63.11 [60.66, 65.63] | — | 40.91 [33.12, 48.70] | — | 62.21 [59.33, 65.16] |
| Rank replay, MRR@25 × 100 | 69.93 [67.79, 72.01] | — | 51.25 [44.31, 58.00] | — | 69.56 [67.14, 71.94] |

### Before the reads

Use the signed W1 donor-disjoint, NP500 right, H1 and z_np development rosters. Keep H2 sealed. Separate truth-formula catalogue membership, metric-key survival at each cutoff and candidate support under fixed edit grammars. For spectra, measure mass-window support on the observed centroids and compare independent acquisitions matched on acquisition conditions. For ranking, prefer demonstrated release-component parity on an archived panel and keep the C3 placement qualification on its own parent. Fixed board class weights are .16/.45/.39; require support for all contributing classes or report the missing mass. Resample queries or families, keeping paired arms together.

Predict the strongest correctable losses are proposal support for catalogue-absent queries and unused signal among supported ranking misses. Predict v6 improves W1 R@128 conditional on membership, with weaker or reversed transfer on NP500 and H1. Predict deeper cut and ion grammars explain progressively more TIC and that the largest carrier gain is on non-protonated adducts. Replicate overlap is an operating-point measurement. Its extrapolation needs measured rival coverage and cannot establish a universal Bayes error from finite reference spectra.

Proposal pass projects archived columns and joins signed roles: predict 15–50 CPU-s (floor 6 CPU-s for the rank scan and joins), 0.9 GiB peak anon (floor .45 GiB), two CPUs, 3 GiB cap. Physics pass uses each distinct truth structure and formula index once, then streams scans and matched centroids: predict 70–350 CPU-s (floor 30 CPU-s), 1.0–2.5 GiB anon (floor .45 GiB), two CPUs, 5 GiB cap. Loss pass uses one H1 K128 model prediction on held feature rows and projected W1 score/action tapes. Predict 12–45 CPU-s (floor approximately 5 CPU-s to read and bind the tapes plus score 19,703 H1 rows), 0.8 GiB anon (floor .4 GiB), two CPUs, 3 GiB cap. Zero GPU-s and no fits.

Identifiability pass joins signed query acquisitions to approved same-formula library references, excludes acquisition copies and matches replicate comparisons on reference collection, adduct, domain/resolution and CE status. Predict 45–150 CPU-s (floor 15 CPU-s for the library projection and unique scan pairs), .6–.9 GiB peak anon (floor .15 GiB), two CPUs, 1.5 GiB cap. Predict that distinguishable pairs predominate among matched references, with sparse qualification in some cells.

For the exact one-edit addendum, screen the 1,143 archived graft queries by the complete tailoring composition alphabet, then enumerate legal one-site moves for surviving admitted donors only. Predict 5–35 CPU-s (floor 3 CPU-s for cached graph gathers and single-site work), .4–.8 GiB anon, two CPUs, zero GPU-s. Expect graph reach materially below the elemental ceiling.

### Proposal read

The W1 legacy comparator is the frozen quartet nomination on its capped parent. NP500 uses the Kin2 DB nomination, and H1 the Omni-total parent. Legacy uses the archived deterministic rank. A separate exact-key lookup on the same signed formula index confirmed all 43 W1 truths with absent v6 ranks are absent from the slice. v6 uses the corrected metric-key tie expectation at each cutoff over the truth-formula slice. The W1 slice comparison gives v6 the truth formula and removes legacy parent restrictions, so it localizes avoidable loss in nomination and parent width together. H1 and NP500 show that the same replacement can lose exact recall where the incumbent parent is stronger.

The graft-only W1 row and V4 donor rows use the 439 guarded donor-disjoint parent misses. They are a proposal stress test. Only the NP500 and z_np rows use their complete panels. For the nearest available V4 donor, the composition screen includes added, removed and exchanged groups and allows zero-delta relocation or bond switches. It tests whether the net element delta is a sum of at most K prescribed actions. Graph connectivity, legal sites, valence and reaction ordering can only shrink that reach. A missing donor cannot contribute. The exact one-site assay exhausts the neutral grammar’s registered legal sites on up to four admitted V4 donors after the composition filter. Charged graphs outside that grammar are unsupported. The older eight-donor exact witnesses use a separate guarded spectral retrieval. Both z_np one-site hits already appeared in the tested union. The admitted one-site reduction (28512) used 8.23 CPU-s and .796 GiB sampled peak anon.

The 194 of 204 z_np truths missing from the native catalogue and tested local-edit union identify the demand for proposals outside those routes. The expanded approved catalogue covers 24 exact truth keys and reduces the union residue to 173 of 204. Both values depend on the enumerated sources. Even the composition-only four-edit envelope from the nearest V4 analog admits 106 of 204. The generator's observed 48-attempt reach depends on the learned distribution and routing. The tabulated individual AR and V5 intervals are Wilson intervals on the original query denominators. The rest of the proposal table uses 2,000 formula-cluster resamples within class, with Wilson boundary intervals where the outcome is constant. Gen-v3 archived starting roles bind its internal locked V4 panel. Its alignment transfers positive donor bonds and masks other pairs. A distance that treats those masks as unknown differs from one that zero-fills them. Every bond can be reassigned during denoising, so the starting distance is a conditioning diagnostic. A matched run would need its initial atom-labelled bond tensor and truth atom assignment for each audited query, keeping no-donor and padding cases explicit. The addendum applies the released operator in a controlled initialization using the supplied truth formula and the signed first-donor tape.

[Proposal tape and receipt](../../data/tmp/ceiling_audit_20261128/proposals.json) · [Exact-key proposal unions](../../data/tmp/ceiling_audit_20261128/proposal-union.json) · [AR vs V5](2026-11-27_specworld_gen-ar-v1.md) · [Graft build](2026-11-27_specworld_generator-v1.md) · [V6 retrieval](2026-11-27_specworld_substructure-v6-projection.md)

### Loss assay

The archived held-family W1 Stage 2 capped-prior control uses the frozen parent. It has 439 parent misses, 261 proposed truths without a unique first place and 1,013 unique first places. A query can have zero MRR@25 while its truth remains on the shelf. The exact-key parent witness distinguishes these cases. MRR@25 was .63792 [.61369, .66194] and .64052 [.61623, .66592] with the fixed W1 class mix. The Stage 2 OOF tape has query ranks but no ordered rival keys. [OOF reduction](../../data/tmp/ceiling_audit_20261128/w1-stage2-oof.json)

The W1 C3 replay uses the active-v7 Stage 2-native router's disjoint qualification, with 20% requests and the Omni-only K16 risk-1 placement. Its rank parent is the legacy W1 2q shelf. The H1 assay applies the released Stage2-v5.3 bundle to its fixed archived K128 verification slate under the recorded C3 acquisition bypass. H1 influenced feature selection. The audits therefore bind individual release components and their archival inputs. An exact decomposition of the entire deployed W1 pipeline would require a blind score and issuance tape from that composition.

Count each metric key once at its best score and keep top ties separate. For a strictly outranked truth, use all rival keys above it. At least one qualifying separation marks an observed separating rival. Observed overlap requires evidence for every above-truth rival. A different-formula set and unqualified cases have their own labels because this replicate assay is same-formula. A W1 ranked-key miss can be split further if the eligible verified archive contained the truth and placement omitted it. The decomposition measures top-1 events, with expected-tie MRR@25 reported separately.

### Physics and replicate assays

The physics read uses positive raw centroid intensities, including the precursor region. It averages linear TIC and the fraction of peaks above 1% of scan base peak within each query, then across queries. The primary window is 30 ppm or 3 mDa, whichever is wider. The tight sensitivity uses 5 ppm or 1 mDa. The two-cut grammar uses native H shifts and carrier rules. Forward-v4 adds its bounded water-loss states and uses the native up-to-three-cut table with its two-cut fallback. The cascade reweights the same mass support. The lattice takes the signed precursor-plus-adduct elemental box, allows ±2 H, and collapses carrier routes with the same final ion composition. The isotope sensitivity adds feasible M+1/M+2 states.

Mass feasibility says which observed masses could come from a truth under a grammar. It does not identify the source of a feasible peak or whether the truth receives more support than an isomer. The residual diagnostics record incompatible precursor masses, alternative adduct assignments that would fit, and centroid mass above the precursor. Noise, contamination and assignment error can all contribute to the same residual. Centroid-only evidence supplies no separate causal fractions. The original scans or contamination controls would be required to narrow the attribution.

The replicate read closes exact acquisition copies and removes processed contained copies, including cross-label copies. Independently measured truth and rival references share adduct, source collection, instrument domain, resolution and CE bin where recorded. Two independent truth repeats anchor the fragment-entropy contrast. The score of a third truth repeat, where present, provides a same-molecule placebo under the same comparison. Even exchangeable continuous scores can produce a one-cell separation call one-third of the time, and using any cell increases that chance.

Observed overlap is specific to the comparator and measured coverage. Different acquisitions or a richer comparator may separate the pair. Unsupported truth–rival pairs can contribute unobserved ambiguity. Even exact equality of the observed distributions would determine a forced-choice error only with a prior over the rival identities. A two-way equal-probability ambiguity, for example, contributes 50% top-1 and 75% expected MRR. A fraction of queries with any overlapping rival cannot supply the Bayes ceiling by subtraction. [Prior near-isomer evidence](2026-11-22_omnirow_isomer-discriminator.md)

The physics job covered 4,282 W1 scans, 3,569 NP500 scans, 1,997 H1 scans and 355 z_np scans. The z_np estimates use 203 of 204 bags with usable positive centroids and precursor metadata. The lattice improved TIC support over Forward-v4 by 6.77 pp [6.28, 7.31] on W1 and 12.10 pp [9.53, 14.97] on z_np. W1 sodium scans gain 10.62 pp [8.54, 12.86] over Forward-v4 across 247 queries. At mass ≥550 Da the gains are 10.03 pp [8.22, 12.49] on W1 and 15.15 pp [12.35, 18.24] on NP500. The tight-window gains in those cells are 17.05 pp [14.14, 20.35] and 22.73 pp [19.85, 25.73]. These gains compare nested mass-support objectives at fixed measured spectra. The archive provides exact adduct × mass-bin estimates, intervals and denominators for TIC and bright-peak fractions.

The three residual diagnostics in the summary use all TIC as their denominator and can overlap. In W1, alternate-adduct compatibility accounts for 0.064% [0.012, 0.136] of all TIC. Each causal contribution individually has an identification range from zero through the residual if those causes exhaust it. Independent-source and isotope evidence could narrow that range.

MLQ 28489 ran with two CPUs and completed at 19.39 scoped CPU-s and .744 GiB sampled peak anon, below the preliminary floor. The direct read reused cached truth fragments and formula support queries, with no new model scores or GPU work. [Physics analysis and all strata](../../data/tmp/ceiling_audit_20261128/physics.json) · [Per-scan tape](../../data/tmp/ceiling_audit_20261128/physics-scans.parquet)

Only 961 of 57,682 W1 query–rival pairs qualify, with at least one qualifying comparison on 166 queries. The test separates 876 of the qualified pairs. A third truth repeat trips the same separation rule on 257 of 838 placebo comparisons. On H1 and z_np, measured same-formula rivals exist but no pairs satisfy the independent-repeat conditions. The wider possible-overlap row marks every unqualified measured rival unresolved and so gives an upper endpoint for this assay's measured universe only. It cannot account for rivals with no measured spectra. MLQ 28513 scored 90,519 distinct scan pairs in 27.40 CPU-s with 1.12 GiB peak anon. Raw mmap access incurred cgroup page reclaim and 132 wall seconds on the admitted host. [Replicate receipt](../../data/tmp/ceiling_audit_20261128/identifiability.json) · [Pair and query support](../../data/tmp/ceiling_audit_20261128/identifiability_pairs.parquet)

Under the archived W1 C3 qualification, 233 queries have no scored truth or eligible verified C3 truth in the audited sets and another nine have a verified truth omitted at placement. Of the 390 queries with a truth ranked below another key, 24 have an observed separating rival, two have only observed overlapping rivals, eight have exclusively different-formula rivals above the truth, and 356 remain unresolved by the replicate assay. Removing the 21 parent-miss queries with an eligible exact-key C3 donor gives MRR@25 .70593 [.68542, .72692] on 1,692 queries, with 218 missing keys and 352 unresolved ranking losses. The H1 archived fixed-slate replay has 28 proposal misses, 63 unique first ranks and 63 outranked truths, of which one has only different-formula rivals ahead. Job 28490 reproduced .69929 W1 and .51246 H1 MRR@25, with approximately 5.7 combined scoped CPU-s (excludes imports and receipt writing) and a 1.4 GiB measured job anon peak. Historical C3 contributes 220/233 W1 missing keys, or 94.42% [91.18, 97.07]. The loss receipt includes composition by adduct, mass and class and incidence within each stratum. [Per-query loss decomposition and strata](../../data/tmp/ceiling_audit_20261128/loss-summary.json)

### Published-kernel H1 addendum registered before reading its answers

Reuse the existing Kaggle line's published active-v7 H1 replay (28494). Join physical owners and metric keys to the frozen H1 roster, test truth membership on the complete scored parent with the shared skeleton and metric-key stores, and classify the actual issued first-place and top-25 orders. When the truth is outside its issued list, use all issued keys as higher rivals for this readout. Predict the full shelf recovers some of the 28 fixed-K128 proposal misses and changes the winner on other queries because both shortlist and upstream scores were recomputed. The CPU floor is one parent relation pass, one exact key-support projection, and at most 3,850 issued-key lookups. Predict 5–40 CPU-s and .5–1.2 GiB anon, two CPUs, 3 GiB cap and no additional GPU work.

### Gen-v3 bridge addendum registered before graph reduction

The Gen-v3 merge exposes the actual alignment operator. Apply it with the truth formula to the first admitted donor on the existing signed graft tape. Compare its atom-slot upper triangle with the signed truth drawing under stable atomic-number ordering. Record explicit wrong donor bonds and the edit count after zero-filling masked pairs separately. The first excludes unassigned truth bonds. The second charges every missing truth bond as one edit. Predict far more zero-filled edits than explicit wrong bonds, and larger edit counts in z_np. NP500 and z_np have target geometry in the signed Kekulé graph store except for four z_np queries. W1 graft queries and those four may use the shared per-drawing graph store through the same Kekulé transform. The read uses each cached drawing and one upper triangle per query. Forecast 9–30 CPU-s (floor 3 CPU-s), .8–1.0 GiB peak anon, two CPUs and a 2.5 GiB cap. H1 has no admitted donor tape for this operation. No GPU or graph search.

### Addendum results

Gen-v3 transfers many wrong bonds in its released fixed atom ordering. The zero-filled distance counts 32.74 edits per W1 parent miss, 39.98 on NP500 and 40.45 on z_np. NP500 has 499 of 500 admitted first-donor roles. W1 includes 439 and z_np includes 204. Neither count minimizes over element-preserving atom permutations. The masked representation leaves most possible pairs unassigned, and Gen-v3 can replace every retained bond. There is no equivalent H1 donor basis. MLQ 28544 peaked at .66 GiB anon and spent .86 scoped CPU-s after imports, with about seven seconds over the whole lease. [Bridge measurement](../../data/tmp/ceiling_audit_20261128/bridge.json) · [Released alignment](2026-11-27_specworld_gen-v3.md)

The Kaggle line stopped 28494 during legacy graph preparation, before it wrote full active-v7 H1 answers. Its follow-up freezes the prior candidate parent. The tabulated H1 losses therefore use the reproduced K128 export verification, with the exact per-query acquisition bypass. W1 likewise has only the OOF ranker archive and the C3 qualification on its older 2q parent. With the available tapes, neither panel supplies a full deployed-pipeline decomposition. H2 stayed sealed.
