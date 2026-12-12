---
date: 2026-12-12
line: discovery
arm: prospective-contrast
status: completed
result: "Visible 400. 0.94% binary ties carry 35.23% of post-path same-formula pair mass. Sixteen paired probes capture 95.34% of recoverable mass. One-sided null excess +.263 vs paired −.0055."
topics: architecture, inverse, eval-protocol
code: scripts/discovery/prospective_contrast.py, scripts/discovery/prospective_contrast_audit.py
scratch: data/tmp/discovery_prospective_contrast_20261212/
---

## 2026-12-12 · Which retained signatures matter?

Records search for active ions, candidate contrast, partition and submodular surfaced [peak-level contrastive forward](../ideas/peak-level-contrastive-forward.md), [withheld-ion](../ideas/withheld-ion.md) and [weak repeats](../ideas/recurring-weak-ions.md). None measured candidate-weighted partition refinement on the 39303 frozen visible inputs. Implement [measured contrasts](../ideas/measured-contrast-probes.md) after [39743](2026-12-12_discovery_prospective-observation-loss.md) found all 363,912 additional measurements refine only 8,378 of 2,912,962 same-formula pairs but 30.69% of initially tied ones.

Read only the same visible 400 public queries and their fixed 39303 deployment scores. No outcomes. The softmax of logits over the 128 displayed candidates is a weighting assumption. Use both pre-path and post-path at temperature 1, post-path divided by 2, and uniform. Price each unordered same-formula pair by p(i)p(j), total over all owners, and sensitivity restricted to the highest-ranked two or 25. Count signature collisions after 0, 24, 48, 72, 96 and all occurrences. Compute the centered binary-incidence Gram matrix on candidates weighted so that its trace equals the sum of these weighted pairwise squared distances. Estimate effective dimensionality, linear rank and the fraction of tail energy outside the span of the first 96. Neither rank nor binary agreement establishes correctness.

The real-only oracle greedily refines the previously tied candidate classes by each additional event's weighted new splits. Every positive split increases the class count by at least one. Thus number of accepted questions is bounded by the number of newly distinguishable classes, never more than K−1. Baselines use 39254 ordering of the first 1, 4, 8, 16, 32 or 96 extra occurrences. Use the same slot counts for paired selection. Physical slot ordinal breaks ties, never candidate index or label. Predict retained ties represent ≥1% same-formula pair mass after path ranking, complete measurements refine >10% of that mass, <16 chosen occurrences suffice to preserve every new binary distinction for ≥90% of owners, and ≥15% uniform centered tail variation lies outside the 96 prefix span.

## 2026-12-12 · Selection-induced null

Generate only new control events using +0.0112334 and −0.0112334 Da shifted mass and opposite measured loss. Retain carrier, isotope, peak power, scan and collision metadata exactly. Select only conditions where both shifts preserve positive mass and the original fragment restriction. Reuse the same fixed candidates and their existing scores. Compare the positive-shift view to negative-shift as matched controls. Select either by positive side alone or by the unordered pair. Estimate apparent enrichment by weighted same-formula pair differences relative to the other control. Require selected physical IDs invariant to per-occurrence swaps and signed differences alternating exactly under swaps. Exchangeability of natural marks and synthetic shadows conditional on the slate and base score is an assumption, not guaranteed by the construction. A second comparison of measured and +shift is descriptive only. Predict one-sided positive excess >.02 of pair mass per selected mark and <.02 absolute after symmetric selection at 16 marks.

CPUjob 3 CPUs 5 GiB 145s for two control event grids. 20–65 CPU-s .0181 CPU-h, 1.5 GiB anonymous/2.5 GiB mapped vs 14s floor from measured 39743. Retain binary incidence blocks of both controls, initial block as in 39743. Additional audit CPUjob 2 CPUs 4 GiB 105s, 8–48 CPU-s .0134 CPU-h, 1.1 GiB anonymous/2 GiB mapped vs ~4s imports + three small Gram matrices per query. Synthetic fixtures 2 CPUs 3 GiB 32s, .003 CPU-h/.7 GiB vs .3 CPU-s/.15 GiB imports. Zero GPU. Never tune or train on these measurements. No claim about labels, leaderboard or downstream score.

## 2026-12-12 · Rare ties account for large competitive exposure

39806 shifted the same 348,478 eligible occurrences in either direction while preserving every initial event mask and every ineligible mark. 39861 passed five selector, geometry and control fixtures. 39865 reproduced the 39743 census exactly. Every rank comparison uses the same 400 × 128 menu, unchanged formula assignments and ordered 96 measurements. Each entry below is the fraction of all same-formula pair mass still sharing an identical binary signature.

| Weights | First 24 | 48 | 72 | 96 | Complete | Split fraction of 96 ties |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 2.04% | 1.26% | 1.05% | 0.94% | 0.65% | 30.69% |
| Before 39151 | 23.01% | 19.18% | 17.07% | 16.07% | 9.93% | 38.22% |
| After 39151, T2 | 39.51% | 32.38% | 28.25% | 26.22% | 14.85% | 43.35% |
| After 39151, T1 | 50.24% | 42.89% | 37.38% | 35.23% | 21.57% | 38.78% |

Weighting matters. After 39151, top-one mass averaged .833 vs .678 before, effective slate size 1.83 vs 4.11, top-25 mass .996 vs .954. Among same-formula top-two pairs, the original 96 signatures agree on 101/380 after vs 87/386 before. Complete measurements separate 44/101 vs 34/87 of those, leaving 57 vs 53 alike. Top-two weighted ambiguity 47.03% after, top-25 35.79%. Sums of pair masses in the full post-path menu are 44.169 total, 15.560 tied, 6.033 newly separable. The top 25 carry 42.917 total and 15.359 tied. These are properties of the menu and weighting convention. Concentrated weights can reflect errors and correlated near-duplicates.

The centered linear rank rises from 77.66 to 100.09 uniformly and from 51.08 to 63.29 under T1 post weights, counting eigenvalues above 1e−10 times the maximum in each matrix. Effective rank rises 12.76 to 18.39 uniformly, 1.59 to 1.66 under T1. Only 4.86% uniform and 5.23% T1 tail variation lies outside the 96 column span, below the 15% forecast. Centering is within formula. An arbitrary projection in a small slate can overfit and may use ill-conditioned directions. This is no guarantee the deployed score reconstructs omitted measurements. Repeated evidence can increase confidence without creating a new linear direction.

## 2026-12-12 · Adaptive selection

The maximum number of marks needed to reproduce all new binary distinctions was 13. Fifty owners gain no distinctions at all. The real-side greedy policy is a look at separability before evaluation of reporting bias. The paired policy uses the unordered union of new splits from the original mark and its +11.2334 mDa counterpart, fills to budget by combined marginal contrast, breaks ties by physical address, and scores only the chosen original marks for this separability count. The common physical eligibility mask loses no attainable real split. Percentages below refer to the 6.033 units of newly separable T1 mass.

| Extra slots | Existing priority | Real-side only | Unordered pair | Pairs split by unordered selector |
|---|---:|---:|---:|---:|
| 1 | 0.37% | 94.21% | 78.88% | 2,527 |
| 4 | 6.32% | 99.998% | 91.96% | 6,057 |
| 8 | 7.73% | >99.999% | 93.94% | 7,249 |
| 16 | 9.61% | 100% | 95.34% | 7,398 |
| 32 | 11.79% | 100% | 96.06% | 7,503 |
| 96 | 35.24% | 100% | 98.17% | 7,774 |

At 16 slots, among the 366 owners with eligible marks, compare the fraction of same-formula pair mass distinguished per selected mark on one side and on the other. Owner-balanced means ± descriptive owner standard errors. A control pair has two shifted sides. Both signs can fall within the 20 mDa minimum matching tolerance, producing strong dependence between controls. Global and per-occurrence swaps preserved chosen order and inverted signed differences exactly. Orientation invariance does not ensure exchangeability.

| Measurement | Existing priority | Selected on first | Paired selection |
|---|---:|---:|---:|
| +shift minus −shift | −.01039 ± .00430 | +.26290 ± .01118 | −.00546 ± .00693 |
| Original minus +shift | +.01262 ± .00347 | +.15700 ± .00805 | −.00008 ± .00479 |

A one-sided selector rewards random matches strongly. Paired selection preserves most recoverable distinctions with little of this induced asymmetry. At this broad tolerance there is no corresponding clear positive excess in matched original observations at 16. Distinguishability does not by itself measure response reliability. Physical mass precision, correlation of repeats and the candidate's opportunity to produce matches must be accounted for before training or serving.

[Control receipt](../../data/tmp/discovery_prospective_contrast_20261212/controls/receipt.json) 47958d8aa352e9e4c8b4d33afce6f6eb44dd3431ffe0c05bc888250bb8ed5bea. 25.72 CPU-s, .88 GiB anonymous, 1.41 GiB RSS. [Read receipt](../../data/tmp/discovery_prospective_contrast_20261212/receipt.json) 70214976d4b56f69c855c077fae315874ff5fa622a22ce9edda8ad12188dc74b. 10.12 CPU-s, .69 GiB anonymous, 1.24 GiB RSS. 4.19 CPU-s analysis including .084 CPU-s for single-sided warm selection on 399 owners with precalculated masks and pairs. Retained 24,829,289 bytes with physical controls. No per-query values or choices exported from the audit.
