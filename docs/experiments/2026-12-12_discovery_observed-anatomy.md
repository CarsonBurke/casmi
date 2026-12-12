---
date: 2026-12-12
line: discovery
arm: observed-anatomy
status: running
result: unknown
topics: inverse, eval-protocol, retrieval-recall, dev-panels
code: scripts/discovery/observed_anatomy.py
scratch: data/tmp/discovery_observed_anatomy_20261212/
---

## 2026-12-12 · Why the same instrument can give radically different chemical accuracy

Records search for source collapse, acquisition mismatch, NP examples, natural incidence and same skeleton found [historical matching with only 15 pairs](2026-11-28_ideate-prior_selection-transfer.md), [poor absence transfer](2026-12-11_discovery_natural-incidence.md), the [measured role draw](2026-12-12_discovery_prospective-raw.md) and [38738/38739](2026-12-12_discovery_observed-issue.md). The latter found .07409 reciprocal rank on 38 prospective Enveda natural product examples despite 38/38 present, versus .61060 on Enveda-180 and .05578 on 99 historical NP cases. Restricting to known composition raised prospective NP only to .11857. What explains this concentration of error?

This is an answer-side audit on exposed owners. Freeze the exact two grading receipts and use the signed arrays without modifying a prediction. Never open the visible test or reserve for this audit. Report all owner counts separately from conditional reads on offered targets, never as leaderboard estimates. Include historical C2, NP250, and all four development sources, without presuming disjoint historical coverage or shared acquisition support. Treat chemistry and acquisition matching as descriptive because source selection can affect both.

1. Decompose the observed gap. Compare available isomers, true rank percentiles, pairwise error, and exact expected reciprocal rank on 25, 128 and 1,024 uniform competitors drawn without replacement from that very owner's formula. Compute with a hypergeometric distribution including true ordering and ties, truncating rival count only where fewer exist. Contrast the learned coordinates against the explicit fingerprint prediction on the same candidate positions. Count which arm each missed identity needed. Inspect instrument, supported scans, carriers, precursor overlap and fine fragment and neutral loss occupancy, including weight at learned bins absent or rare among the 70,902 FIT owners.
2. Check physical chemistry directly on issued formula and FIT supports. Quantify density of close Morgan analogs and Tanimoto to winners using the registered bit store. Condition on equal measured acquisition and chemical competition where supported. Test whether spectra have similar feature neighbors to the available chemical neighbors. Distinguish false leads unrecognizably different in chemistry from genuine close isomer confusion. A source classifier or a catalogue membership statistic alone is insufficient.
3. Use measured diagnostics to choose within-owner interventions that might isolate scan pooling or channel effects under the same weights. Register the comparison before running it. Every planned grade-side comparison, including a counterfactual with truth-directed access, is diagnostic only.

Prior predictions on offered cases. At fixed 128 uniform rivals the Enveda-180 minus NP gap remains above .20. NP first confusers have median Morgan similarity <.45 to the true target, with at least half lacking any competitive neighbor above .65 in their entire inventory. The median best FIT similarity is at least .04 lower for prospective NP. Rare or unseen input bins alone do not dominate. Both explicit and learned projections show the disparity. At most half the original raw RR gap can be closed by moving NP to the easier pool size and wider acquisition of similar Enveda-180 cases.

CPU first. Fixture admission 2 CPUs, 3 GiB, 31s, 2–5 CPU-s (.0014 CPU-h), .8 GiB process RSS vs .45 GiB imports. Project all signed axes once per role, owner diagnostics, acquisition and width controls, forecast 13–27 CPU-s (.0075 CPU-h), 3.4 GiB process RSS, 1.8 GiB anonymous per role vs .7 GiB imports and ~1.0/2.0 GB score hash plus literal key and skeleton lookup already costing 14–17 CPU-s per grade. Use cpujob 2 CPUs, 7 GiB and 57s per role. Count molecular address volume before costing a structural read. Zero GPU. Only small exposed summary tables persist for cross-role pairing.

### 2026-12-12 · The smaller inventories are harder

38792 passed six exact subset/tie fixtures. The available cases on [38794 history](../../data/tmp/discovery_observed_anatomy_20261212/history/summary.json) and [38795 prospective](../../data/tmp/discovery_observed_anatomy_20261212/prospective/summary.json) cover 1,587,089 and 5,449,014 within-formula slots respectively. The rank controls below apply only to offered answers. The loss column is the mean fraction of rivals scoring above the true representative with half credit for ties, zero for a singleton.

| Role | Offered | Median width | Native RR | Explicit RR | Learned RR | Uniform 128 rivals | Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Enveda NP | 38 | 542 | .119 | .041 | .184 | .301 | .210 |
| Enveda-180 | 670 | 4174.5 | .645 | .484 | .623 | .898 | .016 |
| GNPS | 347 | 749 | .269 | .192 | .237 | .457 | .129 |
| MassBank | 255 | 408 | .211 | .206 | .195 | .362 | .174 |
| Historical NP250 | 99 | 1001 | .093 | .080 | .109 | .234 | .196 |
| Historical Enveda-180 | 157 | 3858 | .613 | .471 | .593 | .868 | .010 |
| Historical C2 | 538 | 682 | .256 | .211 | .252 | .385 | .231 |
| C2 in NP DB | 375 | 270 | .109 | .105 | .112 | .188 | .323 |
| C2 outside NP DB | 163 | 3539 | .593 | .454 | .574 | .840 | .019 |

Median true-score distance in rival standard deviations is 1.33 vs 4.71 for prospective NP vs Enveda-180. Each has four median scans, median CE40, 608 vs 606 pooled tokens. Mean squared power on input bins seen on fewer than 10 FIT owners is 8.92% vs .073%, unseen 2.70% vs 0. Medians are .684% vs 0, a long tail. 17/38 NP scans have at least one [M+H]+ CE40 observation vs 616/670. The 35 eV variant appears in 11 NP cases and none of these 670. 38794/95 process CPU 15.58/15.66s, RSS 2.76/2.77 GiB, sampled anonymous 1.65/1.81 GiB. The latter had page-cache reclaim during large index verification, without anonymous pressure.

Test the chemistry and neighborhood hypotheses using all 7,036,103 positions intersecting these offers, integrating once per unique owner and separating margins against nearby and distant rivals. Check signed score coordinates with the observed bank, bind only consulted Morgan bytes from the [registered index](../data.md), and check a disjoint sample against the same authoritative bit representation in the physical bank. Never materialize a score matrix of all 70,902 FIT owners by query. Compare max Morgan and max cosine over L2-normalized fine fragment and loss spectra, plus the chemistry of the nearest spectral neighbor. A nearby spectrum with dissimilar chemistry is evidence of ambiguity in the retained coordinates. Forecast median FIT cosine NP at least .15 lower than Enveda-180 and positive winner-minus-answer FIT Tanimoto on errors.

CPU-only 2 CPUs, 5 GiB, 39s profile 96 queries covering every source and role, 64s projected full limit. Estimate 5–18 and 11–41 CPU-s (.005 and .011 CPU-h), 2.7 and 3.8 GiB mapped RSS, 1.3 and 1.7 GiB anonymous. Lower bound .6 GiB imports plus ~.5 GiB FIT CSR and inverted index, 2s authenticated reads and >1.8 GB consulted Morgan bytes. Full packed reference comparison visits ~69 GB of cache traffic before candidate deduplication, ~1.7s at 40 GB/s, plus inverted spectral overlaps. Fixtures as above. Keep CPU workers at grant.

38821 passed eight fixtures. 38822 found an ambiguous SciPy sparse length after the physical profile, corrected to shape[0]. 38828 used 44 distinct history owners and 48 prospective, with four overlapping historical cells rather than the predicted 96. Physical local comparisons .089/.199s after measured inputs, 158 query/winner structures × 70,902 Morgan neighbors .675s, 92 × 70,902 spectral neighbors .644s including Numba compilation. 10.94 CPU-s, 2.17 GiB RSS and 1.30 GiB sampled anonymous. Continue at previously estimated costs with full 1,895 supported offers.

The lead requested aromatic and sulfur/halogen support controls. Use [drawn graph](../data.md) atom feature 4 and group formula to describe all available true candidates, their native winners and composition rivals. Capture exact source overlap before claiming matching. For the 17 NP owner projections with at least one protonated precursor at CE40, compare the exact same protocol from the 616 corresponding Enveda-180 cases. Forecast residual gap >.20 even under matched polarity, adduct, energy and after restricting to no sulfur or halogen. Expect sparse overlap in aromaticity. Register an exact within-owner diagnostic projection before running it.

### 2026-12-12 · The wrong answer is often remote even when near rivals exist

38832 [physical and FIT support](../../data/tmp/discovery_observed_anatomy_20261212/fit/receipt.json) used 1,895 offered cases, 3,172 distinct target and top structures, all 70,902 reference owners and all declared within-formula slots. 18.27 CPU-s, 2.18 GiB peak RSS, 1.22 GiB sampled anonymous. Physical comparisons 2.22/3.89s per role, all nearest Morgan neighbors .545s and spectral neighbors 1.558s.

| Offered source | Median nearest isomer | Nearest isomer ≥.65 | Median wrong winner | Wrong winner ≥.5 | Median best FIT chemical | Median best FIT spectrum | Median chemical similarity of nearest spectrum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Enveda NP | .725 | 26/38 | .206 | 6/37 | .309 | .322 | .113 |
| Enveda-180 | .524 | 125/670 | .285 | 63/308 | .534 | .500 | .249 |
| GNPS | .639 | 169/347 | .190 | 38/294 | .400 | .344 | .146 |
| MassBank | .638 | 126/255 | .213 | 32/225 | .353 | .345 | .132 |
| Historical NP250 | .734 | 69/99 | .179 | 6/94 | .324 | .341 | .129 |
| Historical Enveda-180 | .592 | 54/157 | .307 | 20/80 | .534 | .508 | .235 |
| Historical C2 | .667 | 291/538 | .208 | 73/443 | .425 | .353 | .135 |

My prior about absence of close NP rivals failed. 21/37 wrong winners nevertheless have Tanimoto <.25, and the charged- and tautomer-sensitive physical representation may differ from the frame structure. Median wrong-winner minus true proximity to FIT was +.041 on NP. In the low FIT range (<.35), 23/38 NP owners but only 5/670 Enveda-180 controls, so direct matching requires reporting the discarded fraction. One NP and one Enveda-180 physical representative at ≥.65 triggered a custodian query for an explanation relative to the original structure guard. Removing bins alone remains uncertain. Even among owners whose measured input contains a protonated 40 eV scan, the original pooled within-formula RR is .101 on 17 NP vs .671 on 616 Enveda-180.

### 2026-12-12 · Prespecified within-owner acquisition controls

The following is an outcome-side diagnostic on already opened targets, restricted to each owner's actual offered identity group. No information may enter a serving model. Keep all 1,895 offered targets and hold their frozen physical pools fixed. Reproduce the issued Structure output from its single deployed weights. Compare separately the effect of removing never-observed bins in FIT, bins with fewer than ten occurrences, neutral mass, acquisition context, or all channels except the fine fragment and loss channels. Also remove only the fine channels. L2-normalize each retained input. If no tokens remain, give zero. Measure each actual individual acquisition under the same weights, the exact shared [M+H]+ single 40 eV scan where available, and the best outcome over scans (an optimistic answer-dependent diagnostic). Retain comparisons with every already-issued rival. The shared instrument and protocol do not guarantee equivalent samples.

Predictions on offered cases. Removing rare features improves prospective NP <.04, E180 <.01. Neutral removal hurts E180 by at least .02, with no guaranteed sign on NP. The best scan gap to pooled NP exceeds .02. One fixed 40 eV scan retains a ≥.20 source gap. Report overlap of paid hits and source and chemistry controls. A failure of single-scan or zeroing interventions concerns this fixed projection and this measurement process.

Approved GPU scope via mlq priority 2, 3 CPUs, 5 GiB host / 7 GiB device. Profile three windows of up to 131,072 rows per role, 39s limit, 9–18s predicted compared to 4s verification and runtime setup plus ~3s physical slices. At most ~7M structure projections total, same projection reused for every comparison, ~80–105M scores across all draws. Forecast 17–36 GPU-s full with a 67s shared-load cap, .018 CPU-h, 3.2 GiB host RSS / 2.0 GiB sampled anonymous, 4.8 GiB device reserved compared to .4 GB parameters and 1.2 GB resident scores plus tile buffers, ~7s projection and measured cold block traffic. Prepare role axes by cpujob 2 CPUs, 4 GiB and 37s, .004 CPU-h, 2.0 GiB process RSS / 1.3 GiB anonymous vs authenticated imports and role maps ~4s/1 GiB. Retain no duplicate graph or model asset. Aggregate on CPU under 2 CPUs / 4 GiB / 35s, .002 CPU-h, 1.3 GiB process RSS vs imports 2s/.6 GiB and projected orders. No extensive score tape persists from this diagnostic.

38860 passed nine fixtures. 38861 queried 1,579,039 / 4,514,841 unique physical structures in 730 / 1,640 compressed tiles, 5,493 / 16,971 interventions and scan queries and 15,392,497 / 65,510,507 comparisons. 7.60 CPU-s, 2.14 GiB RSS and 1.64 GiB sampled anonymous. [Projection receipt](../../data/tmp/discovery_observed_anatomy_20261212/scan/projection/receipt.json) SHA-256 `2b8a9d2a54bcb27ec243812c896b6af35d781444c0c1cceaba572c8b42088ef5`. 38864 actual GPU projection sampled 6.82–12.34ms per 8,192 candidates, 4.08 GiB device reserved, 7.92 CPU-s, 2.45 GiB RSS, 1.73 GiB sampled anonymous. Continue to full within the previous limits.

38850 independently resolved both ≥.65 catalogue-to-FIT contacts as alternate drawings. The NP corpus graph has Tanimoto .377049 and the Enveda-180 graph .644068 to those FIT identities. Receipt and family policy unchanged. Keep all original counts.

Use the registered [graph prefix](../data.md) in physical ID order for a target, same-formula winner and rival read. The 6.09M distinct rows imply approximately 1.5 GB of atom reads. Retrieve aromatic count and ring membership directly, report elemental overlaps and conditional score if an answer-side filter revealed aromatic atom count. The latter is an optimistic diagnostic unavailable to an actual issuer. Use the same signed score precision as the precommitted orders. CPU-only profile 64 owners per role, then full. 2 CPUs / 5 GiB, 29s profile, 57s full, estimates .002 / .005 CPU-h, 2.1/3.8 GiB process RSS, 1.1/1.5 GiB anonymous vs .6 GiB imports, partial raw score maps and one physical pass ~1.5 GB, disk lower bound near 1s. No graph recomputation.
