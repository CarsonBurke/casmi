---
date: 2026-12-12
line: discovery
arm: observed-anatomy
status: completed
result: "Offered Enveda NP vs Enveda-180 within-formula RR .119 vs .645 (38 vs 670). Empirical isomer centering reduces NP atom-pair slope 355→21. Half-scale fingerprint gain −122 nats [−182,−62] NP vs +97 [89,105] Enveda-180."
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

### 2026-12-12 · Combined interventions and graph follow-up

38870 [conditional read](../../data/tmp/discovery_observed_anatomy_20261212/scan/scores/receipt.json) reproduced all 7,036,103 original slots to maximum absolute error .00001717 on history and .00001907 on prospective. All leaders and owner reciprocal ranks exactly preserved. 3.545 and 6.067s measured GPU sweep time, 25.99 CPU-s, 3.07 GiB process RSS, 1.75 GiB sampled anonymous and 4.32 GiB device reserved. 38880 passed ten fixtures. 38887 checked 387,606 graph descriptors at 6.09 CPU-s, 1.69 GiB process RSS and .58 GiB sampled anonymous. 38890 [complete graph and intervention table](../../data/tmp/discovery_observed_anatomy_20261212/assay/receipt.json) read 577 and 1,212 distinct inventories (6.09M representatives), 7.28 CPU-s, 1.68 GiB process RSS and .57 GiB sampled anonymous. All elemental counts verified invariant within each inventory.

Offered prospective NP .11857 pooled vs .12470 masking <10 occurrence features, .12639 without mass, .14540 without context, .2050 selecting the best measured scan with hindsight. Matched acquisition [M+H]+ 40 eV alone .111 NP vs .587 Enveda-180, n=17/616. The neutral-removal prediction was wrong, .6446 to .6467 on Enveda-180. Revealing the exact aromatic and ring-participant atom counts gives .3663 NP and .7873 Enveda-180. Compare against exact random filtering to the same population sizes, as well as binary aromaticity alone. Test whether a smaller rival list explains the apparent structural gain. Report chemical coverage of the 70,902 fitted literals using the authenticated corpus indices and existing graph cache and account for the two alternate drawings in a separate sensitivity. A matched support audit will use max 3× pool size, .12 nearest isomer and five heavy atoms difference, then within .1 FIT similarity, sulfur/halogen presence, nitrogen presence, ±2 oxygen atoms, ±.2 fraction aromatic. Use a stricter shared-protocol comparison limited to measured [M+H]+ 40 eV in both groups. Report the number unmatched. This matching design is descriptive, chosen after the first aggregate reads. CPU via cpujob 2 CPUs 5 GiB, 49s, forecast 6–25 CPU-s (.007 CPU-h), 2.9 GiB RSS and 1.4 GiB anonymous vs .6 GiB imported baseline, .3 GiB random atom pages, ~1.5s hashing and table construction. Separate family bootstrap report as previously budgeted.

### 2026-12-12 · Simultaneous controls and support

38912 passed 11 focused fixtures. 38916 measured [all 70,902 fitted literals](../../data/tmp/discovery_observed_anatomy_20261212/support.json). 70,576 nitrogen-bearing (99.54%), 69,144 aromatic (97.52%), 38,572 with sulfur or a halogen (54.40%). Only 326 have no nitrogen. Of those, 175 have ≥4 oxygen atoms. 5.77 CPU-s, 3.52 GiB RSS, .66 GiB sampled anonymous. [38919](../../data/tmp/discovery_observed_anatomy_20261212/report.json) with simultaneous 95% intervals across eleven paired effects per population, 8,192 family draws. 4.28 CPU-s, .95 GiB process RSS and .49 GiB anonymous.

| Offered | N present | Aromatic | S or halogen | ≥4 O | RR without S and halogens | RR if no N | RR if N present |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Enveda NP 38 | 25 | 28 | 7 | 23 | .085 | .024 | .168 |
| Enveda-180 670 | 670 | 649 | 317 | 70 | .594 | — | .645 |
| Historical NP250 99 | 56 | 71 | 12 | 66 | .086 | .049 | .127 |
| Historical C2 NP 375 | 190 | 224 | 47 | 285 | .088 | .068 | .150 |

On prospective NP, excluding the one alternate drawing above .65 FIT similarity gives .122 vs .119 pooled. The same check on Enveda-180 gives .644. On retained NP, masking rare coordinates changes +.0062 [−.0138,+.0261], allowing retrospective best scan changes +.0864 [+.0038,+.1691], five newly paid and no losses. Selecting on the answer is optimistic. Historical NP gives only +.0115 [+.0011,+.0218] with best scan, selecting seven newly paid owners and losing two. Full pooled and single scans carry partly different information. Observing only the first shared 40 eV acquisition and excluding sulfur and halogen gives .122 for 13 NP vs .530 for 320 controls.

The 38919 comparison revises the interpretation of the apparent ring opportunity. Even though a perfect aromatic and ring atom count filter brings NP to .366, knowing only whether the answer is aromatic gives .146 vs .146 at exactly as many randomly kept rivals. Exact counts give **less** than retaining the same number of random rivals while preserving truth (.366 vs .486, Δ−.119 [−.284,+.045]). Historical NP .273 vs .357 [−.155,−.012] for the difference. Candidate size is a powerful part of the optimistic filter and the matching rivals it leaves are particularly hard. This does not test a trainable topology predictor.

Matching prospective NP to Enveda-180 on inventory size, best rival Morgan and atom count leaves 26 supported NP cases, .129 vs .674. Adding FIT proximity leaves 14 (.191 vs .586). Adding chemistry leaves seven (.226 vs .641), and only three with the fixed shared acquisition. Same protocol plus inventory criteria supports 13 cases, .071 vs .575. Historical analogues give 61 at .090 vs .555, 31 at .151 vs .514, 21 at .154 vs .566, and six cases with all constraints. Interpret descriptively. The observed support lacks a clean counterfactual for most targets. Matching cannot identify what fraction of the loss is caused by chemistry, the exact acquisition process, or a source-specific selection artifact. Exposed historical and prospective estimates may overlap.

### 2026-12-12 · Explicit head and actual drawing contrasts

Search for fingerprint normalization found [challenge-live](2026-12-12_discovery_challenge-live.md), a matched likelihood control on retained proposals where removing normalization had little impact. Inspect the actual single-model odds on all offered targets and same-formula winners in the two newly measured populations. Include up to eight evenly spaced inventory rivals per target in pseudo-random physical order independently of learned score. Never infer predictive value from the signs of margins against a winner selected by these margins. Use both signed real score channels, exact 9,216-bit physical packs and the stored prior. Quantify true-drawing predicted bit load, likelihood improvement over the prior and recall at the target bit count. For pairs assess evidence on target-only vs rival-only bits using the exact normalized margin and a counterfactual without the structure-length term. Count sign reversals and attribution by channel. This is a forensic read at fixed weights with answer-aware comparisons, no model selection, grade or submission. Predict NP recall of active bits <.35 and ≥.12 behind Enveda-180, and removal of candidate-length normalization recovers <10% of the observed native winner losses. The preexisting source comparison can fail to generalize.

CPU via cpujob 2 CPUs 5 GiB, 39s profile on disjoint actual 64-owner slices then 67s for all. Expect 7–19 and 15–47 CPU-s, .005 and .013 CPU-h, 2.5/3.4 GiB process RSS and 1.4/1.9 GiB anonymous. Floor ~.6 GiB imports, .4 GiB mapped weights, 2s verification, 1.9k × 65,536 × 1,024 × 2 ≈255 GFLOP, ≤2,370 compressed blocks with two workers, ~8s decode at .8µs per physical drawing. Measure before full. Small fixtures as above. No GPU.

### 2026-12-12 · Marginal fingerprint predictions underperform FIT frequencies on most natural products

38958 passed 12 unit tests. In 38960, 1,271 physical gathers across both projections took .55 and .44 s. Process cost 6.24 CPU-s, 1.52 GiB RSS and .71 GiB anonymous. 38962 read all 18,739 rows counting repeats, taking 3.55 and 6.06 s for gathers plus 1.05 and 2.74 s for computation, 27.48 CPU-s overall, 2.04 GiB RSS and 1.17 GiB anonymous. Reconstructed explicit scores and margins agree with the original projection within 3.58e−6. Receipt [head.json](../../data/tmp/discovery_observed_anatomy_20261212/head.json) SHA256 bc2505f86fd9a34e1d7404051f5cafea3b813482410d83350d93fd81916a0fad.

| Offered source | Active bits | Predicted count | Recall at active count | FIT prior recall | Mean gain over FIT prior, nats | Owners worse than prior | Explicit wins vs sampled rivals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Enveda NP | 387.9 | 411.7 | .410 | .378 | −188.2 | 30/38 | .645 |
| Enveda NP with N | 385.4 | 386.2 | .409 | .400 | −234.6 | 22/25 | .685 |
| Enveda-180 | 287.6 | 279.5 | .547 | .445 | +108.8 | 143/670 | .974 |
| Historical NP250 | 338.5 | 350.6 | .406 | .371 | −144.0 | 69/99 | .706 |
| Historical C2 NP | 397.5 | 411.6 | .394 | .368 | −177.3 | 282/375 | .631 |
| Historical C2 balance | 288.6 | 282.3 | .547 | .442 | +103.6 | 36/163 | .971 |

The absolute recall forecast was too low. The .137 recall gap and the small count-normalization effect followed the prediction. On Enveda NP, taking out length normalization reversed zero of the 37 explicit-component signs vs the actual wrong leaders. Five signs favored the truth either way. On C2 NP five reversals helped, seven hurt. These are pairwise signs, no list reordering. Mean explicit gap vs wrong NP leaders sums to −1.439, comprising −.209 Morgan2, −.206 Morgan3, −.816 atom pairs, −.208 torsions. Vs the 300 evenly spaced same-composition rivals the corresponding means are +.185, +.256, +.104, +.051. All averages weight owners equally. Leader selection uses the same score so these comparisons alone cannot isolate useful information. Marginal Bernoulli evidence allows a more direct test independent of rival choice. The gain here sums the log probabilities of active and inactive bits, as in the model's BCE. Correlated bits mean this sum cannot be interpreted as a calibrated molecular probability.

### 2026-12-12 · Distinguishing misplaced confidence from erroneous direction

Search for calibration, logit and residual found the uniform-bit dispersion decomposition in [challenge-live](2026-12-12_discovery_challenge-live.md) and prior geometric work on a different score, [calibration-geometry](2026-12-11_v34_calibration-geometry.md). Here fix the actual fitted Bernoulli prior b, p = sigmoid(b), and the network's residual x for each answered owner y. Consider the gain function G(t) in summed log likelihood from replacing b with b + t x. Its derivative at zero is d = x · (y − p). Its second derivative is −sum(x² q(1−q)) with q = sigmoid(b + t x). If d ≤ 0, no positive confidence correction can recover a gain on this owner. Otherwise some small positive t will help. The cost d − G(1) is the sum of KL(p || q), so the decomposition is exact. Evaluate only the original scale and fixed 1/2 and 1/4 controls. The production query normalizes the residual direction so this diagnostic does not change ranks.

As a second check, replace x by each different owner's x in the same source and compute the mean d by an exact sufficient statistic. This quantifies broad source drift separately from within-source alignment. Formula and scan effects may explain part of that alignment. Decompose per channel. No post hoc tuning, refit, new exposure, or submission. Expect ≥half the 30 NP likelihood losses to have d > 0 and the half scale to recover over 50 nats on average. Predict the matched direction exceeds the off-diagonal by at least 25 nats on NP, with at least a 2× larger difference on Enveda-180.

Use the same CPU path measured in 38960/38962, reading only targets once in unique physical order across both roles. The largest contraction is unchanged. One additional derivative and two extra likelihood reads over 17.5M values, about 280 MB of linear reads. Expect 10–29 CPU-s (.0081 CPU-h), process RSS 2.2 GiB, 1.3 GiB anonymous, two CPUs, cpujob 5G cap 49s. Floor .6 GiB imports, .4 GiB weights, one 255 GFLOP projection, 1,895 or fewer compressed blocks, target-only gather with two workers, 2s verification. Tiny fixtures at the previous test budget, no GPU.

### 2026-12-12 · Most novel structures retain a positive direction of evidence

39015 passed all 13 tests. 39016 gathered all 1,895 answered targets in 6.89 s and finished at 22.37 CPU-s, peak process RSS 1.90 GiB and anonymous 1.12 GiB. Reproduced all counts of likelihood losses and all mean gains to .001 nats. [direction.json](../../data/tmp/discovery_observed_anatomy_20261212/direction.json) SHA256 3304ea0ed7d4f1ea548c01080f61c4f5058be4d323fb7786fc870e49176b21d1.

| Offered | d | Different owner, same source | Cost d−G(1) | G(1) | G(1/2) | G(1/4) | d ≤ 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Enveda NP | 505 | −13 | 693 | −188 | 62 | 74 | 1/38 |
| Enveda-180 | 640 | 18 | 531 | 109 | 152 | 110 | 5/670 |
| Historical NP250 | 526 | 26 | 670 | −144 | 68 | 76 | 5/99 |
| Historical C2 NP | 501 | 82 | 678 | −177 | 68 | 76 | 31/375 |
| Historical C2 balance | 642 | 4 | 538 | 104 | 153 | 111 | 1/163 |

29/30 of the prospective NP likelihood losses have a positive derivative. Half strength recovers +250 nats [177,324], leaving +62 [8,116] vs prior. On historical C2 NP, +246 [210,281] leaves +68 [37,99]. Each interval is a simultaneous 95% family bootstrap band across six prespecified or derived means within its source using 8,192 draws. The expectation of a 2× difference in matched vs off-diagonal signal was too large. It was 621 vs 518, largely because atom pairs carry particularly strong signal on NP. On NP the per-channel gains at half strength are −2.6 Morgan2, −4.5 Morgan3, +72.3 atom pairs, −3.2 torsions. On Enveda-180 they are +29.8, +38.1, +63.1, +21.1. Historical C2 NP gives −5.8, −10.0, +86.6, −2.5. This indicates a combination of excess confidence and difficulty predicting local structure. This scalar cannot repair retrieval because the explicit component normalizes x before scoring.

### 2026-12-12 · Condition on the actual composition to separate global from local alignment

Search for formula-conditioned bit prior found the learned [SpecWorld formula prior](2026-11-27_specworld_substructure-v1.md) on a different universe. No census found for the newly issued composition inventories. Aggregate exact bit frequencies p_f over each visible candidate inventory. The target is present by definition and counted exactly like any candidate. Repeat the derivative and likelihood comparison using p_f instead of the unconditional FIT prior. Zero and one frequency bits have exactly zero information and cost. d_f = x · (y − p_f) equals the average unnormalized evidence margin against all candidates in the same formula. It includes catalogue frequency effects, so a positive value is insufficient to establish causation by observed peaks. Compare against the different-owner control within each source on these same residuals. Also measure the gain from p_f itself over FIT frequencies before applying any spectrum. No grades or fitted weights. Predict that at least two-thirds of the +355 atom-pair slope on Enveda NP disappears, its half-scale gain falls below +15 nats, and the sum of local channel slopes on Enveda-180 exceeds twice the corresponding NP mean.

Operate entirely on the previous two signed answer-side inventories. Read the union of compressed blocks once for both roles, accumulate per physical group before expanding to owners. The sparse representation permits counting set bits directly. Profile an interleaved physical sample with actual reads before measuring all 6,093,880 distinct in-role rows from at most 2,370 blocks. CPU job three cores, 5G, 47 s profile and 73 s full cap. Expect 7–22 and 19–49 CPU-s, .0062 and .0137 CPU-h, 2.0 and 2.6 GiB RSS and 1.3/1.7 GiB anonymous. Floor .6 GiB imports, .4 GiB mapped weight restore, 255 GFLOP projection and all source block reads as in 39016, about 7 GB uncompressed candidate rows and 2 billion present-bit increments if sparse. No bit cache or GPU. Same fixture budget as above.

### 2026-12-12 · Real profile and correction to physical traversal

39046 passed 14 tests. 39047 read 556,883 candidates spanning every twelfth physical block of the union and verified all 9,216 aggregate columns of the first block against literal unpacking. It spent 5.68 s on the warm count path alone, 6.81 s gathering, 14.98 CPU-s, 1.90 GiB RSS, 1.11 GiB anonymous. The warm path extrapolates to 62 s before dispatch and scoring overhead. The block loop passed two 64-bit integer bounds to searchsorted on arrays of 1.58M and 4.51M 32-bit indices each time, potentially promoting the entire vector. Replace repeated searches with one batched int32 lookup per role, maintaining exactly the same boundaries. Repeat the profile on the same rows within the original profile cap. Expect under 2 s for warm counting. Keep full read blocked on observed cost.

### 2026-12-12 · Batched bounds confirmed

39062 rechecked exactly the same 556,883 positions and first literal block. Warm counting .586 s vs 5.677 s (9.70×), overall gather 1.087 vs 6.807 s including first-call compilation differences and disk state. 9.99 CPU-s, 1.83 GiB RSS, .99 GiB anonymous. Tighten full cap to 47s and 3G for the frequency table and additional computations. Expect 25–42 CPU-s, 1.4 GiB anonymous and 2.4 GiB RSS.

### 2026-12-12 · Same-composition centering removes nearly all NP atom-pair alignment

39067 passed 15 fixtures. 39071 read exactly 2,178 union blocks and all 6,093,880 in-role physical rows, one split per frozen inventory. The scan took 8.22 s including 5.11 s of warm counting. Job total 28.40 CPU-s, peak 1.89 GiB process RSS and 1.18 GiB anonymous. [formula.json](../../data/tmp/discovery_observed_anatomy_20261212/formula.json) SHA256 4f032492416ae7475f0842e3d76e3a43abca0a182e53e3d13255a177b4b6ca8d. Full cited audit tree 114,998,384 bytes. Scripts observed_anatomy, observed_anatomy_fit, observed_anatomy_scan, observed_anatomy_assay, observed_anatomy_report, observed_anatomy_head, observed_anatomy_direction and observed_anatomy_formula under scripts/discovery. Answer-side diagnosis only.

| Offered population | d_f | Different spectra | d_f ≤ 0 | Atom-pair d_f | Local d_f | G_f(1/2) | G_f(1/4) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Enveda NP | 79.8 | −19.0 | 11/38 | 20.7 | 59.2 | −122 | −24 |
| Enveda-180 | 459.4 | 16.6 | 11/670 | 161.5 | 297.9 | 97 | 77 |
| Historical NP250 | 93.2 | −9.5 | 30/99 | — | — | −99 | −17 |
| Historical C2 NP | 65.1 | −2.8 | 119/375 | 29.5 | 35.6 | −108 | −22 |
| Historical C2 balance | 444.2 | 6.7 | 2/163 | 157.3 | 286.9 | 88 | 72 |

Local means both Morgan channels plus torsions. Atom-pair slope declined from 354.7 to 20.7 on Enveda NP (94%), and its half-scale gain went from +72 to −80. Half-scale gain over all bits was −122 [−182,−62] on NP and +97 [89,105] in Enveda-180. Corresponding C2 NP and balance were −108 [−126,−89] and +88 [68,108]. Intervals are family bootstrap simultaneous 95% across the five means within the given source. The different spectra column shuffles the residual against all other targets in its own source, now subtracting each target's actual composition frequencies.

Counting each identity once gives a strong baseline for marginal bit prediction. Its improvement over FIT frequencies was +566 nats on NP and +72 in Enveda-180, with different inventory sizes and structure selection processes. Truly constant coordinates score perfectly for every admitted candidate. On 11/38 NP owners the raw explicit target score is at or below the mean among alternatives. Both prospective comparisons have no singleton group. Four C2 NP singleton groups contribute d_f = 0. Normalization, the learned channel and decision priors can still rescue a ranking. The diagnostic therefore measures a training discrepancy, without identifying the causal effect of a new objective or a board gain. The older model learned useful broad chemistry, but that evidence loses much of its alignment once rival formulas match. Test learning against these variable candidate coordinates on unexposed training roles, retaining a genuine full-sweep retrieval comparison.
