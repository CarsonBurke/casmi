---
date: 2026-11-20
line: legacy
arm: de-novo-and-spectral-literature-challenges-on-real-proposals
status: legacy
result: 683 catalogue-absent queries: top-10 fused catalogue medoid .214 mean Morgan Tanimoto to truth, first fused .234; spectrum swap costs medoid .0163 (p=.00041); 92.6% of Enveda-180 raw peaks below 1% of base
topics: generation, c3-absent-truth, spectrum-density
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11958 at b2b89c7b
---
### De novo and spectral literature challenges on real proposals (2026-11-20, CPU)

On 683 verified catalogue-absent, known-formula queries the top-ten fused catalogue medoid scored .214 mean Morgan Tanimoto to truth. The first fused structure scored .234. On 39 targets from 18 exact-formula, acquisition- and candidate-matched cells, swapping in another molecule's spectrum cost the medoid .0163 (exact one-sided permutation p=.00041). On the ten NP examples the difference was .004. Where the best DB analogue was at least .6 (70 queries), the best F-selected analogue in 64 scored .698 against .712 available; choosing the medoid gave .354 versus .492 for the first fused structure. On the same up-to-ten guesses, unweighted soft fingerprint probabilities improve Brier loss (.0193 soft, .0328 medoid, .0318 first) while the first candidate leads forced-insertion Jaccard MRR (.103 first, .059 medoid, .049 soft). All three strict NP swap RR contrasts were zero on ten targets. These measurements precede encoder adaptation. [Three-way readout](data/tmp/toys_20261119/astra/challenge_sour/SOFT_RESULT.md) · [Targets, matched controls and subgroup sizes](data/tmp/toys_20261119/astra/challenge_sour/RESULT.md)

On 547 targets absent from the writer's saved clean-z outputs, pooling the writer's first 32 wrong graphs improved local bond F1 by .040 and RR against an inserted truth and at most 32 catalogue controls by .074. Nearest-isomer top-1 gained .015 with a formula-bootstrap interval spanning zero. Keeping the first guess fixed and swapping the other guesses under strict acquisition matching gave +.006 F1 (39 targets). For a new structure formed by splicing two single-bond cuts, the first guess supplied one parent for only 3 literal truth reconstructions, at most 6 allowing generous heavy-connectivity equivalents. Free choice of both parents among the first 32 gave 18–26. [Graph constraints, paired controls and constructive tests](data/tmp/toys_20261119/astra/challenge_consensus/FINDINGS.md)

In the visible Enveda-180 rehearsal, 92.6% of 400,707 raw positive peaks were below 1% of each base peak. The frozen NP-example proxy had 75.2% of retained peaks below 1%, representing 31.0% of square-root intensity averaged per scan. The hidden acquisition threshold remains unknown. C2-rank stage 1c's 65 NP truth drawings represent 32 queries. Equal query weighting gives a rival coverage advantage of .022 on NP and .011 after a one-neutral-loss extension. [Two-source peak floor check, paired reweighting and literature follow-up](data/tmp/toys_20261119/astra/challenge_blockers/REVIEW.md)

