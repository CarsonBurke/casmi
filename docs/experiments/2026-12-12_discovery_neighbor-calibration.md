---
date: 2026-12-12
line: discovery
arm: neighbor-calibration
status: completed
result: 41865 K2-calibrated analog Δ prospective +.00406 simultaneous [−.00034,+.00846], W1 −.00062 [−.00305,+.00181]. Distant W1 pair win .497±.013 SE, H1 .418±.029, NP500 .536±.014.
topics: analogs, library-matching, inverse, eval-protocol
code: scripts/discovery/neighbor_adaptation_calibration*.py
scratch: data/tmp/discovery_neighbor_adaptation_20261212/
---

## 2026-12-12 · Conditional odds of spectral and chemical agreement

Records find analog-geometry-kernel, neighbor-adaptation and mask-offset. [40943](2026-12-12_discovery_analog-geometry-kernel.md) Gram fit on eight neighbors left gains under reversed responses. [40980](2026-12-12_discovery_analog-direction.md) screened neighbor contributions barely improved. [41818](2026-12-12_discovery_neighbor-adaptation.md) and [41835](2026-12-12_discovery_neighbor-edits.md) stronger raw nearest-neighbor signal than corrections based on OOF failure. [Proposed idea](../ideas/neighbor-adaptation.md). Are broad spectral correlations uninformative in distant chemistry, or do they point actively away from the truth? Can fitted symmetric and assigned evidence transfer across differences in menu selection?

Build physical and structural agreements on all 54,319 training queries retaining the answer among the first 15 of 39785, exactly the intact DB targets used by 41832. For each of four FIT OOF folds retrieve 16 of 48 using 41804, restricting donors to 61,952 strictly training outside the entire receiving fold, with the same copy checks. Preserve exact-contact data for coverage diagnostics, exclude every such donor from scores. Reuse 41816 token and kernel computation. Include the 15 listed logits from both original OOF and stronger 41812/13 K2 intact mixed exposures. No extra labels, withdrawn or generated observations. Earlier stages can still share supervision between folds. Use same 4008 and five authorized exposed roles separately via 41804 on frozen 15-slot receiver positions, no reserved inputs or release. No receiver price selection. Estimate expected distant support from query-to-any-donor max Tanimoto among top 15 after exact suppression, bins <.25, [.25,.40), ≥.40. Forecast NP500 and H1 majority <.25, FIT-held majority ≥.25. Pricing procedure will be locked before learning.

First issue one signed training table from existing charge, graph and acquisition stores. Four CPUs 6 GiB 162s, .032 CPU-h and 3.8 GiB mapped RSS/2.2 anonymous. Lower bound from 41804 4.6 CPU-s per 3,880, scaled by .75 donor universe plus four posting builds. All needed 41816 graphs ≤820k ×100 tokens (~650MiB), final 54,319 ×16×15 similarities ~50 MiB, authenticated menu and model offsets. Use each distinct structure once. Profile first actual fold with its outputs retained. No GPU. Archive similarity and match features, bind labels and teacher prices separately. No promotion.

### 2026-12-12 · Physical training projections and pricing lock

[41846](../../data/tmp/discovery_neighbor_adaptation_20261212/calibration_data.json) b8c81335, 74.02 process CPU-s 2.90 GiB RSS/1.46 anonymous. All 54,319 training queries reached, 32 raw copies dropped. First 13,598 on 46,489 outside-fold donors took .65s index and 3.78s matching, remaining three 3.64–3.75s each plus index. Screen donor if any choice has identical rooted-environment sets. Max similarity after screening over all 15×16 partitions: 6,547 <.25, 18,773 [.25,.40), 28,999 ≥.40.

Fit additive listwise log odds, using only the original 15 intact candidates, each training query once. Fit three distance bins separately under fixed 41812/13 K2 logit offsets, primary joint. Covariates symmetric in assigned donor structure: mean and max typed Tanimoto, mean hinge at .2, angular variation and max-minus-middle soft average, plus mean and max interacting with mean and maximum spectral strength. Assignment covariates contrast a weighted vote with the uniform mean in the same bag, using direct and loss match, same carrier, inverse rank and soft peaks in affinity among others. Use both linear and thresholded structure similarity. All features centered on each slate. Divide by per-training-band RMS (lower bounded .001). L2 penalty 50 on summed conditional cross entropy. No fitted temperature or source-specific priors. Solve deterministic Newton with backtracking in FP64 BLAS. Reuse calibration under all new slate types.

Compare .25 anchored changes by 41692 with roles and matched W1 source comparisons from 41818. Graph uses separately fitted symmetric model, global pooled full K2, independent raw vote, uniform the symmetric component of joint, isolated pure assignment fit, blind full without logit offset. Extras weak OOF offset, reversed donor assignments within bag, negative joint, and reprice from one fitted coefficient on raw vote per stratum. For distant regimes read unanchored unweighted direct retained RR, pairwise half-tie sign, score differences, centered conditional log-loss relative to uniform, wins excluding ties, and whether negating direction helps. Fit may learn negative effects due to nomination and chemistry familiarity. Separate evidence of reversed slope from absence of consistent lift. Predict direct held ≥.62, prospective ≥.47, W1 ≥.31. Expect primary held +.015–.035, prospective +.002–.006, W1 ±.001. Distant H1 and NP500 likely weak or reversed even before incumbent. No deployment authorization.

CPU 4 threads 6 GiB 143s .039 CPU-h and 3.8 GiB RSS/1.8 anonymous. Lower bound 41816 chemistry and receiver matching 10 CPU-s, five full equivalents of ~20–25 features, typical six Newton steps with two dense products ~40 GFLOP, centered table 160 MiB, score and Hessian scratch ~.4 GiB. Inspect iteration cost. One-file CPU fixtures 1 CPU 3 GiB 35s .002 CPU-h/.7 anonymous vs 41830 9s/.69. Grade 3 threads 6 GiB 85s .007 CPU-h and 2.8 GiB RSS/1.2 anonymous vs 41835 14.69 CPU-s 2.57 RSS/1.06 anonymous. Retain compact parameters, issued evidence and grade. No GPU or evaluation.

### 2026-12-12 · Calibration and transfer

41860 four fixtures passed, 9s and .58 GiB anonymous. [41862](../../data/tmp/discovery_neighbor_adaptation_20261212/calibration.json) 83c11782, 33.76 process CPU-s, 2.71 GiB RSS/1.06 anonymous. Pooled five Newton steps 1.09s. Three band joint fits four to five steps .08/.34/.58s. Training penalized log loss fell .6958→.6864, .7264→.6827, .9430→.8679. Scalar vote coefficients .438/.814/.420 in increasing chemistry order. The single B007 lint finding in the signed solver concerns the loop index used to report steps after termination.

[41865](../../data/tmp/discovery_neighbor_adaptation_20261212/calibration_grade.json) f98788a0, 16.49 process CPU-s, 2.41 GiB RSS/.96 anonymous. Verified raw vote against 41818 before interpreting. Held fixed additive .25 changes, normal ±1.96 family SE for the weak held reader, simultaneous family intervals by panel for the other incumbents. Direct columns use only retained answers and random tie ordering. Blind fit uses no reader offset. All exposed corrections derive from intact FIT training menus with upstream shared supervision possible. The two columns using K2 offsets report a conditional correction and its isolated ordering respectively.

| Role | Distant / full | K2 Δ [95%] | Direct K2 | Raw vote | Blind | Reversed assignment |
|---|---:|---:|---:|---:|---:|---:|
| FIT-held | 577/4008 | +.02882 [.02493,.03271] | .5954 | .6342 | .6791 | .2454 |
| History | 480/845 | −.00010 [−.00425,.00405] | .3502 | .3287 | .3521 | .2272 |
| W1 | 491/845 | −.00062 [−.00305,.00181] | .2518 | .3026 | .2830 | .1933 |
| Prospective | 550/1438 | +.00406 [−.00034,.00846] | .4779 | .4667 | .5072 | .2441 |
| H1 | 139/154 | +.00012 [−.00015,.00039] | .1847 | .2206 | .2114 | .1603 |
| NP500 | 406/500 | −.00150 [−.00471,.00171] | .2214 | .2069 | .2207 | .1954 |

Distant retained, max similarity <.25 among 15 choices ×16 donor truths after exact suppression. Win = owner mean fraction of wrong choices beaten plus half ties. Untied uses mean wins divided by mean untied mass after removing the half-tie contribution. Negative ranks by the opposite K2 residual. Slope is the infinitesimal log-likelihood gain at anchor, true residual minus incumbent-probability mean. Family SE descriptive. Random direct RR .2212.

| Role | n | Raw win | K2 win ± SE | Untied | Direct K2 | Negative | Slope ± SE |
|---|---:|---:|---:|---:|---:|---:|---:|
| FIT-held | 394 | .675 | .662±.017 | .662 | .3805 | .1676 | .1872±.0232 |
| History | 302 | .463 | .539±.017 | .542 | .2383 | .1871 | .0007±.0047 |
| W1 | 431 | .506 | .497±.013 | .497 | .1981 | .2004 | −.0006±.0032 |
| Prospective | 395 | .531 | .578±.015 | .579 | .2774 | .1816 | .0016±.0058 |
| H1 | 107 | .504 | .418±.029 | .414 | .1681 | .2493 | −.0101±.0050 |
| NP500 | 383 | .490 | .536±.014 | .538 | .2089 | .1788 | .0034±.0055 |

H1 distant reversal remains under reversed donor assignment (.410) and using the symmetric component (.417). A learned familiarity preference can systematically miss in this competition. W1 distant signs are consistent with attenuation. NP500 positive average discrimination coexists with poor top ordering. Prospective distant sign is positive but incumbent already captures nearly all detectable signal at the margin. In [.25,.40) and ≥.40, prospective slopes .0516±.0145 and .0896±.0181, W1 .0599±.0219 and .0962±.0232. W1 near raw vote RR .4813 vs calibrated .3155. On the same 496 historical owners and retained truths K2 vs raw win .636/.584 on old menus, .569/.603 W1, .565/.618 against W1 generated rivals. Slate selection and rival source can change the apparent utility of conditional calibration sharply.

Blind addition to the held reader +.05596 but −.00174 W1. The centered assignment-only control yielded prospective +.00480 simultaneous [.00046,.00914], W1 −.00138 [−.00406,.00131]. Multiplicity bounds within each panel leave selection across panels and experiments open. No universal reversal and no promotion.
