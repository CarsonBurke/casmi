---
date: 2026-12-11
line: discovery
arm: complement-learn
status: completed
result: Sampled compact RR .249→.691 reverses on 739 actual source-held searches, fixed 39→33, RR −.00782 [−.01580,−.00093]. Two new matched natural hits beyond mixed.
topics: generation, writer, c3-absent-truth, data-sources, retrieval-recall
scratch: data/tmp/discovery_complement_learn_20261211
---

## 2026-12-11 · Learn the fragment combination before expanding isomers

[Signed connector analysis](2026-12-11_discovery_complement.md) finds 15 additional attainable natural-absence answers beyond mixed chemistry. None survives matched-source top-25. Even with a perfect isomer intervention only three clear the current cutoff. [Site learning](2026-12-11_discovery_attachment-apply.md) found one slot of room among surviving same-parent variants. [Trainable parent pairs](2026-12-11_discovery_parent-rank.md) improved overall on a measured two-fragment grammar with projected training. Here learn separate compatibility for every generated end and connector, including distinguishing evidence from ions of the two external cuts, intermediate cuts and their complements. Keep the exact same signed matched and strict source removals. Apply equal 25-slot lists to the same observed inputs and visible-only intensity permutations. [Idea](../ideas/compositional-complement.md).

### Before counting fit examples

Only the 4,492 fit owners approved by the existing far-panel release. Find every training witness where the exact rooted generated terminal and oriented connector are present at two single bridges, retaining the opposite end atom. Use no historical query labels or off-projection training examples. Training features exclude owner, source, provenance, observed dictionary membership, support counts and donor analogs. At step zero count legal supervision before fixing fitting details. Expect ≥500 training owners with at least one legal connector and ≥150 after a typical source veto. Effective external reach remains the 37134 support, including unknowns. Predict at least two new correctly proposed natural absences beyond the mixed support and ≥5 more matched extended-only hits overall, with a positive intensity contrast. Changes to direct and extended ordering must be assessed separately.

Analytic work is cached graph access and graph certificate intersections at training double cuts. Floor 3 CPU-s, forecast 8–28 CPU-s and .8 GiB anonymous (~1.6 GiB RSS including memory maps), two CPUs in 4G via cpujob. Small synthetic tests ~5 CPU-s. Subsequent engineering and estimates depend on the witness count. No GPU, protected validation, external data or priors. The 739 panel has many earlier development reads. Repeated challenge results remain descriptive.

### 2026-12-11 · Supervision and fit protocol before optimization

37226 checked both orientations and excluded a heteroatom collision. 37228 froze 37ee084c269dfc0394250bdf487789cb1d6e471a1dea425fa0e24ee8f61c3b8c. 2,803 paths on 1,288 owners, 275 distinct primitives and 143 connectors. Of 4,492 owners, 4,488 had a compatible centroid. Distinct projected groups permit 458–1,266 positive owners in matched and 34–461 in strict before reserving every fifth for the compact control. Scope 3.19 CPU-s, process 4.37 CPU-s, .49 GiB anonymous and 1.62 GiB RSS.

Learn a correction before expanding isomers. Predict generated-terminal mass and role and exact oriented linker conditioned on retained-side attachment element. Each fit owner is an independent training unit, constructing alternatives solely from the fixed grammar and its own formula, precursor and spectra. Require residual formula valence plausibility and the attachment element. This makes the decoys deliberately harder on mass and avoids allowing a training owner as its own donor. At inference use the measured terminal mass and element and the observed spectrum only, exactly as 37073. No lookup of a query formula. Freeze the existing cosine, prior and isomer terms. Hold the direct arm unchanged. Fit chemistry-only and full models independently as regularized conditional softmax corrections to the baseline using generated class, connector identity, their chemistry descriptors, masses and, in full only, neutralized cleavage evidence on both arms, secondary losses, internal cuts and interactions. Include every positive and high-scoring alternatives plus a regular subsample of remaining alternatives with partition correction. Fixed coefficients and hard-negative protocol in the fit module before launch. No checkpoint, mask, score or feature chosen by controls or challenge results.

Reserve fit-owner ordinals congruent to 2 modulo 5, the existing compact controls. Fit on the remaining owners after each exact source veto. Evaluate candidate discrimination on the compact reserve as a conditional study only. Deploy with the two historical veto policies, paired visible permutations and identical 25 slots. Compare full vs fixed on standalone connector results as primary, full vs chemistry and intensity interaction as diagnostic. Preserve direct comparison by also evaluating a single common top-25.

Fit floor about 7 CPU-s for formula alternatives, 50 unique projected training masks and two gradient passes each, estimate 22–90 CPU-s. Minimum ~100 MiB for sampled matrices plus graph maps, forecast 1.1 GiB anonymous and 2.2 GiB mapped RSS, 4G 2 CPUs cap. Fresh inference must touch every 412.6M class row across all roles, baseline 175 CPU-s. Aim to fuse all features and chemistry controls into the first pass, avoid explicit dense matrices for deployment. Estimate 255–455 CPU-s, ~1.5 GiB anonymous. Grade 12–55 CPU-s. No GPU. Revise after compact fit measurements.

### 2026-12-11 · Fit lock

37267 passed four tests, including analytical vs numerical gradient, invariance to forbidden examples even after setting their spectra to NaN, valence and the sample correction. Keep every correct chemical class and at most 24 highest scoring alternatives plus 64 approximately mass-uniform remaining classes. Use their average sampling probability to weight the unseen partition. Optimize conditional cross-entropy with equal weight per target class, all optimizer tolerances fixed. Penalty precision 4 on 19 chemistry features and 24 optional ion and interaction features, precision 1 on generated mass groups, connector indicators and end families. Apply .8 times the learned logit as a residual. The baseline already includes ion evidence for chemistry-only. Compare learned corrections on identical input arms. Every deployment weight row sees only fit identities in its projected source veto, additionally excluding training-control ordinals. The separate compact holdout diagnostic compares the orders of the correct classes among sampled alternatives only. Its model never enters replay. 2 CPUs, 4G, 148s cap based on optimizer iteration uncertainty.

### 2026-12-11 · Signed fit and frozen replay

37273 froze 8f14b61fceb391ad29b951e94885fbdf6f8d12919fb3fb1f3b39e5161e2533f7. The compact fit had 1,698 conditioning groups, 45,595,737 compatible classes, 151,868 sampled. On 351 reserved sampled partitions median ranks were 25, 2 and 1 for the fixed, chemistry and full corrections. RR@25 .2493, .6051 and .6907 respectively. These are formula-conditioned hard samples, with far fewer alternatives than the issuing policy. They establish training discrimination only. Process 70.74 CPU-s, 1.64 GiB RSS, scope 69.10 CPU-s and .67 GiB anonymous. 37304 passed five tests including exact baseline energy, grouped support and a controlled score shift. Keep every learned coefficient unchanged.

Issue all 57 projected masks through the two-arm controller. Require projected dictionary, donor spectrum bank, fixed scores, direct, extended and pooled orders and class counts to agree with 37073. Estimate 275–475 CPU-s for all 412,592,846 class contributions and three simultaneous orders, ~1.6 GiB anonymous. Analytic comparison floor the previous 175 CPU-s plus 26 billion multiply-adds in two small heads. 4G cap 2 CPUs and 354s wall allowance. Preserve all 739 inputs. No extra labels for ambiguous or unsupported owners.

### 2026-12-11 · Sealed challenge responses

37330 locked 90ab3b15d82b0ab5fcbbd97408b2ef9e6379eae2ba6333e2dcdd62ad53897b5e. Four full listings reproduced the direct and fixed connector outputs and energies exactly and every projected input matched. 358.86 CPU-s, .96 GiB runner RSS, 1.13 GiB scope anonymous, 1.29 GiB with pages. A future identical issuer can declare 2G. 37365 passed 20 tests covering both stages including paid duplicate positions and rejection of off-list products. Grade each distinct owner and spelling once across seven paid views per arm. Compare to 37134 grade for all replayed lists. Require all scores covered by the respective graph closure. Report matched and strict separately with 4,096 connected-family paired bootstraps and the interaction between adding corrections and the intensity permutation. No inference-time threshold fit. Predicted 18–58 CPU-s, floor ~9 CPU-s for 173-union coverage and connector witness checks, ~1.2 GiB anonymous and up to 2.3 GiB mapped RSS. Use 4G 2 CPUs and 105s for the key store.

### 2026-12-11 · Primary outcome

37385 sealed 946423a44b19e0468d3608b631a83b511bd2782ae4aa7610fc0d93de334bf942. All projected weights matched their signed source masks. Every replayed baseline score and hit count matched the independent judge. No proposal hit outside its canonical support. 30.72 CPU-s, 1.45 GiB anonymous, 1.63 GiB process RSS. “Chemistry” fits additional chemical features on the previous score, which already incorporates spectral evidence. “Full” learns chemistry and ion corrections. Both operate before generating isomers. “Pooled” combines full and the unchanged mixed list, sharing 25 slots. Counts include unsupported queries.

| Veto | Group | Available | Fixed | Chemistry | Full | Intensity control | Full RR@25 | Pooled |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched | All 739 | 118 | 39 | 25 | 33 | 22 | .00930 | 53 |
| Matched | Absent 159 | 45 | 10 | 2 | 5 | 2 | .00259 | 21 |
| Matched | Hidden 324 | 44 | 17 | 14 | 19 | 13 | .01615 | 19 |
| Matched | Controls 256 | 29 | 12 | 9 | 9 | 7 | .00480 | 13 |
| Strict | All 739 | 115 | 46 | 30 | 35 | 23 | .01176 | 58 |
| Strict | Absent 159 | 45 | 15 | 6 | 8 | 2 | .01140 | 23 |
| Strict | Hidden 324 | 43 | 17 | 17 | 19 | 17 | .01700 | 22 |
| Strict | Controls 256 | 27 | 14 | 7 | 8 | 4 | .00536 | 13 |

The matched primary full-vs-fixed RR delta is −.00782 [−.01580,−.00093], strict −.00896 [−.01661,−.00243]. Matched full adds 13 logged hits and loses 19. The five matched natural hits are disjoint from the previous ten. Two lie outside all mixed routes and one outside the entire earlier 173-key closure. This meets the novelty prediction. The net prediction failed. Matched full vs chemistry +.00439 [−.00052,.00960], vs its own shuffle +.00425 [−.00102,.00951], intensity interaction −.00022 [−.00838,.00749]. Corresponding pooled-vs-fixed-pooled RR −.00554 [−.01126,−.00063]. Replacing the fixed score is unsupported.

### 2026-12-11 · Independent held training contrast before inspection

The compact-control evaluation changes both the number and type of alternatives. Separate these effects using the same held ordinals and weights, with no 739 spectra or answer reads. Take each reserved training owner and select a signed source projection that removes every source of that owner, maximizing permitted training contributors with deterministic order. Exclude unmatched masks explicitly. The reference inventory also excludes all reserved owners. Compare each exact positive generated-terminal and connector class against (i) the previous sample, (ii) every compatible synthetic formula alternative, (iii) measured-support classes of the same retained attachment element and full exact mass, (iv) all observed-mass admissible retained classes, then (v) the latter with donor priors and analogs. Require at least one true measured-end mass and attachment element for common support. Report conditional optimistic rank of the best such class, including ties and measuring classes before isomer expansion. Predict the full scorer improves the sampled and exhaustive synthetic alternatives but loses on measured-bank classes. No calibration, feature changes, ranker retraining or new issuance. Reconstruct per-owner reference support via signed projections. Analytical floor ~5 CPU-s for a few million computed classes and sparse projected bank I/O, estimate 11–46 CPU-s, 1.3 GiB anonymous and 2 GiB RSS. Use 4G 2 CPUs and 78s cap.

### 2026-12-11 · Compact transfer read

37430 locked 2b0a34ba7f8aee9433a3cc869f07cca35ff1fb2d79d6df57fb43e5c5c1043fd7. All 263 reserved training owners with connector labels had a viable source-excluding mask. 182 supplied at least one retained reference with the right exact mass and attachment atom. Use the common 236/351 conditional partitions. The masked full fit improves class-level RR on measured classes after including donor evidence. The measured-negative prediction failed on that comparison. Class support needs no exact donor isomer match. 48.16 scope CPU-s, 49.33 process CPU-s, .76 GiB anonymous and 1.19 GiB RSS.

| Alternatives | Median classes | Median fixed / chemistry / full rank | Fixed / chemistry / full RR@25 |
| --- | ---: | ---: | ---: |
| Training sample | 89 | 25 / 2 / 2 | .266 / .525 / .589 |
| Exhaustive training formula | 20,217 | 59.5 / 9 / 5 | .258 / .304 / .390 |
| Measured exact mass, same atom | 8,748 | 32.5 / 5 / 3.5 | .280 / .378 / .453 |
| Measured precursor window | 82,059.5 | 170.5 / 21 / 13.5 | .226 / .176 / .204 |
| With donor evidence | 82,059.5 | 164.5 / 17 / 9 | .161 / .222 / .248 |

### 2026-12-11 · Post-lock comparison to the released challenge

Replay the observed matched eligible class scores without changes. On each measured challenge owner with at least one exact compatible inserted product, recover its best matching class before choosing isomers. Compare the class hit count, actual best correct isomer's energy and the actual paid list at the same score. Count distinct contributing classes among the first 25 product graphs. Separately check training-style mass-class targets on the 739, conditioned on their matching attachment atom, to distinguish a shift in the underlying population from a failure to score the actual product. Count no-answer cases. Prediction is a positive median class change for the broad targets and reduced distinct-class counts after expansion. Run the control on the same fixed model, retaining no row data. Estimated 27–72 CPU-s including canonical route reconstruction, lower bound 12 CPU-s from 37185. 1.3 GiB anonymous, 2 GiB mapped RSS, 4G two CPUs via cpujob, 118s cap.

### 2026-12-11 · Label alignment and allocation

37448 stamped 32b06f2486235a96f59a6ac75cd51449f246c9e4d126d5cc1f2118047bf8c99c. On the same matched 739 spectra, the training criterion finds both terminal ends and an exact linker in 285 owners. 225 have at least one compatible measured mass and atom type. For the resulting 291 positive mass-class contrasts, the full learner improves median rank 89→21, hits 113→153 and class RR .146→.197. On the 118 owners actually reachable by an exact-key product the class result changes. Considering only classes containing a correct product gives 59→59 classes inside 25 and RR .229→.146. A class-level gain can come from predicting an observed mass and atom type with no path to the correct answer.

Among those 118 owners the median number of distinct classes represented in a 25-product list shrinks 15→8. The number where any member of a correct class clears the list energy cutoff drops 57→43, then the correct isomer clears in 39→34 and the paid results are 39→33. One boundary tie does not survive. On the 45 natural absences in this closure, class hits 21→16, any member above cutoff 19→11, exact member 10→6 and paid 10→5. Class allocation and target misalignment both matter. The two target comparisons condition on different subsets. Neither establishes a causal decomposition of the RR drop. Runtime 48.34 scope CPU-s, 49.59 process CPU-s, .79 GiB anonymous and 1.40 GiB RSS.

Reproduction order is [fit witnesses](../../scripts/discovery/complement_learn_witness.py), [model fit](../../scripts/discovery/complement_learn_fit.py), [paired issuance](../../scripts/discovery/complement_learn_run.py), [canonical judge](../../scripts/discovery/complement_learn_judge.py), [compact transfer](../../scripts/discovery/complement_learn_transfer.py) and [decision scope](../../scripts/discovery/complement_learn_scope.py). Inputs are the signed 37073 chemistry release, 4,492 eligible owners and predeclared source masks. Use fresh output roots and update run-dependent signatures between steps. Retain 12,902,049 bytes of supervision, weights, four lists and aggregate evaluations in `data/tmp/discovery_complement_learn_20261211/`.
