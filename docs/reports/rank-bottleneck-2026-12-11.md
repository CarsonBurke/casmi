# What is keeping the ranker below .90?

[Illustrated model guide](solution-2026-12-11.html) · [Try the ordering calculator](solution-2026-12-11.html#target) · [Inspect the matched ranker tests](solution-2026-12-11.html#tradeoff)

**The largest measured problem is choosing among different structures with the same formula.** In [37994](../experiments/2026-12-11_discovery_rank-objective-grade.md) this cost .14159 out of the .15376 lost to ordering. Supplying the right composition and removing every other one, with scores held fixed, would lift the score only from .78614 to .79830. That test uses the composition of the target drawing. Unknown compositions count as singletons, so this calculation can overstate how much formula filtering would buy.

These are repeated development measurements on 839 examples. They do not estimate the public score. The [Kaggle entry](../experiments/2026-12-11_kaggle_v13-no-fwd5.md) uses a different ranker.

## What Direct sees

Direct is an experimental sorting model. Candidate search and the molecular writer propose possible answers. Direct scores the merged list. A writer can create a structure, while Direct can only reorder structures it receives. The first appearance of the correct identity earns 1 divided by its position in the first 25. A missing answer earns zero. We grade expected credit for ties and audit the actual deterministic output order separately.

[Direct](../../scripts/discovery/choice_model.py) has 16 candidate features. Six encode search rank and gap, whether a writer uniquely proposed or also endorsed the answer, and two writer rank terms. The rest include inverse retrieval, embedding, predicted structural bits, agreement, search evidence, mass error and isotope evidence plus interactions. A missing search measurement becomes zero in relative coordinates, also the value of a channel leader. The nomination flags partly disambiguate these. The model does not see a proposed molecule's entire graph or the original scan.

The [29-feature comparison](../../scripts/discovery/common_choice.py) adds the writer's assessment under consistent structural spelling, two physical scores on every proposal, and contests between readings. We measured 34,615 structures across the original 845 queries before dropping six contacts in three families. The comparison uses 604 catalogue members and 235 masked queries across 578 families. Receiving libraries and their relatives are excluded from the final fit. Earlier models and research choices saw some of the evaluation population.

## Where the credit goes

The development mix gives 85% to members and 15% to masked queries. First compute each group's average, then combine them. Among 604 members, 569 answers are available. Among 235 masked cases, 218 are available.

| Same 839 queries, held by library | Weighted score or bound |
|---|---:|
| Direct | .781177 |
| Direct plus canonical writer likelihood | .785819 |
| Conditional, common physical evidence and rival contrasts | .786987 |
| Full, adds ion measurements and conditional rank weights | .786137 |
| Full with every wrong formula removed by the judge | .798303 |
| Best of 14 prior readers separately for each of two known roles | .803795 |
| Best of 14 separately for each of four known roles | .809316 |
| Best of 14 separately for each answer, chosen with labels | .835579 |
| Perfect order of every retained answer | .939894 |

The last four rows use information unavailable at inference. The [selection audit](../experiments/2026-12-11_discovery_rank-interaction-oracle.md) bounds choosing among those particular orders. A new model can generate a different order. Reaching .90 from Conditional needs .113013 points, **73.9% of its remaining ordering error**. Even the best per-answer choice leaves .104315 of recoverable order error. Missing proposals cost .060106. Under Full another .011635 is lost below rank 25 and .142121 inside the paid list.

C2 denotes catalogue answers without the matching reference evidence that defines C1. C2 alone accounts for .104889 of ordering loss and .047848 of absence loss, together 71% of Full's entire deficit to perfect credit.

## Which interventions changed the outcome?

| Measured change on fixed offers | Result and implication |
|---|---|
| Remove inherited nomination order, score gaps and their context terms | Member RR drops .19204 while masked RR rises .10687. Full has 458 member firsts versus 304 without ordering. A global reduction of trust in search is expensive. |
| Remove only the two unconditional source intercepts | Full minus unpriced +.00238, paired interval [−.00164,+.00633]. Other features still expose origin. |
| Add nine measurements of individual ions to context | −.00191, paired interval [−.00601,+.00276]. The recovered information may be irrelevant to identity or poorly exploited. |
| Change the loss to a reciprocal-rank surrogate on retained examples | +.00095 on the base features and +.00241 on Full. Both changes are negative on ordinary folds. Full writer-only RR rises .07556, shared natural-product RR falls .02931. |
| Add nonlinear interactions within each composition | −.00380 [−.01156,+.00395] simultaneous. Five net masked firsts gained, ten net C2 firsts lost. |

[Objective and representation checks](../experiments/2026-12-11_discovery_rank-objective-grade.md) · [Nonlinear controls](../experiments/2026-12-11_discovery_rank-interaction-grade.md) · [Source-price tests](../experiments/2026-12-11_discovery_common-choice-grade.md)

### What survives the scalar compression?

[37918](../experiments/2026-12-11_v35_common-forward.md) retains 11.3 million scan, candidate and peak observations. Even after nonlinear reconstruction from the two scalar likelihoods, [38007](../experiments/2026-12-11_discovery_rival-ions.md) measures 23–69% unexplained variance in selected ion contrasts. Shuffling competitor identity across ions, preserving all individual ion marginals, changes the strongest coherent same-formula challenge by 23%. Thus some physical information has been discarded. Its incremental predictive value is a different question, tested in the table above.

[Exact feasibility checks](../experiments/2026-12-11_discovery_rank-capacity.md) show that all 209 reachable wrong firsts can individually be repaired by some set of linear weights. A single shared weight vector cannot repair 96 of them individually while preserving the other 578 correct firsts. For 85 of the 96, the obstruction includes firsts from other libraries. Letting existing firsts change weakens this to a proven minimum of 14 errors across the entire population. These are feasibility bounds, not predictions of generalization.

### What is wrong with the objective?

For one true identity, maximizing expected reciprocal rank with a fixed list means sorting distinct identities by posterior probability. Exchanging any inverted pair increases expected score by the probability difference times the discount difference. A correct conditional likelihood can learn that order. It need not regress the reciprocal rank.

The deployed distribution, representation and fitting constraints matter. Our joint log loss equals a binary loss for whether the answer is available plus a conditional loss on the available identities when it is. Both tasks push the same parameters. In [the controlled test](../../scripts/discovery/rank_objective.py) we also trained just the conditional choice, then changed that objective to expected credit under independent logistic comparisons. A differentiable dynamic program tracks zero through 24 defeats. Probability beyond rank 25 is worth zero. Pairwise draws can be inconsistent as a full permutation. The measured outcome does not establish that log loss is optimal for this restricted model. It rejects the prediction of a reliable .01 recovery from this particular change.

## What happens in the actual Kaggle ranker?

The submitted variant uses v13. Its within-formula combination and cross-channel decision are separate. A written candidate can bypass the expensive reader. Under the [corrected historical replay](../experiments/2026-12-11_discovery_v13-ko-rank.md), no nonnegative scalar on the current physical residual can fix 46/60 H1 or 49/69 NP500 same-formula member errors. Even replacing that residual while holding its weight and availability fixed leaves 16 and 3 cases respectively. This is a constraint on a specific combiner. It gives no public-score estimate.

## Design against the optimum

1. Estimate probabilities over distinct identities and an explicit missing-answer event. Conserve mass when multiple hypotheses explain a drawing. Train the generator and the scorer on ordinary alternatives, close isomers and true absences.
2. Keep the evidence that can separate a specific pair across scans until it has been compared. In particular, do not let a different rival win each peak independently and pretend that one molecule explained them all.
3. Train the scoring function against alternatives drawn from the actual catalogue. Cancel the shared evidence of each pair and let what remains decide the odds. A permutation of input order must not change the result. Search still supplies candidates, while its rank need not determine the new model's score.
4. For a remaining compute budget, measure whether acquiring evidence or writing another candidate gives larger expected improvement after displacement of other answers.

The [first full-catalogue test](../experiments/2026-12-11_discovery_refit-model-catalogue.md) changed the conclusion from a small closed bank. On 18,038 family-excluded TRAIN queries given the true formula, median 2,948 candidates, a joint inverse reached .50233 versus .37385 for fingerprint-only. The closest alternatives expose the limitation. For 1,032 queries with a rival of similarity at least .80, nearest-rival victories were 57.70% vs 58.43%. Better removal of distant candidates explains the overall improvement there. These models had not been compared by the above 839-query audit.

The [new energy model](../../src/casmi/inverse/isomer.py) begins with a spectrum and 9,216 structural features. Shared explicit bits cancel in the odds of two candidates, regardless of how many other bits they carry. The spectrum controls the weight of four fingerprint channels and eight learned structure channels. The [comparison design](../experiments/2026-12-11_discovery_isomer-energy.md) separates the effect of real negatives from this change in representation. Both models still need a supplied formula. Further work must restore uncertainty over formulas, preserve separate acquisitions, model fragment evidence for each structural difference and generate genuinely absent structures.

### First matched test on real catalogue alternatives

[38066](../experiments/2026-12-11_discovery_isomer-grade.md) holds the 18,038 queries, 446 misses and the 88,171,434 scoring pairs fixed. The two new models see 588,272 distinct sampled catalogue alternatives in training. The grading step uses all eligible catalogue candidates.

| Training and representation | RR@25 | First | Recall@25 | Wins against closest rival at similarity ≥.80 |
|---|---:|---:|---:|---:|
| Original joint inverse | .50233 | .37770 | .83077 | .57703 |
| Same representation with real catalogue alternatives | .52845 | .40204 | .84671 | .58866 |
| Same alternatives with contrast representation | .51133 | .38574 | .83546 | .57025 |

The simpler treatment gained .02612 [.02164,.03062]. Changing representation then cost .01713 [−.02099,−.01332] relative to that treatment. The closest-pair difference between the first two rows was +.01163 [−.01826,+.03923]. The model sees a fixed 1.85% of eligible non-fit structures in training. Correcting the sampled probability mass cannot reconstruct a discrimination it never saw. These results motivate testing which alternatives the learner actually sees. [History and why legacy weights cannot be reused](inverse-history-2026-12-11.md).

## How does that compare with the previous inverse models?

[Controlled refits](inverse-history-2026-12-11.md#the-comparison-we-can-make) use a common spectrum encoder. Recreating the older Spec2FP-v4 Stage A head at its original 2,048-bit width gave .42077. Joint training at that width gave .45367. Widening helped joint to .50233 but hurt Stage A to .35309. The older .50795 and .21382 measurements used different populations and far fewer candidates. The .37385 bit predictor in our table is a simple new control.

[38072](../experiments/2026-12-11_discovery_isomer-mechanism.md) separated two ways to fail. Among the closest pairs the explicit-bit side of Contrast won .58576 of comparisons and the combination won .57025. The learned average channel shares were .496 and .434 for the two neighborhood radii, .001 for atom pairs and .070 for torsions. Equalizing precision had little net effect. Removing cases whose catalogue drawing encoded different bits left results in almost the same order. Neither the variance in the channel weights nor the drawing mismatch explains the main ranking problem.

[38114](../experiments/2026-12-11_discovery_isomer-hard-grade.md) increased explicit training exposure to very close alternatives from 389 to 3,630 of the 3,630 owners where this was possible. Replacing half the random alternatives and correcting the weights scored .50879, against .52845 with the original sample. Emphasizing the close group at the same support scored .43607. Most losses were to more distant rivals. Preserve broad competition, including the correct price of the displaced candidates.

## A more revealing question than pairwise accuracy

Suppose we measure two different structures A and B at the same formula. Does A's spectrum support A over B more than B's spectrum does? The sum of the two correct-vs-incorrect score margins measures this. It removes additive preferences for each structure. A positive sum is enough to assign the spectra if one of each is guaranteed. In deployment each margin must be positive on its own.

[38122](../experiments/2026-12-11_discovery_isomer-exchange.md) found 40,395 covered pairs and 438 with fingerprint similarity ≥.65. Among those 438 the catalogue reader matched the pair correctly 313 times but got both independent decisions right only 118 times. The gap was .44521 [.40199,.49396] after resampling connected components of families. In 195 pairs it favored the same candidate twice but more strongly where it was correct. On 169 pairs with completely matching recorded acquisition conditions, assignment was 126/169 and both correct 46/169. When 337 pairs had other spectra available at the same formula, subtracting the mean preference from those other queries changed both-correct from 91 to 87. A global prior correction is a poor first explanation.

This test measures a particular mechanism. Just 72 of 10,340 strict first-choice errors had a measured competitor at similarity ≥.65 with fully matching acquisition conditions. It would be wrong to multiply the measured gap by the number of general errors.

## What the ranker should retain

**A single decision should be able to point to the proposed bond, its alternative, the scans and a fragment explanation that discriminates between them.** Score one molecular identity across all scans. Marginalize alternative adducts and attachment states before pooling by identity. Never recover a missing structure by assigning all outside probability to the best known candidate.

1. **Represent the measurements.** Give each scan a physical context, retain the observed peaks, and distinguish missing observations from measured absences. Register ion and neutral-loss evidence by precursor hypothesis. An exact [four-scan counterexample](solution-2026-12-11.html#scans) defeats both our pooled inverse and its first-order energy extension.
2. **Preserve the cause of each ion.** For each candidate keep a sparse relation among candidate bond or site, candidate fragment, scan and ion. Keep all routes that predict the same measured ion through the graph update. At the observation stage combine competing routes with a normalized likelihood. Distinguish identical emissions from genuinely identical transition states. [ICEBERG](iceberg-mechanics-2026-12-11.md) shows how merging early can erase future products. [GLACIER](glacier-mechanics-2026-12-11.md) shows how the support decision can escape the ranking gradient.
3. **Make a local comparison before aggregation.** Let two alternative sites explain the same scan. A shifted peak and several unchanged fragments can jointly localize a changed group. A different explanation on each peak is only valid if the same structural change generates all of them. [Protenix](protenix-mechanics-2026-12-11.md) supplies the pattern for within-observation products and pair updates through a common third entity. Its known components make its decoding task easier in one critical respect. Here chemical connectivity itself is unknown.
4. **Train the generator and the decision separately where necessary.** Keep global choice likelihood and the outside event. Add a measured exchange loss only as an auxiliary signal. Train the fragment proposer on how its inclusion changes the true identity's probability on a held acquisition. Teach graph repair on incorrect family-excluded proposals, including a keep action. A de novo path must permit an empty starting scaffold. The [unseeded search](../experiments/2026-12-11_discovery_frontier-real.md) found just two exact answers in 79 small-inventory cases. Retrieval remains essential.
5. **Make first place contestable.** On the 839-query study, even perfect tail reordering raises .786137 to only .824057. With positions 1–25 fixed as a set, .90 needs at least 112 wrong firsts corrected and none broken, even giving the other positions perfect order. The [public notebook](public-notebook-2026-12-11.md) illustrates several first-position protections. [38144](../experiments/2026-12-11_discovery_tail-bound.md) shows on our own lists why relaxing a tail penalty alone has little value. Train confidence on actual held proposals, including failures, before deciding which current leaders to replace.

### What we tested from this design

[38118](../experiments/2026-12-11_discovery_energy-grade.md) kept first-order energy evidence. RR@25 .52973 vs .52845 catalogue, difference +.00128 [−.00314,.00573]. An orientation-corrupted control fell to .51462. That control carried a recoverable sign in 97% of nonempty rows.

[38138](../experiments/2026-12-11_discovery_scan-grade.md) used the new [learned projection](../../src/casmi/inverse/scan_pair.py). Replace independence-imputed cross-products with measured within-scan products. Both arms produce a 24 × 24 table before normalization. The observed table reached .52568 versus .52418 diagonal. The gain among 17,532 multi-scan owners was +.00185 [−.00076,.00454]. Against the simpler catalogue baseline the overall change was −.00278 [−.00604,.00045]. Among 438 close pairs both-correct moved 118 → 126, but among 169 with full acquisition matching it stayed at 46. My forecast .5335 missed by .00782. This was a single replacement of one compressed statistic by another. Neither retains a site's identity. The experiment did not condition on a candidate graph, regress out collision energy or use reference neighbors.

**The decisive next read** holds the parent, proposed edit, inventory and alternative sites fixed. Compare the correct ion-to-site relations against a permutation preserving every ion total, scan and site degree. Preserve the old full catalogue population loss in both fits. I would predict +.02 in direct nearest-rival win rate and +.003 in full RR for the meaningful relation over the shuffled control, with the biggest change where a measured fragment spans the altered attachment. This is a hypothesis about the [proposal-credit experiment](../ideas/fragment-proposal-credit.md), well inside the uncertainty of the existing nearest-rival sample. A gain that survives shuffling cannot be credited to localization. Separately remove the given site and then the given parent to measure how much localization and search cost.
