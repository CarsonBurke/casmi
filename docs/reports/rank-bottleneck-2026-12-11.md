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
