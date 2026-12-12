# How much can choosing between the two lists fix?

**Change what determines the order inside each list.** A perfect choice between the current lists buys about .00448 mean reciprocal rank at the measured 2.47% missing rate. At an illustrative 15% missing it buys .02459. The larger opportunity is distinguishing the correct key from its highest-scoring competitors inside the catalogue. I would keep the current catalogue control and train a single posterior over distinct molecular identities, including an explicit event for a search miss.

These are measurements of [38424 Structure](../experiments/2026-12-12_discovery_join-decisions.md) on reused TRAIN development owners with the correct molecular formula supplied. One checkpoint selected fragments, priced the products and scored the catalogue. Every miss stays in the denominator. This panel does not estimate leaderboard performance.

## Where the score goes

[38465](../experiments/2026-12-12_discovery_prefix-coverage.md) held the two internal orders fixed and used a dynamic program to choose when to take the next catalogue or fresh drawing. The oracle knows the positions of the answers. Tied positions still use independent uniform ordering in each source. The sample includes every one of the 446 missing owners and 1,024 hashed indexed controls in 1,269 families total.

| Cumulative intervention | TRAIN prevalence | 15% missing |
|---|---:|---:|
| Current catalogue alone | .57697 | .50286 |
| Perfect interleaving of current orders | .58145 | .52745 |
| Also put each indexed answer first | .97926 | .87416 |
| Also put each reached missing answer first | .98969 | .93744 |
| Also supply and lead with every remaining answer | 1 | 1 |

The first row uses the full [18,038 catalogue census](../experiments/2026-12-12_discovery_adaptive-grade.md) reweighted by the stated prevalence. The second adds the sample-estimated oracle increment. Subsequent rows use the observed 446 missing cases and the stipulated perfect indexed intervention. These increments depend on intervention order. At 15% missing, even .90 would require reaching and correctly ordering novel keys, alongside near-perfect indexed performance. None of these oracles establishes that spectra resolve the distinctions.

The generator offers the exact drawing for 260 missing owners. Removing exact catalogue repeats and keeping the internal fresh order yields only 183 paid, 40 first and .16106 RR over all 446. Raw merging already gets 183 paid and 36 first, at a cost of 346 displaced indexed firsts and one indexed first gained. The fixed source prior moves no missing answer to first. At the observed prevalence, losing one first among 1,024 controls costs as much weighted first-place credit as gaining 17.18 firsts among the 446. Even finding all 40 needs fewer than 2.33 net lost indexed firsts to break even on that metric. At 15% missing the equivalent exchange is 2.47 and the loss budget is 16.21. RR also rewards positions 2–25.

## Two cases where a confident winner misleads

These are the median raw head differences within two fixed failure groups, recorded in [the signed grade](../../data/tmp/discovery_prefix_coverage_20261212/grade.json). Positive raw differences favor generation. The conditional difference is the log ratio of leading probabilities after separately normalizing the two sequences.

| TRAIN owner | Catalogue / fresh sizes | Fresh minus DB head | Conditional difference | Truth ranks |
|---|---:|---:|---:|---|
| 255002, indexed | 939 / 974 | +1.637 | −2.240 | DB 1, raw 17, fixed-prior 1 |
| 257663, missing | 2,928 / 952 | +3.270 | −.840 | Fresh 1, raw 1, fixed-prior 6 at 2.47% and 3 at 15% |

For 255002 the generated list contains the correct physical drawing as a repeat. It is 17th on that list, and the fresh-only list has no accepted answer. For 257663 the fresh leader needs >69.8% of the offered posterior mass to win under those within-list normalized odds. Treating the entire missing prior as allocated to fresh proposals ignores 186 failed discoveries. Reducing that prior globally protects more catalogue matches while making the second problem harder.

The [equal-inventory menu swap](../experiments/2026-12-12_discovery_unified-swap.md) on a prior checkpoint recovered 94.47% of indexed loss and destroyed most missing reach. This identifies an effect of search on the distribution of competitors. With a perfectly informed posterior conditioned on the whole spectrum and a deterministic search, revealing its selected menu gives no extra information about the truth. The excess confidence in selected drawings is plausible when a compressed compatibility score serves as a probability. Subtracting one generic search penalty has no such probability guarantee.

## How far the final decision itself can go

Write C(i,j) for the chance that at least one correct key occurs in the first i catalogue requests or j fresh requests. Spend surplus requests on the other source when a list runs out. The [solver](../../scripts/discovery/prefix_coverage.py) credits either witness once, including 30 indexed owners with another accepted drawing after physical deduplication. Its recurrence follows from telescoping the first hit reward.

- At k=i+j below 25, the contribution is C(i,j) times 1/k − 1/(k+1). At 25 it is C(i,j)/25. The last multiplier is 24 times the preceding one.
- Add that contribution to the greater value at (i−1,j) and (i,j−1). Start at zero and recover the best path among the 26 possible endpoints. There are only 351 states, including the empty prefix.
- A [second solver](../../scripts/discovery/prefix_bound.py) asks what any rule monotone in both leading contrasts can do. At each depth, expand the value into increments for requesting at least one, two and so on fresh positions. Maximize each increment over all monotone two-dimensional boundaries using the labels. Even allowing these 325 boundaries to contradict one another gives a valid upper bound.

| Increment in RR over catalogue | TRAIN prevalence | 15% missing |
|---|---:|---:|
| Fixed prior and separate normalization | −.00003 | +.00330 |
| Learned prefix path, held families | −.00029 | +.00218 |
| Same policy, also excluding acquisition libraries at the decision fit | −.00043 | +.00107 |
| Two-contrast monotone relaxation using labels | ≤+.00133 | ≤+.00877 |
| Knowing the answer positions | +.00448 | +.02459 |

The learned path estimates coverage from counts in two training-only tertile partitions. The .15 family comparison against catalogue is +.00218 [+.00040,+.00396]. Against fixed normalization it is −.00112 [−.00362,+.00139]. The .15 library comparison against catalogue is +.00107 [−.00006,+.00219]. Intervals cover all 16 declared contrasts using common family draws. The relaxation only bounds policies whose requested fresh counts at each depth increase monotonically with both head signals. A rule using all individual prices need not belong to this class. At rank one this bound is exact. Joint monotone rules can gain at most the weighted equivalent of 11 missing firsts at either mix.

## The local optimum and what to train

For one true canonical answer key, issuing distinct keys with probabilities p₁…p₂₅ has expected score Σ pᵢ/i. Exchanging two out-of-order keys improves it by their probability difference times the difference in reciprocal ranks. Sorting by correct posterior probability solves the decision. A null key contributes no points. It changes how much to trust the list and how much search remains useful. It cannot change the order by multiplying all offered probabilities equally.

I would implement [one posterior over reachable and unreached keys](../ideas/open-support-key-posterior.md) with the following contracts.

1. **Use exclusive events.** The competition rewards the first tautomer-canonical InChIKey14 match, as implemented in [the metric](../../src/casmi/metric.py). Give one event to each catalogue identity, one to each proposal key outside that set, and one to the residual. A repeated discovery is evidence about a catalogue identity. Identical beam paths never increase its mass by multiplicity. Only disjoint latent physical hypotheses with a modeled prior may be marginalized. The current generated judge uses exact drawings. Its ceiling may change after full key reconciliation. Never infer equivalence from matching fingerprints.
2. **Keep the network's spectrum and structure states until the final comparison.** Let each key attend to the measured peaks, its nearest competing explanations and the cuts or joins that differ. Preserve mass error, charge, scan context, supporting and contradictory ions. The probability of a discovery depends on which other drawings survived search, the agreement of competing measurements and what remains unexplained. The same peak reused in many candidates does not constitute independent confirmation. A score gap or entropy discards this information before the decisive question.
3. **Calibrate absolute mass and relative evidence jointly.** Predict three mutually exclusive event probabilities for an indexed answer, an offered fresh answer and neither. For each nonempty group predict its conditional distribution over unique keys. Membership times conditional probability gives the joint probability of that key. An empty group receives zero mass. Learn evidence scales inside each group with separate normalization and train the group probability on realized availability. A route-wide score shift then has no automatic effect on its total probability. Input features may still support a genuine change in confidence.
4. **Train where the decision is made.** Generate menus from the current network on family-disjoint measurements, with actual score-driven selection, duplicate handling and misses. Fit the joint negative log probability of the observed event and key, including residual labels. For end-to-end training, use disjoint proposal and update roles or refresh proposals out of fold, with all supervised ancestors excluded. Preserve the full catalogue objective to protect current indexed margins. On every paid prefix of the issued list also supervise the probability that the truth has appeared, using the reciprocal drops above. A squared error on that binary event is proper for a fixed action set. Freeze the evaluated prefix choices for each training episode so the model cannot choose its own easy calibration labels. Evaluate independent fresh proposals afterward. At inference, sorting unique key probabilities removes the within-source restriction entirely.

The immediate falsifier is a matched experiment on fresh search. Compare the same architecture with (a) only a learned three-event gate and unchanged internal orders, (b) learned within-key comparisons with the same gate and (c) those comparisons with prefix supervision. Use the same FIT, family exclusions and search budgets. Record margins on keys lost to distant catalogue rivals, exact and metric-key reach, source calibration, indexed-only RR, raw union RR and a fresh-versus-fixed breakdown. A change of formula support is a separate experiment.

**Forecast before that test.** On this supplied-formula distribution I expect the gate alone to add .0002 RR versus catalogue at 2.47% missing and .004 at 15%. I would predict .010 on indexed queries from candidate-specific comparisons, mainly from the large pool of distant competitors identified in [38420](../experiments/2026-12-12_discovery_join-grade.md), with substantial risk of zero or a loss. I expect <.002 further improvement from prefix weighting if the evidence stays fixed. A gate improving by .01 under TRAIN with exactly the same orders and support would violate this measured ceiling on the current panel. Check altered order, key identity, denominator and label exposure first. I would reject a claimed improvement that came from less displacement because the underlying DB ranking got worse, as happened in [38424](../experiments/2026-12-12_discovery_join-decisions.md).

[Registered protocol, full intervals and reproduction](../experiments/2026-12-12_discovery_prefix-coverage.md) · [Implementation tests](../../tests/test_discovery_prefix_coverage.py) · [Monotone bound test](../../tests/test_discovery_prefix_bound.py)
