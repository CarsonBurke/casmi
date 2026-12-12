# The missing complement in the single-model writer

12 December 2026 · [38424 decisions](../experiments/2026-12-12_discovery_join-decisions.md) · [38454 component audit](../experiments/2026-12-12_discovery_writer-closure.md) · [38476 blind terminal selection](../experiments/2026-12-12_discovery_terminal-start.md)

**Give the writer a way to keep part of a high-scoring wrong answer and rewrite the rest.** Of 186 missing structures absent from every proposed graph, 150 have an exact, correctly rooted terminal piece somewhere in those proposals. A new [selector](../../src/casmi/inverse/terminal_start.py) recovers a useful starting point for 72 of the 186 from just 16 attachment hypotheses. This measures how often the decoder can start in the right place. No graph completions or leaderboard gains are credited for these partial matches.

## Where a perfect model would still fail

The denominator is 446 molecules in 407 families on the repeatedly inspected TRAIN development split. The exact-formula index lacks a credited answer. The correct neutral formula is supplied. Every quoted reach count requires the actual drawn graph under the writer's atom, hydrogen, charge and bond convention. This can miss alternative tautomers credited under the competition metric. Index absence does not establish absence from every catalogue. The vocabulary's physical limits were chosen after studying this population. The 992-owner reserve and competition test were untouched.

| Intervention or observed event | Owners | Fraction of 446 |
|---|---:|---:|
| Observed first after competing with DB | 36 | .081 |
| Observed inside top 25 | 183 | .410 |
| Perfect order on current whole products | 260 | .583 |
| Perfect recombination of complementary legal ends already present across products | 296 | .664 |
| Perfect choice of partner from the vocabulary for an already offered eligible end | 339 | .760 |
| Perfect search of the entire balanced vocabulary | 348 | .780 |
| Perfect search of the same donor universe, allowing every single bridge | 359 | .805 |
| Open completion retaining any balanced end observable in the generated menus | 410 | .919 |
| Unrestricted rewriting with an oracle | 446 | 1 |

The last two are different generation mechanisms. The 410 include cases the two-donor grammar cannot express and exclude some it could. The two choices cannot be added. All ceilings grant correct selection. Current raw RR@25 on these 446 is .153335. An oracle ordering the 260 reachable graphs could gain .42962 conditional RR. Perfect search *and* ordering of the balanced grammar add another .19731. With the rest of the population frozen, these changes would contribute .01062 and .00488, respectively, at the observed 446/18,038 absence rate. These are arithmetic bounds under fixed support assumptions.

## Local optimality and what the optimization omits

1. [Donor extraction](../../scripts/discovery/inverse_writer_absent.py) cuts one non-ring single bridge, preserving the open attachment, element counts, hydrogen, charge, ring and aromatic labels. Each side has at least three heavy atoms and at least a third of the product. Pair eligibility requires complement inventories and two distinct donor witnesses. The 70,902 fitting owners give 392,689 unique ends in 30,100 inventories. The [older reverse proof](../experiments/2026-12-11_discovery_inverse-writer.md) gives 359 possible single-bridge answers. Only 11 are lost to balance. All 446 have a non-ring bridge, 443 admit a balanced cut and 439 have at least one exact balanced side in the vocabulary. Two-sided availability is the restriction.
2. [Fragment search](../../scripts/discovery/inverse_writer_absent_issue.py#L39) closes each end with a methyl group to obtain a normal input fingerprint. The inverse gives one energy per capped end. It exhaustively scans compatible pairs, enforcing the donor condition, keeping a heap of the 1,024 largest sums with deterministic pair ties. This is locally exact for the additive score. Each end's preference among compatible partners is independent of that end, except for feasibility. For two ends a,b and alternatives x,y, the score gap between ax and ay is identical to bx versus by. A correct preference reversal is impossible here. A new bond changes local fingerprint environments, atom-pair paths and torsions, and removing two artificial methyl caps changes which features exist. Those effects reach the network only after selection.
3. [Product construction](../../scripts/discovery/inverse_writer_comp_issue.py#L68) canonicalizes, deduplicates and maps selected decompositions onto exact graph rows. Duplicate routes spend search slots. The grammar and available pair count also limit width, so dividing 418,868 distinct owner-product scores by the potential 456,704 slots does not separately identify the duplicate loss. None of the 418,868 products had nonzero net formal charge. [Physical parity](../experiments/2026-12-12_discovery_join-proposals.md) verified all reused cached feature vectors. The same checkpoint prices complete products and catalogue entries. That consistency still permits large errors when selecting extreme rivals.
4. The final competitors matter most. There are 224 reached-but-not-first, 88 feasible-but-pruned and 98 outside the balanced vocabulary. On [1,024 indexed controls](../experiments/2026-12-12_discovery_join-decisions.md), raw union scored .218341 vs .595473 catalogue only. This .377132 cost and .153335 benefit require 71.1% absent owners to break even if these conditional effects transport. The [same-formula swap](../experiments/2026-12-12_discovery_unified-swap.md) on an earlier checkpoint recovered 94.47% of indexed displacement by substituting another query's proposals, while destroying almost all missing reach. Search chooses the scorer's own difficult false positives. A correct small-list discrimination can coexist with a bad global decision.

The [earlier 38057 depth study](../experiments/2026-12-12_discovery_inverse-writer-competition.md) found 51 extra possible hits with quadrupled breadth. It did not recover first place on 46 distant answers already present. At fixed additive scores, exact proposals could be made cheaper by sorting the right-hand candidates inside each inventory, seeding a priority queue with one best legal complement per left side, and advancing only the popped row. Enforce the same triangular duplicate rules, skip forbidden donor pairs and break ties by code. The queue contains each row's best remaining pair, so its maximum is globally exact. That is a speed and parity experiment. It leaves the preference-reversal constraint intact.

## What a wrong drawing retains

[38454](../../scripts/discovery/writer_closure.py) examined every balanced bridge of generated products. An atom inventory and root prefilter only skips impossible matches. Equality requires an independently canonicalized rooted graph with the correct attachment. This is a stronger criterion than seeing the right fragment mass. A component can be exposed by a different cut from the path that generated the drawing. Rank in this section means the scored whole-graph order among generated offers.

| First 1 / 5 / 25 / 128 / all drawings | At least one exact rooted end |
|---|---|
| All 446 | 208 / 283 / 351 / 382 / 410 |
| 88 pruned despite two-donor support | 17 / 32 / 49 / 67 / 80 |
| 98 without a complete donor pair | 14 / 29 / 48 / 56 / 70 |
| 77 reached, below paid cutoff | 27 / 45 / 71 / 76 / 77 |

Of 88 pruned, 36 have both legal ends available across the offered drawings, 43 have only one end of a legal pair, and nine have neither. One of those nine offers a correct end belonging to a different cut whose partner is absent. Of 98 outside grammar, 70 already have an intact end. Three concrete cases from the signed [target table](../../scripts/discovery/panel_targets.py) illustrate distinct failures.

| TRAIN owner and drawn target | What survived |
|---|---|
| 10058 · `CCc1cccc(N(C)S(=O)(=O)c2c(C)n[nH]c2C)c1` | One of three balanced cuts is feasible. The first priced wrong product has an eligible end. Both complementary rooted ends are present by 467, yet the target never occurs among 952 unique products. |
| 12304 · `Cc1c(C(=O)NC2(c3ncc[nH]3)CC2)cnn1-c1ccccn1` | No eligible pair among three cuts. The very first generated product contains an exact usable end. Perfectly ranking the 906 products would still fail. |
| 36036 · `Cc1ccnc(NCC2CC(c3nnc(N(C)C)[nH]3)CC2O)c1Cl` | All four balanced cuts have legal donors, yet none of the 983 products contains a matching rooted end. A method restricted to recycling its own proposed ends cannot recover this molecule. |

## Implemented decision before graph completion

[38476](../../scripts/discovery/terminal_start.py) froze all queried orders before opening targets. For each owner, extract every unique balanced rooted side of the best 25 generated drawings. Within these lists, the support policy distributes a drawing's softmax mass over its distinct ends. Coverage repeatedly selects the end covering the greatest mass of drawings that no previously selected end covers. First appearance orders ends by their earliest supporting drawing. These are alternative decisions over scores from a single network. The median absent list has 87 distinct ends.

| Exact rooted end present | 1 seed | 4 seeds | 16 seeds | 64 seeds |
|---|---:|---:|---:|---:|
| First appearance, 446 | 110 | 205 | 264 | 337 |
| Support, 446 | 191 | 228 | 298 | 340 |
| Coverage, 446 | 190 | 279 | **314** | 342 |
| Coverage, 186 missing from all full products | 27 | 51 | **72** | 89 |
| Coverage, 98 outside the two-donor vocabulary | 15 | 25 | **35** | 47 |

At 16 hypotheses, coverage improves over support by .03587 [.00848,.06327] with 4,096 family resamples and simultaneous intervals covering both prespecified contrasts. Among 137 absences with another query of the same formula, own top-16 support covers .67153 versus .04380 for the corresponding peers' lists. Context and chemistry may vary together. This control supports spectrum-specific starting signal. The selected port by itself says nothing conclusive about which opposite graph is correct.

Retaining every old product alongside perfect completions from the 16 coverage seeds would allow at most 260 + 72 = 332 exact answers. If old products are replaced under a fixed budget, even 332 can be optimistic. The standalone reachable set from these seeds contains 314 truths. Thus at least 18 old hits require an additional path. No completion step has been credited.

## Replacement with the strongest case

**Model the probability of a complete key reachable from a partial structure.** Keep one spectrum encoder and one parameterized graph energy. A catalogue molecule is a state with zero unfilled attachments. The blank molecule, a partial donor with an open end and a mostly correct drawing with an uncertain region are intermediate states of the same decoder.

- A state carries the actual partial graph, open valence, remaining element and charge inventory, scan-specific measured ions and the alternative assignments of each ion to the retained side, residual side, spanning fragment or background. Preserve precise m/z and its precursor-conditioned loss together. Recompute those assignments when adding or deleting a bond. Never discard all evidence currently attributed to the retained side.
- Use Protenix's [relation and confidence principles](../protenix-review-2026-12-11.md#what-transfers-from-protenix). Update a candidate attachment and a peak jointly through neighboring atoms and compatible cuts. Supervise the known bond and covalent distances in masked measured graphs. Treat ion ancestry as latent. Train predicted completion success on actual short decoding rollouts with held family identities. This prevents a molecule-level similarity target broadcast across peaks from masquerading as ion attribution.
- Retrieve a compatible opposite piece through a query conditioned on the chosen rooted graph. Also decode residual atoms, bonds and closures when no matching donor exists. Permit starting from a blank graph or replacing the initial port. Score deletions and alternative attachment sites as actions. Compare against the same number of complete-graph evaluations. Carry the best completed hypotheses forward to propose repairs. Deduplicate by canonical structure before spending another slot.
- Sample the training cut as hidden supervision. Weight paths within a target so a structure with many equivalent cuts receives one owner's weight. The objective should reward total probability assigned to reaching any correct completion, accounting for the proposal sampling distribution. Use the actual high-scoring wrong completions and catalogue winners produced by family-disjoint self-search as competitors. Teach an explicit outcome for no correct completion. A wrong proposal containing one correct end supplies a positive retain-site target and a negative finish target.
- For final order, train the same model to estimate each distinct key's posterior including whether a successful answer is available. Under fixed key probabilities, a swap placing the more probable key first increases expected reciprocal rank by their probability difference times the rank-discount gap. Optimize additional computation by its expected improvement in this ordered utility, allowing abstention. [v13's query-specific source decision](../../data/kaggle/casmi-v13-v8contract/src/casmi/v8_unify/decision.py#L3136) and [the later regret study](../experiments/2026-12-12_discovery_unified-opportunity.md) motivate a distinct training target for whether any generated structure should displace the indexed leader. Do not import their scores or weights.

### Prediction and test that would change the recommendation

On this reused conditional panel, predict that a first learned conditional-completion implementation recovers 12 of 37 pruned and 6 of 35 outside-grammar cases accessible from these 16 seeds. At equal complete-graph budget I expect eight existing hits to be lost, hence **270/446 reached**. If 10 of the 18 additions are paid with two firsts and the eight losses cost roughly 1.5 total reciprocal ranks, predict a conditional improvement of .006, to **.159 RR@25**, assuming no reranking of retained truths. These are testable design predictions. The small net gain illustrates why proposals alone cannot deliver the desired total score.

First compare conditional retrieval to the identical energy with the retained root removed, then compare open graph completion to a retrieval-only decoder. Match information, updates, complete graph calls and proposal budget. Inside FIT, use held-out family rollouts to compare real terminals, matched false terminals of the same inventory and a blank start before selecting the final recipe. For the actual comparison independently issue all 1,470 lists from spectra and the supplied inventory. Include the 1,024 indexed controls and same-formula peers. Record retained, gained and lost whole hits, firsts, paid, RR, and score displacement relative to each model's own DB-only list. Insist that open generation recover previously unexpressible molecules and that a correct terminal help more than a matched false one.

A .006 conditional improvement tolerates only .000152 additional indexed RR cost at 446/18,038 prevalence or .00106 at illustrative 15% absence. The 1,024-control sample cannot establish safety at that resolution. A public claim requires a larger untouched comparison with raw precursor hypotheses, matched serving search and correct answer-source prevalence. If verified seed selection still fails to improve whole-key completion or indexed arbitration, replace the objective for the residual graph and decision before allocating further generation breadth.
