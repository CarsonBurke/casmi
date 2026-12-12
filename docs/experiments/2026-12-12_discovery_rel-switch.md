---
date: 2026-12-12
line: discovery
arm: rel-switch
status: completed
result: "38590, 38601. Same-composition ion exchange on 12,750 costs .03891 RR, .00733 [−.00287,.01753] for 4,367 exact acquisition matches. Ion × site interaction +.00189 [−.00558,.00936] overall. Prior site cost .03366."
topics: inverse, architecture, eval-protocol, dev-panels
code: scripts/discovery/rel_switch.py, scripts/discovery/rel_switch_grade.py
scratch: data/tmp/discovery_rel_switch_20261212/
---

## 2026-12-12 · Does the second reader use the correct ions at the correct sites?

The same-formula swap search found [older proposals](../../data/tmp/astra2/GEN.md) and [live kernel measurements](2026-12-11_v33_live-scoring.md). The [posterior objective](2026-12-12_discovery_objective-audit.md) and [conditional reader](2026-12-12_discovery_rel-reader.md) retain search energies as inputs, so a powerful graph prior or energy calibration could look like ion-specific reasoning. Hold the checkpoint, candidate menus, energies, site codes and batch order fixed. Move every ion, scan, abundance, acquisition field and mask together to a different owner of the same supplied formula. Evaluate the joint weights with and without site disruption under this exchange. Also disrupt sites at the separately fitted graph-prior weights. Reuse already frozen joint, prior and disrupted-site scores. The prior has constant ion slots.

Before this read I predict **+.005 RR@25** from the correct bag versus exchange and **+.002** for the difference between that gain on intact and disrupted sites. Both predictions concern owners with at least one exchange partner, not all 18,038. The primary contrast family includes ion dependence at intact and disrupted sites, their difference, site dependence with genuine or exchanged ions, site dependence of the prior, its difference from genuine site dependence, and joint versus prior. The last two compare different weights. The intervention measures model dependence on the input under a counterfactual pairing and can produce distribution shift. It does not estimate the gain of training another architecture or any leaderboard change.

Rotate within groups from the frozen label-blind candidate release. Prioritize equal complete scan multisets of adduct, polarity and collision energy including counts, independent of input order. Swap unmatched residuals within composition, inserting a lone residual into an existing cycle. Use a symmetric owner-order rule independent of scores and labels. Match the maximum number of exact scan types subject to no self-assignment for any repeated formula. Require exact identity with the original controls for all singleton formulas. Report matched scan type and matched adduct subsets. All misses remain in the appropriate denominator. No reserve, FIT label use, or changes to the first pass.

Freeze all extra logits, missed-key scores, support proof and permutation before adjudication. Use the [same primary judge](2026-12-12_discovery_rel-reader-grade.md) and 4,096 paired family bootstrap draws with simultaneous intervals per endpoint. Include a sensitivity analysis joining the receiving and donating families into connected components. A giant component makes its bootstrap unreliable, so report concentration. As a diagnostic of directional evidence, compare the gain in log odds of the correct key over the donor's key within the recipient's unchanged menu where both are present. This removes a shared offset and any fixed first-pass price gap.

### Cost before execution

Fixtures via cpujob 3 GiB, 2 CPUs, 28s, .0017 CPU-h and 1 GiB forecast, minimum .5 GiB and 1.5s imports. [38567](2026-12-12_discovery_rel-reader.md) measured five passes on these exact owners. One GPU issuance via mlq gpuscope 4 GiB host, 6 GiB device, 2 CPUs and 25s to cover startup, authentication, independent hashes and transfer. Predict 6–12 GPU-s, .003 CPU-h, RSS 2.4 GiB and host anonymous 1.6 GiB. Minimum 2.8s input authentication, device transfer and .75 GB graph data plus three measured reader passes. CPU grade via cpujob 3 GiB and 2 CPUs, 27s, forecast 4–10 CPU-s or .0028 CPU-h, 1.5 GiB RSS against ~2s and .65 GiB import and scoring minimum. Never regenerate the original tapes or re-run training.

### 2026-12-12 · Frozen switch tape before grade

38581 detected incorrect indexing when several ions belong to the same scan. Replace sorted peak positions with compact ranks among unique scans within each owner. 38583 passed eight fixtures, including exhaustive optimum matching on small assignments, missing-scan handling, repeated-peak invariance, singletons, and rejection of changed support. Both used .45 GiB peak anonymous memory.

38584 issued [additional scores](../../data/tmp/discovery_rel_switch_20261212/issue/scores.json) `d761ec428ca44bd766e9c953e7a92fdf111f8c9f507b67b8de183189187b16dd` on [38567](2026-12-12_discovery_rel-reader.md) checkpoint `14db37500e09a07444b3409dd954221fc9fe315325ce867cafcfefe44c725e0f` and original tape `c0359520b0624e9980de2b81546d7c1480c44453118f3abe2e34c9452edaa096`. Permutation `01d877915e6eeec45d3f1e9466265af892da1d97f1539402c468c171e65796be` exchanged all 12,750 eligible owners. Of these, 4,367 match complete scan metadata, 7,596 match observed adduct sets. Exact molecular and outside logits on all remaining 5,288 singleton formulas. The prior ignores the moved observations exactly on the independent first-batch check. GPU work 1.279s, total 3.633s, 4.581 process CPU-s, 2.258 GiB process RSS, 1.301 GiB anonymous, 1.654 GiB device reserved.

The directional check uses the donor's physical representative even if absent from the donor's own top 128, provided it appears in the recipient's menu. Estimate the mean and sign of the change in the two-key logit gap from exchanged to actual and subtract its analogue on scrambled sites. Contrast prediction positive and sign rate .53. The check conditions on both candidates being offered and is diagnostic. Repeat the fixture budget after adding contrast and donor alignment tests.

### 2026-12-12 · Paired effects and a dependence problem

38589 passed all 11 fixtures, .52 GiB sampled anonymous. 38590 [grade](../../data/tmp/discovery_rel_switch_20261212/grade/grade.json) `176893b34c06d823abde43b18ea6bfb28515b71885687dd82c59a1a329eb081c` used 2.70 CPU-s, 1.11 GiB process RSS and .66 GiB sampled anonymous. Total release 28,229,922 bytes. Scores below use RR through 25 on the fixed 128 after supplied formula retrieval. Intervals are simultaneous across eight contrasts within each cell from the 4,096 paired recipient-family bootstrap.

| Owners | n | Joint | Swapped | Difference [95%] | Additional dependence with correctly aligned sites [95%] |
|---|---:|---:|---:|---:|---:|
| All exchangeable | 12,750 | .47035 | .43144 | +.03891 [.03146,.04636] | +.00189 [−.00558,.00936] |
| Matched adduct set | 7,596 | .49107 | .47277 | +.01831 [.00992,.02669] | −.00014 [−.00921,.00894] |
| Exact scan metadata | 4,367 | .51377 | .50643 | +.00733 [−.00287,.01753] | +.00181 [−.00967,.01329] |
| Other exchanges | 8,383 | .44773 | .39237 | +.05536 [.04537,.06536] | +.00193 [−.00783,.01169] |

The observed dependence was much larger than the +.005 forecast in the full population. 93.5% of the total difference is in the subgroup where the exchange also changes the observed acquisition metadata. The groups differ in molecule and measurement composition. This contrast does not identify a causal effect of the metadata itself. The +.002 forecast for site interaction is compatible with the results, as is zero. The swap changed 7,047 leading identities, gaining RR on 4,049 from genuine ions and losing on 2,930. Mere weight sensitivity is not a reliable measure of accuracy.

Joint site disruption costs .01452 [.00807,.02097] on the 12,750. With exchanged ions this cost remains .01263 [.00606,.01920]. The prior alone scores .47560 and loses .03366 [.02465,.04267] from the same disruption. The difference in site costs is −.01914 [−.02984,−.00843]. Joint minus prior is −.00525 [−.01359,.00308], joint NLL 4.079 vs prior 3.314. The existing disruption can therefore detect useful graph structure without establishing specific ion-to-site assignment.

On 2,165 shared-key menus genuine ions raise own-minus-donor log odds by .941 [.710,1.173], positive on 57.8%. This is still 1.109 [.869,1.349] with broken sites. On the 837 exact metadata matches, the shift is .252 [.050,.454], positive on 54.2% [49.4%,58.9%]. A narrow directional benefit remains possible. The odds test conditions on menu reach and includes nonlinear responses to fixed retrieval prices.

The 12,750 observations span 7,847 receiving families. However, joining all overlapping receiving and donating families leaves 1,042 connected components with one carrying 76.0% and effective count 1.73. The bootstrap over components gives [.01864,.05919] for the primary ion effect and [−.01469,.01847] for the interaction. It cannot give reliable generalization uncertainty at that concentration.

Search for independent pairs and exchange partners found [shared donors](2026-12-11_discovery_system-supply.md) and the [fixed family-independent selector](../../scripts/discovery/isomer_exchange.py). After seeing this concentration, add a sensitivity estimate on a deterministic subset where no family participates twice at either end. Predict at least 2,500 disjoint pairs, ion Δ+.035 and matched Δ+.007, interaction below .01. Apply the same independent selector within the two shared-key populations. This changes the sample and is a diagnostic. CPU via cpujob 3 GiB, 1 CPU, 19s, 3–7 CPU-s (.002 CPU-h), 1.4 GiB RSS versus the preceding 2.7s and 1.11 GiB, no GPU. Keep only printed aggregates below.

### 2026-12-12 · No shared endpoint family sensitivity

38601 [selected independent pairs](../../scripts/discovery/rel_switch_independent.py) from the frozen interventions. Each family occurs in at most one pair in a given subset. On 3,136 pairs spanning 6,062 distinct families, ion dependence is +.04181 [.02648,.05714], interaction +.00121 [−.01399,.01641]. The prior-only site cost is +.03719 [.02062,.05375]. Selecting 1,348 pairs with exact metadata over 2,554 families gives +.01064 [−.00776,.02905] and −.00552 [−.02677,.01573] respectively for ion dependence and interaction. The shared-key directional shift is +.998 [.684,1.313] across 1,035 independent pairs, +.311 [.036,.586] among the 449 independently selected with identical metadata, of which 54.3% [48.8%,59.9%] are positive. Cost 2.31 CPU-s, 1.11 GiB RSS, .67 GiB anonymous.

The disjoint subset supports some dependence of relative log odds on observed ions, conditional on search retaining the two specific drawings. It leaves unresolved how much is useful for ranking on matched acquisitions and whether much of this shift needs per-atom agreement. The newly learned correction can hurt confidence materially even with real conditional signal. The aggregate swap effect overstates what the measured matched contrast establishes.
