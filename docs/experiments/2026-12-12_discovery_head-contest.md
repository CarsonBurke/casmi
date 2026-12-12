---
date: 2026-12-12
line: discovery
arm: head-contest
status: completed
result: "Matched six-engine concordance .590 W1, .747 H1, .555 NP500. Same-origin structural pair swaps −.01440 [−.02694,−.00186] W1. Two cuts distinguish shared peaks on 64 of 86 W1 misses but strong signatures stay identical on 41."
topics: dev-panels, eval-protocol, decision-layer-2q, forward-model
code: scripts/discovery/head_contest.py
scratch: data/tmp/discovery_head_contest_20261212/
---

## 2026-12-12 · Detect an incumbent mistake without spoiling correct heads

Search isomer pairs v13, member-structures, diagnostic-pairs, challenger-stress and shared path. [Member structures](2026-12-11_discovery_member-structures.md) found 45/49 close pairs without exclusive strong peaks but 41 with shared path differences. [Motifs](2026-11-28_ideate-chem_diagnostic-pairs.md) vote on few. [Challenger stress](2026-12-12_discovery_challenger-stress.md) found the v13 prefix more informative than new nominations and strong source artefacts on H1 and NP500. Test [direct pair discrimination](../ideas/head-contest.md) on W1, H1 and NP500 exposed raw top 15 only. No protected owner roles or GPU.

Compare same-formula, same-route head versus runner-up, 3–5, 6–15. A contest is informative when truth is one of the two. Count recoverable mistakes, current head exposures, losses, expected RR. Compare structural similarity by multisets of native atom environments, acyclic bond inventory, distinct possible side masses and endpoints. Read peaks for singly charged product hypotheses at native side plus signed proton and zero or ±1 attached H. Match within max(0.003 Da, 10 ppm), contrast +.37 Da offset. Compare exclusive explained intensity, support missed by both and changed path signatures at shared matched peaks. Read as possible assignments only. Predict >40% of recoverable same-source, same-formula losses show differences at shared matched peaks and <25% show strong exclusive truth advantage. Expect physical agreement away from incumbent strongest when prior favors incumbent and substructures differ. Expect no single trigger with >5% repair and ≤2% head spoil all panels.

Freeze candidate-address hash and values before fitting. Price univariate challenges against the head, breaking ties by v13 rank, and explicit combinations. For pair likelihood use alternative-vs-head log odds from rank and v13 gap then add conventions, prior/engine votes and physical/structure interactions. Compare pooled fits trained on other panels, including a no-chemical control. Score only same-formula within-route decisions and exchange first and chosen positions with no intermediate movement. Report conditional pair loss and all-owner RR, correct head spoil, paired family intervals conditional on fixed predictions. These are exposed diagnostics with no claim of exclusive chemistry or upstream model independence. Predict <.02 RR and inconsistent incremental log loss gains. Decide what pair evidence needs richer ion assignment.

Per panel cpujob 2 CPUs 5G 76s, .004–.012 CPU-h vs .0024–.0036 prior sealed literal replay plus single projection of ~20k drawings and lookup of authenticated W1 engines. RSS ~2.9 GiB vs .8–1.4 GiB anon plus mapped graphs and stages. Store only per-contest audit contrasts. Grade 1 CPU 2G 34s .002–.004 CPU-h and .8 GiB RSS vs .55 imports and ~20k × 40 pair odds. Fixtures cpujob 2 CPUs 3G 32s .003 CPU-h, .7 GiB RSS.

## 2026-12-12 · Decision specification after checking label-free scales

W1 and H1 raw engine units differ substantially. Use signed preferences where both finite, ties or missing zero, and count three blocks by family (one E2E, two TreeCross, three Forward scores). Identify agreement if every family favors the alternative. Restrict every policy to same formula and same member bit. Require positive vote and take earliest matching alternative, or largest strictly positive predicted log odds. Additional policies restrict to rank 2 or gap ≤1. Also test two new readers jointly, combined families, prior incumbent disagreement, prior challenger advantage, signed strong peak balance with intensity support and the +.37 control. Define strong as ≥10% scan base peak. Same-source top-15 tail is the denominator for repair. For a stronger pair read test aggregated features in l2 logistic models with fixed penalty 4, pooling both other panels. Include context of incumbent score margin, log challenger rank and origin, then source and engine votes, then new votes, then graph similarity, path and peak contrasts and their interactions. Measure unweighted pair NLL, all-owner RR change and owner bootstrap ΔRR. Also compare direction on fixed-rank informative pairs. Intervals are descriptive for fixed decisions. No additional fitted thresholds.

## 2026-12-12 · Supplement after 41525

The first read identified a large origin disagreement budget (same-formula W1 174 losses, same-origin 86) and apparent E2E/Tree/Forward discrimination on H1. Search cross-origin and source arbitration, [rival ceiling](2026-12-11_discovery_rival-ceiling.md) and [challenger stress](2026-12-12_discovery_challenger-stress.md). For mixed origins price the first same-formula opposite candidate, two directions separately. Fit only W1 family-held pair preference with policy weights adjusted to .85/.15 and original unit mass approximately preserved, evaluate on all three diagnostic archives. Predict >50% of W1 opposite cases are first opposite. Do not interpret a preference for member answers on exposed H1/NP500 as gain. Predict <.01 weighted gain on W1. For same-origin pair evidence require all six physical prices both sides, match each possible true challenger to nearest incumbent gap at same rank and source, up to 10 correct heads within .5, compare preference concordance. Predict H1 physical concordance stays >.60. One CPU 2G 35s .002–.004 CPU-h vs grade .0014 and 7 MiB inputs, RSS 1.1 GiB vs .6 anonymous.

## 2026-12-12 · Two-cut assignment after 41532

Search cyclic products, [literal K2](2026-12-12_discovery_atom-literal-two.md) 41505 and 41524 and [atom two store](2026-12-12_discovery_atom-two-store.md). Extend the same nominal proton and ±1 H matching to central two-bridge products and both arcs of each cyclic pair. Use native attached hydrogens, correct each endpoint orientation independently, hash the unordered pair of directed end groups, keep assignment multiplicity. Reproduce one-cut matches as an axis check. This tests the existence of differentiable assignments, with no claim about availability under realistic fragmentation. Predict >60% of same-formula same-origin misses have different possible signatures at a shared measured peak, <30% have more strong exclusive peaks in favor of the truth, and signed intensity preference remains near chance after incumbent matching. Price structural ambiguity of the cases with identical observed explaining signatures and quantify the remaining headroom. Same frozen ranks, CPU only. Per panel 2 CPUs 4G 52s .003–.008 CPU-h vs .0015 imports plus 500–12,675 drawings × ~300 products and signed graph reads. Peak RSS 1.8 GiB, ~1 GiB anonymous vs 41513/14/17 with no engine read. Fixture 3G 2 CPUs 28s .002 CPU-h and 1 GiB RSS.

## 2026-12-12 · Results and decision

Jobs 41513/14/17, 41525, 41532 and 41538–40. All primary literal hashes reproduced. W1 uses the prior .85/.15 grade, H1 and NP500 uniform. These archives have upstream exposure. Even a held panel in this investigation does not provide an independent model test. The decision predictions are fixed for 4,096 family resamples with simultaneous max bands over the RR contrasts in each panel and read. Point concordances below are descriptive.

### Which correct heads must a challenge preserve?

| Exposed panel | Correct first | Miss at 2–15 | Same formula | Same formula and route | Rank 2 / 3–5 / 6–15 within these | Oracle RR in this subset |
|---|---:|---:|---:|---:|---:|---:|
| W1 | 584 | 178 | 174 | 86 | 35 / 30 / 21 | .07133 |
| H1 | 70 | 52 | 51 | 35 | 8 / 13 / 14 | .16699 |
| NP500 | 385 | 89 | 80 | 61 | 25 / 25 / 11 | .07952 |

A route here is member and unwritten versus everything else. Of the W1 86, 68 have member truths. H1 and NP500 have member truths throughout this subset. The W1 mixed-origin remainder is material. Among same-formula misses there are 24 moves to member and 64 away from member. First available alternative of the opposite origin covers 15 and 42 but risks 132 and 449 correct heads. Its total clairvoyant gain .0256 assumes zero spoil. W1 weighted cross-family swaps from this first alternative yield +.00045 rank-gap-only, +.00172 [−.00227,.00571] including archived engines, +.00102 including new readers, +.00133 including structure. Opposite-origin H1 and NP500 misses are all moves to member (16 and 19). No correct nonmember head is at risk in this exact same-formula first-opposite intervention there. Assessing unrestricted source shifts on these two panels invites selection bias.

### Distinguishing informative pairs

Give one signed vote each to E2E v2, TreeCross (sign of two variants) and Forward (sign of three variants). Missing comparisons abstain. The primary match used identical rank, route and gap bands ending .5, 1.5 and 3. Concordance measures how often a true challenger's vote exceeds that of an alternative at a correct head, ties half, averaged per true challenger. Primary summed concordance .598/.769/.532 on 85/35/61 matched. Supplement requires both rows observed on all six tapes and up to ten nearest correct-head examples within .5 incumbent log-score units, rank and route exact.

| Signal | W1 52 | H1 22 | NP500 51 |
|---|---:|---:|---:|
| Negative incumbent gap | .576 | .445 | .504 |
| E2E | .557 | .620 | .508 |
| TreeCross | .604 | .605 | .543 |
| Forward | .490 | .706 | .555 |
| Sum of three | .590 | .747 | .555 |
| S2 | .608 | .553 | .489 |
| Prior | .520 | .297 | .551 |
| Grounded + retrieval vote | .505 | .617 | .404 |
| Single-cut strong peak count | .481 | .466 | .513 |

H1 preferentially rewards physical disagreement with the prior. Requiring sum ≥2 and prior favoring the incumbent repairs 5 H1 and spoils 2, but 3/47 W1 and 5/34 NP500. The sum ≥2 alone repairs/spoils 7/55, 6/2 and 6/44. At gap ≤1 the same trigger repairs/spoils 4/3, 2/0 and 2/0, with RR +.00008 [−.00642,.00659], +.00758 [−.01214,.02729] and +.00200 [−.00330,.00730]. Six of these eight rescues are runners-up. This small pattern is exploratory among many tested rules. No trigger repairs >5% of eligible misses while spoiling ≤2% of correct heads on all three.

Fitting on the other two panels uses one training row for each informative pair, so correct heads with many eligible alternatives contribute several times. Pair NLL for base, legacy, plus new and plus K1 structural interactions was .1056/.1079/.1096/.1213 W1, .4771/.4600/.4638/.4705 H1 and .1408/.1383/.1409/.1456 NP500. Full models at odds >1 repair/spoil 9/30, 1/0, 1/6, yielding −.01440 [−.02694,−.00186], +.00325 [−.00861,.01511], −.00567 [−.01652,.00519]. Direct cross-panel odds appear poorly transportable. Different raw S2 and reader scales motivated sign-based controls. Censoring, unequal training exposures and source selection remain.

### Chemistry of the same-formula same-origin misses

The median atom environment multiset Dice was 1/.952/1. Exact multiset equality occurred 45/86, 15/35 and 36/61. This descriptor ignores adjacency beyond packed atom fields. Median bridge-side mass Dice rounded to .001 Da was .938/.929/.952. Matching compares complete measured bags with scan-total normalization and no charge-site inference. A strong peak reaches 10% of its scan base. Signatures summarize multiplicities of directed endpoint field pairs capable of matching each measured peak. Two-boundary products keep the unordered pair of directed end groups together. Hashes omit hydrogen shift identity and distal connectivity, and use 64-bit multiset sums. Nominal protonation ignores adduct retention. No physical proof of a fragment follows from mass match alone.

| Diagnostic | W1 86 | H1 35 | NP500 61 |
|---|---:|---:|---:|
| No strong single-cut exclusive on either side | 65 | 29 | 53 |
| Same count restricted to runner-ups | 29/35 | 8/8 | 24/25 |
| Different shared-peak signature, one → up to two cuts | 31 → 64 | 19 → 29 | 22 → 40 |
| Median truth intensity covered | .152 → .353 | .143 → .337 | .051 → .203 |
| Identical observed signatures, one → up to two | 45 → 15 | 14 → 6 | 37 → 18 |
| Still identical on all strong peaks, up to two cuts | 41 | 10 | 31 |
| More vs fewer strong exclusives for truth, up to two | 8 vs 16 | 8 vs 6 | 4 vs 9 |
| More vs less total explained intensity for truth, up to two | 18 vs 29 | 13 vs 9 | 10 vs 25 |

Of the 45/14/37 originally indistinguishable pairs, 34/7/29 stay indistinguishable on strong peaks after adding central and cyclic products. Median fractions of intensity unexplained by both remain .547/.645/.729. Under primary rank-gap matching, signed two-cut explained intensity concordance .444/.580/.465. The supplemental K2 forecasts hold for changed signatures and strong exclusive advantage. The original >40% K1 shared difference forecast cleared only on H1. K2 expands observed path differences, especially among weak ions. Counting additional coverage alone often favors a wrong alternative. The loss for ignoring all but strong peak signatures, among same-origin misses with identical strong signatures, is .0300/.0456/.0402 in oracle RR. Other signals can still distinguish these.

**Next decision.** Train paired likelihood ratios on rank-gap matched real opponents and correct heads, balancing each owner and restoring natural deployment odds. Require a separate background model for unmatched intensity. Preserve charge-retaining vs lost endpoint identities jointly, multiplicity, and branch competition for each common product ion at each energy. Align the two candidate explanations by measured product first and predict differences in abundance including weak measurements. Test against the family consensus at the same v13 margin, and against removing weak peaks or exchanging which endpoints belong to the same path while retaining product mass and multiplicity. A useful intermediate target is >.65 conditional concordance on every exposed panel and >.02 incremental all-owner RR on held families with ≤2% correct-head spoil. This is a design target for the next model, not an estimate of leaderboard gain.

### Archive

In order, run scripts.discovery.head_contest separately on w1/h1/np500 then head_contest_grade, head_contest_check and head_contest_two on each panel. The three input receipts pin evidence before the pair grade, with incumbent ranks and family IDs for the offline judge. Primary grade digest 6fc87885ccf5c89b57b88109dd4dbe3b9e9076488cc5fa09a979d071b352bacb, supplement f9e6a5355485031e68d78e3cac8eb09e07da1f4c8ca2f6b81e1420ca60f042b7. Input CPU seconds 11.85/11.66/18.04, peak RSS GiB 1.61/2.59/2.99, sampled anonymous 1.11/1.04/1.49 including staged inputs, peak total with file cache 4.61 on NP500. Grade and supplement 5.03/5.56 CPU-s, 1.04/1.03 GiB RSS, .59/.58 GiB anonymous. K2 8.62/6.45/7.15 CPU-s, 1.54/1.21/1.28 GiB RSS, ≤.94 anonymous. Fixtures 41511/23/36 including both cut orientations and exact two-position exchange passed. No GPU.
