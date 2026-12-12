---
date: 2026-12-12
line: discovery
arm: measurement-assignment
status: completed
result: "40019 production-only B4. Assignment .9955 on 462,809 indexed N-bearing pairs, .5379 on 1,318 N-free and .4965 on 1,009 close N-free. One of 912 inactive O-rich N-free has a full matched peer."
topics: inverse, training-recipe, forward-model
code: scripts/discovery/measurement_assignment.py, scripts/discovery/measurement_capacity.py
---

## 2026-12-12: measurement-assignment (discovery)

## 2026-12-12 · Which assignment objective still discriminates?

The [idea](../ideas/measurement-assignment.md) isolates discriminative chemical information using all permutations of equally measured isomers. A model preferring a single public candidate on every acquisition can rank all corresponding assignments correctly. The converse can also fail. For a square matrix of query-by-structure logits, take P as its row softmax. The sum of individual cross-entropies decomposes into two costs, conditional assignment given all structures represented exactly once, and −log permanent(P), the surprise of distinct draws under independent predictions. The former ignores candidate offsets. The latter penalizes collisions, even with near-perfect conditional assignments. Compute the exact former for small balanced acquisition sets, check its derivatives, and measure how much of individual loss both terms explain in actual training supply. Report both terms per acquisition.

Searches for assignment, quartet, shared yield, swap, conditional permutation and 39912 located [27290–92](2026-11-26_codex-shared-yield_quartet-fit.md), where a multiterm reciprocal fit lost individual preferences, [38420](2026-12-12_discovery_join-grade.md), where assignment and joint wins moved in opposite directions, [39912](2026-12-12_discovery_crossfit-mass-reciprocal.md), where many pairs already saturate, and the [assignment audit](2026-12-11_discovery_isomer-exchange.md) with only 72 of 10,340 first mistakes intersecting a close reciprocal candidate. Here the population is the new [B4 production-only group](2026-12-12_discovery_deployment-measurements.md) and its [signed initial proposals](2026-12-12_discovery_deployment-menu.md), including 912 oxygen-rich N-free owners unable to teach an individual positive against one of those offers. See the independent [reach census](2026-12-12_discovery_deployment-reach.md) for indexed ranks.

Use only 39714 authenticated formula, carrier and energy columns, 39735 projection, 39750 full archived physical scores, 39766 menu, 39783 labels and 39810 coverage. Report aggregate diagnostics only. No target-conditioned inference, new fit, protected comparison or model selection. No molecule parsing. Restrict every comparison to different recording and heavy-skeleton components. Count all same-composition pairs, pairs sharing any carrier within source and domain, a known exact collision setting as well, and the strictest group with the entire multiset of these settings identical and observed across all scans. Missing settings cannot establish a match. These fields approximate acquisition compatibility, without asserting exact instrument equivalence. Count alternative supervision for inactive, indexed-pruned, missing, and N-free ≥4 oxygen structures. Count owners without any eligible peers and those with at least two distinct alternative components.

For both indexed peers, use the full native tape and the same physical canonical addresses as the reach census. Keep every comparison and stratify by Morgan r2/2048 Tanimoto ≥.65 from existing caches, absolute reciprocal margin ≤2 raw logit units, and actual wrong first choice against that peer. Report mean directional and simultaneous accuracy, assignment success, and the split of individual cross-entropy. Check how many cheap reciprocal wins still leave at least one individual wrong. Test whether larger matched cycles of size 3–8 retain more surprise than the pair approximation using the same competitors. Exclude repeated components and groups above eight from exact full-set computation and report their coverage. The opportunity counts include those groups. Report a finite census conditional on this reader, with no generalization interval.

Predict the common unrestricted discriminative assignment exceeds .98 on nitrogen-bearing structures but falls below .85 on N-free structures. Under 120 inactive N-free ≥4 oxygen owners have even one distinct peer with matched full settings. Fewer than 15% of indexed N-free first errors trace to an eligible measured peer, and under 5% to a fully matched one. Expect at least half the individual loss on nitrogen-bearing pairs comes from distinctness, and at least 20% on N-free pairs. Low opportunity shifts the priority toward training on singles using physically resolved counterfactual negatives.

CPU only. Fixture checks including gradients and exact permutations use one CPU, 3 GiB and 33 seconds, forecast .0015 CPU-h and .8 GiB RSS vs torch import floor .0005 CPU-h and .45 GiB. Census uses two CPUs, 6 GiB and 59 seconds, forecast .006–.012 CPU-h, 4.3 GiB RSS and 2.2 GiB anonymous. Minimum .003 CPU-h, 3.1 GiB RSS and 1.3 GiB anonymous for authentication, menu and tape bank, cached fingerprints and one pass over compared scores. Reuse signed top positions directly, omit full ordering and full rank calculation, read only needed raw columns and batch assignment layers by group size. No per-owner outputs.

### 2026-12-12 · Exact loss and opportunity tests

39994 passed 10 fixtures, 2.02 pytest seconds and .42 GB sampled anonymous. These compare the two terms and derivatives with direct enumeration, test a candidate-offset counterexample, order invariance across scans, disjointness, missing context and complete multiplicity. Additional pure census cases with explicit wrong winners, missing inventories, repeated components, strict supersets and native score offsets use the same 1 CPU, 3 GiB and 33 second bound, .0015 CPU-h, .9 GiB RSS versus import floor .0007 CPU-h, .5 GiB.

40017 passed four census fixtures in 5.13 pytest seconds, .49 GB sampled anonymous. Use [40012](2026-12-12_discovery_deployment-inverse.md) as the read-only projection of the existing 39783 Morgan targets, digest 015b6bfad620997460f2600c5a778eadcaa69859c64576c79b7fcdaec19b9812. It binds the full 70,662-owner order and first 2,048 bits and avoids repeating any cache gather. Same preregistered scope and cost.

### 2026-12-12 · 40019 measured exchange opportunities

[Aggregate report](../../data/tmp/discovery_measurement_assignment_20261212/capacity.json), b490de222fa32b545873dd8819a75e209e19208fca44737125c025c45cb58560. 7.53 process CPU-s, 3.26 GiB peak RSS, 1.50 GiB sampled anonymous. Reused 40012 and every signed 39750 score by exact physical address. No extra ordering. A matched energy requires one or more finite positive values, all reported values positive and the exact six-slot ordered vector, same adduct, library and domain. A full match additionally requires identical multiplicity at every setting across complete owners. Missing and incomplete settings cannot establish a full match.

| Training supply | Owners | Disjoint exact composition | Also carrier and source | Also one known energy | Entire scan multiset |
|---|---:|---:|---:|---:|---:|
| N-bearing | 67,550 | 56,469 | 52,046 | 49,415 | 26,595 |
| N-free | 3,112 | 1,528 | 1,261 | 94 | 12 |
| N-free ≥4 O | 2,614 | 1,402 | 1,171 | 42 | 6 |
| Inactive N-free ≥4 O | 912 | 631 | 542 | 4 | 1 |
| Absent N-free ≥4 O | 447 | 284 | 260 | 0 | 0 |
| Pruned N-free ≥4 O | 456 | 347 | 282 | 4 | 1 |

An inactive owner has no offered target or no negative. Only 1,372/34,051 wrong indexed first choices on N-bearing owners select any disjoint measured peer, including 539 fully matched. N-free has 16/2,414 such winners, two fully matched. N-free ≥4 O has 11/2,043, one fully matched. The other errors are outside this measured-pair objective. These are opportunities under the designated initial structure model and its exact physical proposals.

| Both indexed | Pairs | Direction | Both correct | Assignment | Individual nats | Conditional | Distinct |
|---|---:|---:|---:|---:|---:|---:|---:|
| N-bearing | 462,809 | .9810 | .9630 | .9955 | .0507 | .0047 | .0460 |
| N-bearing, close | 3,259 | .5999 | .2688 | .6864 | .7047 | .2757 | .4290 |
| N-bearing, peer mistake | 1,354 | .4771 | .0000 | .7533 | 1.1344 | .2562 | .8782 |
| N-free | 1,318 | .5220 | .1783 | .5379 | .7916 | .3692 | .4224 |
| N-free, close | 1,009 | .4945 | .1338 | .4965 | .7729 | .3784 | .3945 |
| N-free, one energy | 68 | .7059 | .4412 | .8382 | .6824 | .2073 | .4751 |
| N-free ≥4 O | 1,218 | .5090 | .1585 | .5213 | .7943 | .3757 | .4185 |

Direction uses half-ties, both multiplies the two directional credits, assignment gives half credit for ties in the sum. A peer mistake pair has at least one endpoint with the peer as incorrect top catalogue offer. Some pairs contribute two such endpoints. A close peer shares ≥.65 Morgan similarity. Ambiguous pairs with reciprocal sum within ±2 include 1,130/1,318 N-free and 4,937/462,809 N-bearing comparisons. These proportions weight each unordered pair once. Repeated formulas contribute more, and close chemistry is far more common among the N-free pairs.

For 3,354 N-bearing full-setting classes of ≥3 members, one had repeated contacts, 407 others a missing index, and 343 more exceeded eight members. Exact computation on 2,603 groups with 10,837 owners cost .02501 assignment and .16167 individual nats per owner. Summing pair terms over all within-class alternatives gave .02564 and .19017 respectively. This difference measures overlapping alternatives and competing cycles together. No N-free class reached three members.

The measurements support training on individual spectra and unmeasured competitors with full positive access. Assignment can be useful on selected N-bearing pairs, with little strict opportunity on the hardest chemistry. Low assignment accuracy on the much larger N-free pool with unmatched exposure could reflect missing energy metadata, chemistry, measurement ambiguity, weak reader training support or hidden label uncertainty. Exposure matching itself selects heavily. No protected, generalization or leaderboard inference follows from this supply census.
