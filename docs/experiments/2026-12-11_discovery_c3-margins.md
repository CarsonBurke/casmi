---
date: 2026-12-11
line: discovery
arm: c3-margins
status: completed
result: "43 shared NP misses average −3.11 inherited rank and gap vs −2.59 total. Source intercepts cost 2.62 logits on 32 writer-only losses. Removing catalogue or hybrid recovers 36 NP firsts each but loses 208 or 136 member firsts."
topics: eval-protocol, catalogue-prior, neural-ranker, writer
code: scripts/discovery/c3_margins.py
---

## 2026-12-11 · What bought the winning margin on the 104 same-formula losses and 32 writer-only rescues?

[37623](2026-12-11_discovery_c3-survival.md) found 32 V5-only masked answers, all below first, and 104 retained losses to an alternative of the answer slot's formula. [36183](2026-12-11_discovery_choice.md) and [36562/36587](2026-12-11_discovery_inverse-mechanism.md) compared Global against Direct, using Global's strongest wrong key or crossings between those policies. [Anchored writer](2026-12-11_discovery_anchored-writer.md) had only three writer-only positives after holding Enveda out, and [leader channel](2026-12-11_discovery_leader-channel.md) transferred poorly to PUB. [The NP audit](2026-12-11_discovery_np-structures.md) identified structural proximity among v13 rescues and damage from unconditional promotion. [37213](2026-12-11_v34_prior-limits.md) allocated aggregate RR between upstream terms and [37272](2026-12-11_v35_pooled-terms.md) studied 26 switches by a different model. Records search found no matching joint allocation on these Direct rivals. Use exact signed [prior terms](2026-12-11_v34_slate-prior.md) for the 845 published development questions only.

### Protocol and predictions

Reproduce the [37485](2026-12-11_discovery_system-grade.md) Direct ranking for all owners before opening answers. Verify the 16 weighted terms and empty-writer fallback against the signed slot totals, fixed panel fold assignment, frozen weights, and documented feature availability. Focus on panel Direct. Check the same pairs under the already published leave-library packet to locate sensitivity to the choice-layer fit. No new score training, owner selection, tuning or price search. Exclude no owners from RR, including missing answers, from either 607 members or 238 masked. Unscored owners cannot supply a margin. No outside outcomes, held owners or raw replay. Report aggregate diagnostics only.

For a retained answer, use answer minus highest ranked wrong key, ties resolved as issued. For losses this is exactly the winning key. Partition the Direct logit into inherited search rank and gap, writer or shared intercept, corresponding native rank, all inverse terms including origin interactions, and measured physics including shared evidence. Fallback carries the original raw search score when the entire writer list is empty. Writer-only keys have neither a search score nor measured search physics. Count structural zeros separately from measured equality to the best. Split rank, gap and raw fallback additively using the four-factor order-average over complete upstream search rankings at fixed retained support. C is catalogue log prior, G generated log prior including the seed term, H hybrid channel, L upstream likelihood. Preserve the all-tied reference and use the archived raw endpoint even if a recomputed total changes a rank. Check the 16-corner reconstruction and write the maximum discrepancy.

For each group, report signed average logit contributions and term removal on all slots. For an upstream removal recompute the relevant rank and gap corner with all raw competitors. Count strict reversals versus the original rival and outright leads separately under casmi.metric tolerance. Also show expected top-one and RR25 effects on all 607 members, NP members, and the 238 masked. Include v13 raw proxy success, RR deficit and margin breakdown among its wins. These are conditional mechanical effects. Neither winner-conditioned effects nor fixed-support term deletions prove a trainable improvement. Do not tune, select, promote or submit an intervention. Predict the writer-only source intercept costs more than the measured inverse contribution in over half those contests, and more NP than Enveda shared losses change winner under a search-side removal. Predict catalogue removal damages at least twice as many member leaders as masked leaders recovered, and that flipping the original rival overstates full top-one recovery.

Budget two CPUs via cpujob, zero GPU. Synthetic tests 3G cap 34s, .6 CPU-s and .2 GiB RSS import floor, expected 2–7 CPU-s (.002 CPU-h) and .55 GiB. Main audit 4G cap 49s. Minimum one authenticated projection, sixteen 419k-row reductions and 34,615-slot fixed decisions per intervention, ~1.7 CPU-s, .52 GiB RSS given 37213 and 37272. Estimate 3–12 CPU-s (.0034 CPU-h), 1.05 GiB RSS and .76 GiB anonymous. Save one aggregate receipt under data/tmp/discovery_c3_margins_20261211/.

### 2026-12-11 · Published Direct comparisons

37677 [aggregate](../../data/tmp/discovery_c3_margins_20261211/receipt.json) SHA256 `efac61a685faed6424d9275d2b5758144517b6b61f229f7510290fe260d7d6c8`. [Audit](../../scripts/discovery/c3_margins.py) verified 419,395 primary drawing scores, 419,280 distinct search keys, both Direct issue orders over all 34,615 retained slots and panel mixed MRR .78720887. Full endpoint discrepancy 3.56e−15. Signed folds, proposal and independently reconstructed inverse columns agreed. CPU 3.298 s, .877 GiB peak RSS and .664 GiB anonymous. 37675 [six tests](../../tests/test_discovery_c3_margins.py) passed in .31 pytest seconds. Queue sampler had only one second for fixtures, its .01 GB peak is a lower bound.

| Answer subset among original masked losses | n | Total mean margin | Search rank and gap | Source intercepts | V5 rank | Inverse | Physics |
|---|---:|---:|---:|---:|---:|---:|---:|
| Same formula | 104 | −2.78 | −1.85 | −.64 | −.30 | −.05 | +.06 |
| Same formula NP | 54 | −2.76 | −2.80 | +.10 | −.12 | +.02 | +.05 |
| Same formula Enveda | 50 | −2.80 | −.82 | −1.44 | −.49 | −.14 | +.08 |
| Shared NP | 43 | −2.59 | −3.11 | +.42 | −.07 | +.13 | +.05 |
| V5 only | 32 | −3.78 | +.11 | −2.62 | −1.04 | −.37 | +.14 |
| NP with v13 ahead, retained | 46 | −2.86 | −2.93 | +.15 | −.15 | +.02 | +.05 |

Rows overlap. Formula compares original Direct slots, with search drawing precedence. All 43 shared NP losses have both lower inherited search rank and larger inherited gap. Their average contributions are −.70 and −2.41 respectively. Splitting the −3.11 across complete upstream rankings gives C −4.45, G +4.39, H −3.00, L −.06, tied reference zero. C and H each oppose 42 answers and G favors all 43. Among v13's 54 NP wins only 46 are retained here. C and H each oppose 45 of these 46. On the full 104 same-formula losses Direct scores .2994 against v13 raw .6056. Replacing the panel coefficients by the signed leave-library coefficients recovers just one first place there.

All 32 writer-only answers have a missing physical input. Their observed zeros bear no information about spectral match. The winning keys all have measured E, 18 at the observed maximum and 14 below it. The +.14 mean physical margin comes from rival penalties. Separately, the single owner without a writer list uses raw fallback across 25 slots. In the ordinary Direct calculation 10,385 slots lack search physics, 855 attain measured E maxima and 23,350 fall below those maxima. The writer-only indicator costs −1.77 on average, and 15 rivals receive the shared indicator bonus (−.86 across 32). Their combined source cost exceeds absolute inverse contribution in 31/32 contests. The native V5 rank term after rival credit costs another −1.04. Inherited upstream L allocates −3.04 here entirely through the alternatives, offset by +1.95 tied reference and +1.21 across C,G,H. This attribution is sensitive to the chosen zero point.

| Delete one block at frozen support | NP pairs reversed / new firsts | Enveda pairs reversed / new firsts | Member firsts gained / lost | Member Δ MRR | Masked NP Δ | Masked Enveda Δ | .85/.15 Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Catalogue C | 42 / 36 | 2 / 1 | 5 / 208 | −.25612 | +.23639 | +.00649 | −.20268 |
| Generated G | 2 / 0 | 11 / 8 | 9 / 1 | +.01120 | −.34732 | −.05153 | −.01629 |
| Hybrid H | 39 / 36 | 7 / 5 | 0 / 136 | −.16051 | +.24503 | +.02648 | −.11910 |
| Upstream L | 1 / 1 | 25 / 14 | 13 / 142 | −.15470 | −.13901 | −.00422 | −.14037 |
| Writer-only indicator | 0 / 0 | 5 / 5 | 0 / 19 | −.02174 | −.00572 | +.04049 | −.01523 |
| Direct inverse | 0 / 0 | 1 / 1 | 3 / 6 | −.00508 | −.02600 | −.00064 | −.00596 |
| Direct physics | 2 / 2 | 0 / 0 | 5 / 3 | +.00025 | +.01114 | −.00724 | +.00025 |

The intervention cases overlap. C removal loses 62 of the 96 correct firsts on 99 NP members. H removal loses 13. [37237](2026-12-11_v34_prior-limits.md) found H nearly constant within owner and channel, averaging a −3.183 generated price relative to catalogue before rank transformation. Deleting upstream L lets 21 writer-only answers pass the old leader, yet only ten reach first. None reaches first on deleting Direct's inverse or physics alone. These are conditional score mechanisms, with rival changes in the frozen menu. They provide no evidence for a safe global discount.

### 2026-12-11 · Registered intersection check

The two counts of 36 NP answers newly first on C and H removal could be identical or hide different losses. Reuse the same published 845, three single-term corners C,H,L and writer-only indicator deletion. Measure intersections of previously registered reversals and strict first changes conditioned on the original winner, without ever combining interventions into a score. Check against 37677 totals. Predict at least 28 of the NP recoveries overlap, more than 90 original member leaders would fall under either deletion separately, and fewer than five V5-only strict recoveries coincide between indicator and L removal. Archive only aggregate intersections. No new policy, labels or outcome selection. CPUjob two CPUs 3G cap 27s. 37677 with all 16 subsets took 3.30 CPU-s. Predict 1.5–5 CPU-s (.0014 CPU-h), .90 GiB RSS, .66 GiB anonymous, floor 1.3 CPU-s and .56 GiB RSS for the same verified table joins and three reductions. Synthetic disjointness and coverage checked in the same command ahead of the read.

### 2026-12-11 · Intersection result

37710 [intersections](../../data/tmp/discovery_c3_margins_20261211/intersections.json), SHA256 `b7716c9f20a24c1f04a85f166eb2cc19087e55c66313b86d501f4ea0d06e9524`. [The check](../../scripts/discovery/c3_margins_overlap.py) matched every 37677 marginal examined, including full-slate controls and ties. CPU 1.699 s, .889 GiB peak RSS and .688 GiB anonymous, slightly above .66 GiB predicted. The authenticated joins dominate memory. The second projection computes just three upstream reductions.

| Starting group | Event | Catalogue removal only | Hybrid removal only | Both separately | Neither |
|---|---|---:|---:|---:|---:|
| 56 retained NP losses | Reaches first | 3 | 3 | 33 | 17 |
| 43 shared NP losses | Reaches first | 3 | 3 | 27 | 10 |
| 46 retained NP v13 wins | Reaches first | 3 | 2 | 26 | 15 |
| 32 V5-only losses | Reaches first | 0 | 0 | 0 | 32 |
| 462 member firsts | Loses strict first | 133 | 61 | 75 | 193 |
| 96 NP member firsts | Loses strict first | 49 | 0 | 13 | 34 |

The NP rescues overlap as predicted. The prediction of more than 90 common member losses was high. Just 75 shared that sensitivity. For the separate comparison of the writer-only indicator and upstream likelihood removals, four of 32 V5-only losses reach first in both, one only after indicator removal, six only after likelihood removal, and 21 in neither. Six member firsts are lost in both, 13 and 136 separately. These two failure populations would call for different evidence. Shared NP needs to distinguish the particular catalogue leader from a generated rival under a large inherited search gap. A V5-only drawing lacks a measured search likelihood entirely. No combined score was evaluated.
