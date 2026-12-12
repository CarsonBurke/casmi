---
date: 2026-12-12
line: discovery
arm: isolation-derivatives
status: completed
result: "42110 new derivative reach 90 vs 109 of 3000 at 8 seeds (−.00633 [−.01478,.00212]), 246 vs 258 at 64. Matching change alone 115, 260. 42111 alias sensitivity 88 vs 108, 244 vs 254 of 2989."
topics: np-chemistry, catalogue-prior, generation, analogs
code: scripts/discovery/isolation_derivatives*.py
scratch: data/tmp/discovery_isolation_derivatives_20261212/
---

## 2026-12-12: isolation-derivatives (discovery)

Search future-isolation, derivative arrival, transform rate, partial structure, homologue and 42089. [Older temporal grammar](2026-11-19_legacy_toy-grammar.md) estimates a global rate of transformations among known molecules. [41604](2026-12-12_discovery_bio-position.md) entailed very little support for repeat observation at precisely the same site. [42089](2026-12-12_discovery_isolation-forecast.md) has 437 distinct first-report targets reachable through dated 2014 parents. Interim occurrence forecasting at the parent itself did not consistently help. Test [future discoveries](../ideas/future-isolation.md) as **the appearance of an adjacent structure**. Within a series, what is the arrival intensity of new identities and what changes relative to the seed can reach them? Only historical public chemistry in the estimator. No supervised learner sees future or measured molecules. A historical formula can be in the inventory before it is needed. No private data, promotion, vendor data, registration dates or network.

On the exact 2014 shelf used in 42089, take distinct public temporal-world cuts of earlier LOTUS seeds only. Require metric and physical keys outside the 41333 mask. Use the existing canonical stereo-free tautomer graph, with metric alias collapse across neighbors. Link two reported compounds by a common preserved marked core retaining ≥half each and ≥6 heavy atoms with differing substituents (including H), the same bare core and identical removed branch (positional), or whole-molecule equal element graph with bond order erased (redox). Remove self and duplicates. Date every neighbor by its earliest eligible LOTUS year through 2014. A recent year of discovery means only the first proxy year in this filtered history. Episodic activity in a chemical series could continue in related publications even if the seed itself never recurs.

For each distinct seed count d adjacent keys. Static series score 1+d. Dynamic score a = (1+sum_j w_j)/(4+age in effective years since earliest report in the series). Exponential weight w=2^((year−2014)/4), dropping one earliest arrival as the opener. Index dose by calendar years with the same kernel as arrivals. Main hypothesis combine this series arrival rate with earlier relative evidence specifically for the mass edit. For mass increment delta, let b equal the discounted number of distinct neighbors whose formula changes by delta (within .003 Da). Use a × (1+b)^.5. Secondary series a, delta-specific 1+b, static series 1+d and geometric blend of main with article count. Fixed count and 42089 mixture controls. No fitted shared parameters. When an earlier graph cannot be matched, neutral series with d=0 and own date. Earlier publications are a censored observation process. Reporting opportunity and sample availability cannot be equated.

Reproduce the 42089 purchase decisions exactly for both controls. Grade equal budgets 8/64 seed expansions per query on all 3000 public historical first-report targets (including 2792 with fully dated confirmation) and retain unreachable at zero. Use exactly the same earlier mass inventory and cached forward-verified edges. Compare distinct coverage indicators to count with paired simultaneous 95% by target composition proxy (monoisotopic mass rounded .001 Da) across scores and budgets. Grouping does not account for all publication or related-structure contacts. No identity across budget cuts weighted twice within the same contrast. Predict >+20 distinct covered at 8 and >+10 at 64 from the main mechanism, unclear vs static series. Reach, not ranked products, is the read. Do not deploy without a new measured-input comparison.

First profile 4/32 shards. CPUjob 2 CPUs 4G 39s .004 CPU-h RSS 1.6 GiB/1.1 anonymous vs 41598 .91 anonymous and 1.5 scope CPU-s prefix plus signed rate loading. Full projection 3 CPUs 5G 72s .013 CPU-h 3.3 GiB RSS/2.1 anonymous vs 41599 ~5 CPU-s, ~2.4M projected cuts compacted to active groups and authenticated reads. Search 2 CPUs 3G 48s .004 CPU-h RSS 1.7 GiB/1.1 anonymous vs 42089 .40 scope CPU-s plus all mass channel candidate gathers, exact replay and simultaneous contrasts. Fixtures 1 CPU 2G 30s .002 CPU-h .7 GiB RSS vs imports .55 GiB. Zero GPU.

42101 four-shard profile 7,323 earlier physical keys, 240,677 cuts, 11,069 active directed edges after metric collapse. .77 GiB anonymous/1.26 GiB RSS, 1.51 scope and 6.03 inclusive CPU-s. Continue as registered. Whole-series opener is the earliest first year over self + neighbors, so the rate includes the seed's own discovery when it follows a neighbor. The edit-specific support excludes self at every delta. Redox describes the graph-equivalence feature, no claim of site feasibility.

### 2026-12-12 · 42103 and 42110

42103 released fc0c7916dd78a9ab27193282cbb0a0345a5f89d1b9caca8f063f668f9c491f75 with 59,052 matched seeds, 1,936,393 eligible cuts and 706,631 directed distinct neighbor edges across 49,323 active seeds. 42106 fixture passes (.57 GiB anonymous). 42110 grade 7e263b21df52bf572e79677edef3c0cb0f045800f3bc503ed29f342772294a1e reproduced all 489,725 signed addresses and four historical controls.

| Signal | Physical @8 / @64 among 3000 | Dated subset @8 / @64 among 2792 |
| --- | ---: | ---: |
| Number of prior reports | 109 / 258 | 98 / 229 |
| 42089 recurrence | 97 / 264 | 83 / 237 |
| Series size | 91 / 256 | 85 / 229 |
| Arrival rate | 92 / 251 | 86 / 223 |
| Matching mass delta | 115 / 260 | 102 / 232 |
| Arrival rate × sqrt(delta evidence) | 90 / 246 | 84 / 220 |
| Geometric with number of reports | 91 / 262 | 82 / 233 |

Primary gained 24/52, lost 43/64 at @8/@64 vs article counts, changes −.00633 [−.01478,.00212] and −.00400 [−.01443,.00643] simultaneous over both budgets and eight contrasts, 2,180 target mass bins. The prediction failed at both budgets. Matching shift alone +47/−41 and +49/−47, +.00200 [−.00754,.01154] and +.00067 [−.00867,.01000]. No promotion. 42103/42110 scope CPU-s 4.25/.64 (9.10/5.56 inclusive), RSS 2.04/1.45 GiB, anonymous 1.42/.96. These counts concern distinct physical IK14, the equal budget is min(8 or 64, available seeds), and exhaustive coverage concerns just the cached edges.

### 2026-12-12 · Alias sensitivity before final interpretation

Independent review flags retrospective coverage of 2017 cut cache, uncertainty about missing metric witnesses and physical target duplicates. Public sample key census shows 2,993 distinct metric identities, 14 upstream known flags. Re-evaluate the exact same prices with metric-resolved earlier seed membership only, remove banned metric aliases, canonicalize to one seed per metric by least raw key, and exclude target identities already among dated seeds or globally banned. Choose one target per metric key by least raw key, preserving cached witness IDs. Also report cases lost because of unresolved candidate graph, future sample overlap and count of owners with less than 8/64 seeds. CPUjob 2 CPUs 4G 49s .005 CPU-h RSS 1.9 GiB/1.2 anonymous vs ~.64 CPU-s 42110 plus world key scan, mask verification and one seed pass. Predict unchanged main sign. No exposure to spectra.

42111 sensitivity 01b4d92c4f2428775098c3c6d2094818446efab73077b531c147bb9da73549ab. Of 60,208 physical seeds, 59,052 resolve into the 2017 world, none of those was metric-banned. Keep 58,621 distinct metric keys. Removing 4 earlier-known targets and 7 duplicate metric strings leaves 2,989 queries. Across the original 3,000, 469/1,318 lack enough candidates to fill 8/64 positions on the resolved shelf. Among 2,989 distinct retained target identities counts reach 108/254, main 88/244, delta alone 111/257, recurrence 96/261, static series 89/252. No sign change for the main decision. Historical seed membership is defined by dated observations and graph coverage remains subject to 2017 cache filters. Missing aliases among unresolved seeds cannot be ruled out. 1.35 scope CPU-s, 5.65 inclusive, RSS 1.36 GiB/.86 anonymous. Scratch 10,010,776 bytes.
