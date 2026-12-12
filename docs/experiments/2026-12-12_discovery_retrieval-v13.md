---
date: 2026-12-12
line: discovery
arm: retrieval-v13
status: completed
result: "41123 W1 845 mixed RR@25 v13 .78051, +.25 Duplex .77408 (−.00643 simultaneous [−.01313,.00028]). 41138 portable 421417 exact scores."
topics: inverse, kaggle-serving, dev-panels
code: scripts/discovery/retrieval_v13.py
scratch: data/tmp/discovery_retrieval_v13_20261212/
---

## 2026-12-12: Independent Duplex evidence on the complete archived v13 release

Records find 421,417 and v13 slates identified [archived decision](2026-12-11_discovery_v13-weights.md), [row exposures](2026-12-11_discovery_release-features.md) and [the v13 launcher](2026-12-04_v13_v8contract-cleanlib.md). [40944](2026-12-12_discovery_retrieval-production.md) froze all 845 diagnostic query vectors without labels. [40984](2026-12-12_discovery_duplex-regate.md) no clear history scalar gain from Duplex, but strengthened native retrieval. Apply this likelihood on the W1 archived v13 full 421,417 offers over 845 queries, including every hypothesis using its exact literal fingerprint, and test independent evidence after v13's source and general decision. Never use ground truth to retrieve, project, price, gate or choose a candidate. Keep all v13 W1 and Duplex production exposure limitations, including possible training exposure. This panel cannot estimate public performance.

Preregister raw slopes 0, .125, .25 primary, .5 and 1 additive per native logit, and native alone. No normalization necessary beyond per-query shift for rank. Evaluate exact v13 historical RR@25 and paired family bands over these comparisons, mixing .85/.15 as before. Preserve all 845 owners and test C2 natural products, C3 natural products and training/source-contact strata used by the v13 audit. Predict .25 gives +.006 mixed and +.010 C2 NP but loses −.008 C3 NP, raw standalone worse. Report full rank and support. Do not use v13 oracle or other panel. Portable integration separate from diagnostic.

Read only qid and uid from archived ledger for mapping and archived ship_raw qid, ik14, smiles for feature projection. No grade or rank join until frozen prices. Use shared exact-drawing caches for Morgan2 and counts, unique strings once. Profile source resolution on actual distinct W1 literals with both indexes and compare to previous releases. cpujob 2 CPUs 4 GiB 49s .005 CPU-h 1.8 GiB RSS vs 100–300 MB table read and two sparse index probes, 2s imports/.45 GiB. Profile packed lookup subset of first 8,192 distinct literals if hits available, record RSS vs expected. If partial coverage, explicitly cost append of uncovered owner-independent features. Full pack floor 486 MB publication, 2x distinct CSR gather across 421k, expect .02 CPU-h, 2.5 GiB RSS. GPU issue floor 809 MB state and FP32 authentication, ≤422k codes and 845 owners, ~1s projection, budget after measured profile. No Kaggle actions.

### 2026-12-12: 41097 lookup profile

412,999 unique among 421,417. Shared Morgan2 hits 393,627, count hits 401,795. Literal lookup 2.05/9.23s, cold random packing on first 8,192 2.50/2.90s, profile 4.96 CPU-s 3.71 GiB mapped RSS/.65 anonymous. Naive gather would spend up to ~270s in page faults. Instead prefetch disjoint exact spans, gather in row order, omit unneeded count values, and verify output via the original signed encoder on 256 literals. Fill only cache misses via standard store APIs. 19,372 short and 11,204 long misses. Profile including standard persistent append via cpujob 4 CPUs 7 GiB 105s .025 CPU-h 4.5 GiB mapped RSS vs lookup ~12s + processing ~30k structures, 3.71 GiB process maps. Full estimate ~20–60s and 4.5 GiB mapped RSS dependent on cold cache position.

### 2026-12-12: 41104 exact CSR prefetch profile

Both stores now resolve all 412,999 literals. [Gather](../../scripts/discovery/retrieval_v13_bits.py) .318/.172s on 8,192, both channels match original 256. 5.85 CPU-s, 3.77 GiB process RSS. Two resolver calls including missing preparation took 4.76/11.76s, projected .49*50.4s sparse gather plus 16.5s lookup, 5s publication. Full cpujob 4 CPUs 7 GiB 86s, .021 CPU-h, 4.6 GiB RSS, 476 MB output. GPU signed issuance uses [40944](2026-12-12_discovery_retrieval-production.md) history coefficients and full production state. 2 CPUs 4 GiB host 5 GiB device 29s .003 CPU-h 8–15 GPU-s, 2.9 GiB RSS vs 1.3 GB authenticated files plus ~1s live scoring and ~4s imports. Include real first fixed tile measurement with no duplicate full sweep.

### 2026-12-12: 41112 pack, 41119 signed prices, grade specification

[Unique packed drawings](../../data/tmp/discovery_retrieval_v13_20261212/pack/receipt.json) ace69f8325d6d0025a529e6c731e2b63ce90f63701b2c559b65c821ff4227157. 1.70/3.71s packed lookup, 8.00 CPU-s and 4.16 GiB mapped RSS/.73 anonymous. Counts had 412,999 complete hits after 41104. [Prices](../../data/tmp/discovery_retrieval_v13_20261212/issue/receipt.json) f1cc2d87680b2bcf755afb0fa4afb0f611373bc5e1bfc234dc30a56942ab177a all 421,417 in 2.08s including first .58s, 6.63 CPU-s 2.32 GiB RSS/1.25 anonymous and 2.27 GiB device. Exact raw historical axis and 845 signed 40944 vectors. [Grade](../../scripts/discovery/retrieval_v13_grade.py) cpujob 2 CPUs 4 GiB 36s .003 CPU-h ~1.9 GiB RSS vs ~3s imports/reads, .7 GiB tables and .45 GiB imports, six ordered permutations and family bootstrap. Require exact archival answer support (824), all baseline RR and exposure strata.

### 2026-12-12: 41120 support distinction before grades

The 824 count comes from historical_exposure_decision.fit_masks on the original training offers. The actual raw-window support check fired before reading any outcomes. Count exact unique hits using saved mk as in v13_weights and require exact agreement on all 845 archived RR values including zeros, preserving the same denoms and preprocessing. Repeat under unchanged resources.

### 2026-12-12: 41123 complete historical grade and portable verification

[Grade](../../data/tmp/discovery_retrieval_v13_20261212/grade.json) af81ee025e1e5bc66a6270b996d43fcc1ad137da645a952a9e2d857c8ef2e254. 792 targets present over 845 after raw window restriction, 845/845 baseline RR exact. Mixed .780506 v13, +.125 native .779475, +.25 .774080 (−.00643 [−.01313,.00028] simultaneous), +.5 .752625, +1 .683346, native alone .166142. C2 (pool=np 70) −.01071, C3 (pool=np 97) −.00704 and C3 (pool=e180 141) +.01030 at .25. Do not add unconditionally. 6.52 CPU-s, 1.27 GiB RSS and .78 anonymous.

Build [standalone provider](../../scripts/discovery/retrieval_v13_provider.py) preserving the pinned projection and candidate lookup. Return just native scores, make no decision change in this test. Abstain for owners lacking an eligible scan or with any unusable drawings. Require exact sparse recovery on 845 and 400 raw rosters and current 41119 prices to tolerance 2e−5 absolute + 1e−6 relative on 421,417 held archived offers via signed W1 pack, fresh hypotheses require no database identifiers. CPU source generation, compile and sparse projection via cpujob 2 CPUs 4 GiB 45s, .005 CPU-h 1.6 GiB RSS vs .45 GiB imports and ~4s JIT. Real GPU verifier via gpuscope 2 CPUs 5 GiB host 5 GiB device 44s .005 CPU-h 13–26 GPU-s 3GiB RSS vs 41119 ~6s and raw JIT plus 1.3 GB authentication. Original pinned image rehearsal delegated to portable. No push.

### 2026-12-12: 41134 exact acquisition projection

[Generated provider](../../data/tmp/discovery_retrieval_v13_20261212/discovery_provider.py) 6adf33b242966dfa07578df7ac7bdd58e63372766bcc3f94bd7629b60bf967c9. 845/400 rosters 384,015/217,333 sparse cells exact after reversing qid order. 5.74 CPU-s, 1.13 GiB RSS/.64 anonymous. Exercise same source directly with local frozen v13 imports on archived H1 raw and queries, cpujob 2 CPUs 4 GiB 34s .004 CPU-h 1.2 GiB RSS vs 5.7 CPU-s and 1.13 GiB measured.

### 2026-12-12: 41135 query roster and 41136 frozen imports

The standalone source passed with archived v13 imports on H1 154 queries and 71,706 sparse coordinates. 41135 verifier constructed the query map from surviving offer rows, omitting the 25 questions with no offers. Use the full label-free ledger columns (qid, uid) as the source, same as 41112. No change to provider, prices or denoms. Retry with same resources.

### 2026-12-12: 41138 frozen verifier

All 421,417 raw scores exactly matched under the generated standalone provider. Maximum absolute difference 0. 9.80 CPU-s 2.61 GiB RSS/1.50 anonymous. See [source preservation](2026-12-12_discovery_v13-source-impact.md) for the independent channel diagnosis.
