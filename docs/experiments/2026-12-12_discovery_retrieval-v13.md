---
date: 2026-12-12
line: discovery
arm: retrieval-v13
status: running
result: unknown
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
