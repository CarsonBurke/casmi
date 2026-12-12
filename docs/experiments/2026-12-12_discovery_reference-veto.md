---
date: 2026-12-12
line: discovery
arm: reference-veto
status: completed
result: "41151 on 845 exposed W1, v13 already first on all 25 eligible true references. .04 promotion −.02322 simultaneous 95% [−.03966,−.00677]. Negative only +.00037 [−.00039,+.00112], ceiling from perfect rejections +.00740."
topics: library-matching, kaggle-serving, shortcut-leakage, inverse
code: scripts/discovery/reference_veto.py
scratch: data/tmp/discovery_reference_veto_20261212/
---

## 2026-12-12 · Can low independent agreement reject a v13 leader?

Search for v13 library and reference override found [the archived v13 audit](../v13-capability-audit-2026-12-11.md), [stack knockout](2026-12-05_audit_stack-knockout-s2-dissection.md), [C1 matcher](2026-12-04_c1-matcher_bag-graph-v4.md) and [41102](2026-12-12_discovery_reference-v13.md). No same-inventory negative-only independent reference assault on v13's archived offers found. [Library claim](../ideas/in-context-library.md). Test whether the reference channel can reveal a v13 error when the candidate's real measurement fails to resemble the query, rather than promoting dangerous positive hits blindly. An absence of matching measurements for a key without a comparator is uninformative.

Test only the exposed historical 845, all 421k offers of ship_raw. Reference scans from 41077 historical admission only, no new inventory, donors or query outcomes. Use every available same-mode scan within 10 ppm after copy veto across the whole candidate identity, hashing issuance before outcome read. Evaluate all signed archive positions with their native log mixture scores, ties fixed by existing order. Compare to exactly reproduced v13. Test .04 uniform and product positive evidence as in 41096, and negative only, positive only and signed bounded half log-likelihood ratio (39210, no prior subtraction, clip the update to ±2 nats to limit reuse of measurement evidence already in Stage A). Require at least one adduct match for negative evidence. No update outside measured channels. Upper bounds: perfect measured-key promotion preserving all other orders, perfect removal of wrong measured keys, either decision. Include every zero, no promoted model. Quantify weighted RR@25 by paired 8,192 family draws simultaneous over five treatments, inspect the C1/non-C1 balance and harm. Prediction: <.005 oracle promotion, <.010 oracle rejection overall. Negative evidence is more likely to help on C2 but v13 itself already contains library similarity. Expect no >.002 benefit and uniform promotion harmful.

Costs 2 CPUs 7 GiB 78s, .006 CPU-h, 3 GiB RSS and 1.4 GiB anonymous vs 41096 16 CPU-s and 2.38 GiB RSS across both panels. Restore archived slates directly and use 41077 address cache and imported physical arrays. Grade 2 CPUs 4 GiB 46s, .003 CPU-h, 1.3 GiB RSS and ~.9 GiB anonymous vs ~.6 GiB imports, 8,192 family draws and ledger check. No GPU.

### 2026-12-12 · Control and unit checks

41144 [sealed](../../data/tmp/discovery_reference_veto_20261212/release.json) 9f921a10. 421,417 original positions, 3,854 query-key contacts before veto. 8.96 process CPU-s, 2.27 GiB RSS/.88 anonymous. The now warm address and nomination sequence needed about half the CPU forecast. Separate synthetic tests check clipping, adduct requirements and unchanged noncontacts. One CPU 2 GiB 24s .002 CPU-h vs 41093 .0013 and .55 GiB anonymous.

### 2026-12-12 · Independent nomination saturated

41151 [grade](../../data/tmp/discovery_reference_veto_20261212/grade.json) d3b10df8, 5.97 process CPU-s, 1.09 GiB RSS/.61 anonymous. 41152 tests/test_reference_veto.py two passed 6.64s/.63 anonymous. 24 vetoes, 3,830 admissible query-key contacts from 29,534 pairs. Exact order and owner credit restored to archived v13 on every query. All 25 eligible true contacts already first. Another 26 leaders have admissible measurements but are wrong. Under perfect removal of every wrong measured identity, the latter 26 gain .30368 → .55552. Do not interpret absence as a contradiction. A production donor inventory and a new source mixture can have very different error rates.

|Treatment|weighted RR@25|simultaneous 95% change|48 C1|559 C2|238 C3|
|---|---:|---:|---:|---:|---:|
|v13|.780506|—|.90909|.78838|.68181|
|uniform|.757289|[−.03966,−.00677]|.88825|.76424|.66231|
|product|.778285|[−.00474,+.00030]|.90909|.78614|.67869|
|negative only|.780871|[−.00039,+.00112]|.90909|.78844|.68391|
|positive only|.769777|[−.02380,+.00234]|.89867|.77673|.67575|
|signed|.770141|[−.02337,+.00265]|.89867|.77679|.67785|
|perfect rejection|.787903|oracle|.91293|.79457|.69709|

Negative only improved two C2 and one C3, no harms, one leader changed in that set. The largest gain came from one C3. Effective support is too small to justify a deployed correction. A measured identity provides no direct promotion upside in this assay. v13 receives analogous evidence internally, and this is an exposed archive. The archive cannot isolate what v13 learned from references, nor rule out substantial improvement on other spectra by modeling other molecules' responses.
