---
date: 2026-12-11
line: discovery
arm: arbiter-issue
status: completed
topics: writer, metric-key, eval-protocol, kaggle-serving, shortcut-leakage
result: "845 cross-fit development queries, both portable arbiters match all 429,665 ordered keys, score errors ≤1.78e−15. Gate vs global changed 9 first places. Unknown-answer mean RR shift bounded by [−.10412,+.11408]."
---

## 2026-12-11: arbiter-issue (discovery)

Can a CPU-only predictor reproduce the informative [global vs gated writer contrast](2026-12-11_discovery_writer-arbitration.md) from the actual proposal lists? The historical contrast is −.00237 [−.00490,+.00003] gate minus global on 845. Its search-only features and ranks should be portable. Search found [older prevalence-sensitive routing](2026-11-27_writer-analog_s2-native-c3-router-replay.md), [transport constraints](2026-12-11_board_transport-envelope.md) and no existing unlabelled rank-change check.

Freeze `src/casmi/v33/writer_arbiter.py`, `scripts/discovery/verify_arbiter.py`. Export the five vectors each for global and gate in the original [arbiter report](../../data/tmp/discovery_20261211/arbiter.json), SHA e5a72e78. Keep ranking weights only. Model accepts arbitrary batches of search key–score pairs and ordered Writer V5 keys, no metadata or labels. Collapse duplicate search keys by max, writer keys by first appearance. Empty writer retains raw search order. Empty search uses native writer order, an unmeasured fallback in this comparison. Use exact descending float64 score then ascending metric key for issuance. An external caller chooses one fold for held-coefficient replay. Equal-weight mean logits across all folds are defined for genuinely new data only and will never be evaluated on this roster.

Use 845 primary owners from the signed roster, v32 issued primary keys, raw V5 receipt bc7e722b. Independently reconstruct the reference logits from the original numerical design and stored coefficients, with no refitting. Require every issued key and score within 1e−11 absolute and the same deterministic top 25. Independently reproduce archived expected-tie RR@25 using the repository tolerance. Measure any difference from actual deterministic key order. Continue to count misses. Test malformed weights, changing candidate order, ties and empty proposals on fixtures. No upstream model or new data tests here.

Compute [label-free rank bounds](../ideas/rank-change-bounds.md) for gate vs global and both vs v32. Form each query's minimum and maximum possible RR@25 change over all keys, including missing from both. Average those endpoints uniformly over queries and measure top-one changes and overlap at 25. They are worst-case bounds on these lists alone, with unrestricted answers and no class proportions. Predict >95% same top-one and >70% mean top-25 overlap gate vs global, with narrower bounds than either change from v32. Expect exact issued-list parity with the development implementation. Any deterministic-vs-expected-tie difference gets reported independently.

CPU only, no GPU, no confirmation. Budget <.02 CPU-h. Floor one projected v32 and V5 read, the pinned family ledger and two passes over 429,665 keys (<2 CPU-s and ~230 MiB). Expect 3–12 CPU-s and .6–1.5 GiB RSS under cpujob 3G / 2 CPUs. Standalone module has only NumPy and the standard library. Check standalone import without initializing the package. Export data/tmp/discovery_20261211/arbiter_issue/{weights.json,report.json}.

### 2026-12-11 · Issuance verification

36125 passed nine tests. 36126 exported [weights](../../data/tmp/discovery_20261211/arbiter_issue/weights.json) SHA-256 c4cbec5d, 1,500 bytes containing a schema and 75 rank coefficients. [Report](../../data/tmp/discovery_20261211/arbiter_issue/report.json) includes both source hashes. Used 2.48 CPU-s, .590 GiB peak RSS and .39 GB peak anon. Issuing full lists including tails from in-memory primary search and native writer proposals took .682 CPU-s global and .618 gate for all 845 queries. This excludes upstream retrieval, generation, scoring and I/O. Standalone import left Torch unloaded. The full `casmi.v33` package initializes the rest of the model if imported.

The archive contains fits and aggregate results. Reconstructed its original numerical predictions without refitting for a per-key check. All 429,665 unique query/key entries matched in order for each arm. Maximum absolute error 0 global and 1.78e−15 gate. Every arm supplied 25 keys for every query. Expected ties and deterministic order gave the same RR on all 845 within 2.23e−16. Exact development scores reproduced at .77032 v32, .78374 global, .78137 gate. Only the corresponding held-fold coefficients were used. This comparison leaves the original eight historical exposure matches and potentially non-nested upstream v32 fits in place.

| Issued change | First places changed | Mean overlap at 25 | Possible mean RR change |
|---|---:|---:|---:|
| Gate vs global | 9/845 | .87517 | [−.10412,+.11408] |
| Global vs v32 | 62/845 | .75134 | [−.17843,+.32669] |
| Gate vs v32 | 70/845 | .75550 | [−.17536,+.34665] |

The bounds allow an arbitrary answer per query, including one outside both lists, and weight every query equally. They use only the issued lists. They measure the size of the possible change. They give no probability to either direction. A large part of the possible gate vs global change lies below first place. The family folds and scores remain properties of this development benchmark.

The [standalone module](../../src/casmi/v33/writer_arbiter.py) expects precomputed canonical keys, v32 scores and up to 16 distinct writer proposals per list. Example for genuinely new owners with the module file on the import path

```python
from pathlib import Path
from writer_arbiter import WriterArbiter

weights = Path("data/tmp/discovery_20261211/arbiter_issue/weights.json").read_bytes()
model = WriterArbiter(weights, variant="global")
ranked = model.infer(search_key_score_batches, ordered_writer_key_batches)
keys = [[row.key for row in query] for query in ranked]
```

This example uses the unmeasured equal-mean logit ensemble. The external [verifier](../../scripts/discovery/verify_arbiter.py) passes an integer fold explicitly. There is no automatic fold selection or answer mapping in the module. The portability read covers the arbiter stage only. It confers no raw pipeline parity or promotion.
