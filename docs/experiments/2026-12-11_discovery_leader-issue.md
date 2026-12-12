---
date: 2026-12-11
line: discovery
arm: leader-issue
status: completed
topics: writer, decision-layer-2q, eval-protocol, kaggle-serving, shortcut-leakage
result: "All eight frozen pooled-price replays matched every ordered key, 34,615 on full 845 and 34,369 on refit 839. Maximum logit discrepancy 3.55e−15. No new score or live issuer claim."
scratch: data/tmp/discovery_20261211/leader_issue/
---

## 2026-12-11: leader-issue (discovery)

Can the [pooled pair allocator](2026-12-11_discovery_leader-channel.md) issue from unseen observations alone while preserving every development logit and rank? The [previous portable arbiter](2026-12-11_discovery_arbiter-issue.md) used search ranks and writer ranks only. This policy also needs inverse observations on the entire retained union, even when the receiver is global. Test whether the evidence actually available to inference suffices. This is an implementation check, with no new fit, score selection, reserved owners or leaderboard claim.

Use scripts/discovery/leader_issue.py with the portable Direct issuer and a separate scripts/discovery/leader_issue_verify.py. Export ranking coefficients and channel weights only from the pinned choice and leader_channel_matched reports. Compare both global and direct receivers on 845 development acquisitions and their 839 exposure-family refit subset, using held family folds (five) and whole libraries (eight). Membership and routing are external to inference. No answer required. Held predictions are reconstructed from the original numerical design and archived weights. Require identical retained key support, complete descending logit order with ascending canonical key ties, identical top 25 and maximum absolute error ≤1e−11. Expect all checks to pass. Never evaluate mean-fold logits on these owners. The default for unseen owners averages adjusted fold logits and gets synthetic shape, invariance and arithmetic checks only.

Use raw primary v32 offers, order and keys from signed V5, and signed choice observations. Preserve the best scoring canonical drawing and mark it as catalogue if any search alias was retrieved. Test repeated routes, overlap, single-channel abstention, ties, missing and extra fields, metadata injection and invalid package shapes. Report shortlists, aliases and observation coverage, score discrepancies and rank agreement. No live serving edits. Save portable JSON packages and an aggregate report under data/tmp/discovery_20261211/leader_issue/. CPU only through cpujob, two threads and 3 GiB. Minimum 4 CPU-s for the narrow census, 34,615 precomputed candidate observations and eight separate prediction comparisons, .65 GiB RSS. Predict 7–23 CPU-s (<.007 CPU-h), .8–1.5 GiB RSS. Synthetic tests <.002 CPU-h.

### 2026-12-11 · Inverse precision correction

36509 passed 11 tests. 36511 stopped before export on a 5.43e−9 global logit discrepancy. The archived inverse observations are stored as float32. The numerical leader design computes the inverse gap and its transformation in that precision before joining the float64 matrix. Reproduce that operation in the channel issuer and synthetic comparator. Preserve float64 for the Direct basis and final scores. Retain the original 1e−11 limit, treatments and cost budget.

### 2026-12-11 · Portable pooled-pair prices

36514 passed all 11 [fixtures](../../tests/test_discovery_leader_issue.py). 36515 ran [the external verifier](../../scripts/discovery/leader_issue_verify.py) with the [frozen Direct packets](2026-12-11_discovery_direct-issue.md) and the pooled, discordant-pair model from [36365](2026-12-11_discovery_leader-channel.md). The [receipt](../../data/tmp/discovery_20261211/leader_issue/report.json) binds the coefficient sources, numeric arrays, retained support inputs and both runtime modules. The training archive retains coefficients, so the independent reference reconstructs logits from those and the original numerical design. The issuer sees a single anonymous request at a time. No answers are needed to compare the orders.

| Packet | Owner count | Ordered keys matched per receiver | Maximum global error | Maximum direct error |
|---|---:|---:|---:|---:|
| full_panel | 845 | 34,615 | 1.78e−15 | 3.55e−15 |
| full_libraries | 845 | 34,615 | 1.78e−15 | 3.55e−15 |
| refit_panel | 839 | 34,369 | 1.78e−15 | 3.55e−15 |
| refit_libraries | 839 | 34,369 | 1.78e−15 | 3.55e−15 |

Every list supplied 25 canonical keys and every top 25 matched. Among 419,395 primary drawings, 115 repeated an existing canonical key, including 55 keys spanning both search channels. Search and writer shared 3,105 keys. All 10,385 writer-only keys had corresponding inverse observations. One writer list was empty, three retained menus were generated-only, none were catalogue-only and none lacked search. The last two cases therefore have synthetic coverage only. Full verifier cost 6.98 CPU-s, .854 GiB peak RSS and .51 GB anon. Preparing a shortlist, computing the price and sorting all retained logits from in-memory inputs took .474 CPU-s global or .542 CPU-s direct for 845 requests with one coefficient row each. These timings exclude observation collection and projection, retrieval, generation and the unseen ensemble.

### 2026-12-11 · Inference contract and remaining inputs

Ship [leader_issue.py](../../scripts/discovery/leader_issue.py) beside [direct_issue.py](../../scripts/discovery/direct_issue.py). Only NumPy and the Python standard library are needed. Each JSON packet includes the base model and the matching pooled-price coefficients in the same order. Check the whole packet against the chosen receipt before use. Its embedded digest additionally catches edited numeric fields. For a genuinely unseen acquisition the default averages the **adjusted** logits across coefficient rows. This ensemble has synthetic arithmetic coverage only. For replay the verifier selects one row by external fold assignment. No metadata lookup is available to the issuer.

Use materialized lists for search and writer. Each primary drawing contributes a SearchHit with its canonical key, raw search score and generated flag. Every retrieved alias protects a key's catalogue status, including a lower scoring drawing. Use the maximum primary score for ranking and its associated drawing for evidence, breaking ties by ascending source key. Rank on the full primary set. The shortlist retains every writer offer and the first 25 search-exclusive keys including boundary ties. Supply inverse retrieval on that entire retained union. For example, the global receiver on a new acquisition uses

```python
from scripts.discovery.leader_issue import LeaderIssuer, Retrieval, SearchHit, retained_keys

model = LeaderIssuer(verified_packet_bytes, variant="global")
search = [SearchHit(key, score, generated) for key, score, generated in primary_hits]
needed = retained_keys(search, writer_keys)
observations = {key: Retrieval(inverse_by_key[key]) for key in needed}
ranked = model.issue(search, writer_keys, observations)
```

Direct with both sources uses the complete Evidence records returned by the Direct InverseProjection helper. Search keys also need the original log_p_ppm, log_p_iso and log_L_E measurements. With no writer, a mixed search still needs Retrieval for its leader price, even with the direct setting. When no price and no direct model apply, an empty observation mapping suffices. Map ranked keys to drawings externally. The issuer rejects extra input records, identity or target fields, invalid route types and partial observations. It cannot verify whether an upstream value bearing a valid type came from the correct drawing or model.

The current v33 masked support export has source and issued keys and route flags. It omits the primary v32 logits, V5 ordering, writer-only inverse measurements and Direct physics. The v33 scores do not implement the fitted receiver's evidence contract. This exercise establishes numerical portability conditional on valid observations. No changes to serving defaults, new model fit, accuracy estimate, reserved read or submission.
