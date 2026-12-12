---
date: 2026-12-11
line: discovery
arm: free-grade
status: running
result: unknown
topics: writer, generation, c3-absent-truth, metric-key, retrieval-recall, eval-protocol
scratch: data/tmp/discovery_free_writer_20261211
code: scripts/discovery/free_grade.py
---

## 2026-12-11: free-grade (discovery)

### Prediction before unblinding

Does a fixed V5 writer depend on spectral analog context to cover structures that search omits? [36083](2026-12-11_discovery_writer-complement.md) found 204/238 masked canonical keys at 512 draws, adding 32 over search. [36219](2026-12-11_discovery_writer-lineage.md) found heterogeneous proximity to donors among those gains. [36503](2026-12-11_discovery_shortlist.md) found four more masked truths in the search tail than the retained Direct set. [Loss atlas](2026-12-11_board_loss-atlas.md) measured sharply different Direct performance on NP and e180. These results motivate separating generation, formula eligibility, database search coverage and retained-key support.

Primary endpoint is paired free minus native canonical truth reach at 16 on all 238 masked development owners. Each issues 256 draws split 160/64/32 across three predicted formula routes on exactly the same blind 845 acquisitions. Free disables analog context through formula prediction and generation. Keep every unsupported owner as a zero. Native deterministic ranks, first occurrence of each canonical key. Report RR, prefix reach, overlaps, gross gains and losses, and new truths beyond search, Direct's retained keys and the historical union. Split 97 NP and 141 e180, report C1/C2 member controls. Eligibility by predicted route is post-selection diagnostic only. Estimate paired percentile intervals with 8,192 shared family draws. Never use outcomes to choose a candidate, rerank an arm or fit a selector.

Strict 8+8 re-resolves each first 80/32/16 draws to K8, alternates native first, skips repeated keys with no backfill. Same 256 draws and at most 16 offers, with different context and resolution costs. Both K16 arms together give a double-budget coverage ceiling with no ranking implication. Expect native reach 180–205, free 130–185, free gains of 0–4 over retained Direct on masked queries, and mixed reach within 12 answers of native. Predictions have substantial uncertainty under the inference intervention. These development data cannot establish independent discovery, retraining potential or transfer to the leaderboard.

Only grade after verifying the immutable paired release. No additional cohorts, fit, GPU or submission. Fixtures via cpujob 1 CPU 2G 27s, minimum .6 CPU-s and .2 GiB for imports, expected 1–5 CPU-s and .55 GiB RSS. One real read via lead's cpujob 2 CPUs 3G 45s, minimum ~1.2 CPU-s and .35 GiB for authenticated projections, estimate 3–15 CPU-s (.0042 CPU-h upper estimate), .9–1.4 GiB peak RSS with search keys and bootstrap. Keep aggregate evidence under the scratch path above.

### 2026-12-11 · Locked reader and fixtures

Job 37624 passed [18 synthetic tests](../../tests/test_discovery_free_grade.py) in .50 pytest seconds, one second under cpujob and .01 GB coarse sampled anonymous peak. Includes empty owners, shared-family cancellations, ties, route and prefix budgets, incompatible formulas, and gross changes. [Reader](../../scripts/discovery/free_grade.py) SHA-256 `e080c9a72e8ecfb480f60eb2ae6eff06794fabcafea207698f3f884bef317051`. Use `python -m scripts.discovery.free_grade --sha <resolution SHA-256>`. Verify all signed draws, half-budget consistency and the [Direct key reconstruction](2026-12-11_discovery_c3-survival.md) before opening the 845-owner ledger. Distinguish a key outside all 429,665 proposals, outside 34,615 retained slots, and outside Direct's first 25. Use exact owner-key pairs for overlaps and the 581 merged families for resampling. Native and mixed RR use published draw order and compact alternating order respectively. Report contrasts conditional on these fixed emissions, with points only for fewer than 20 families. Formula bins and shared menus are diagnostics after freezing offers. Legacy fit contact affected three member acquisitions and no masked acquisition under [the prior audit](2026-12-11_discovery_writer-complement.md).

Job 37636 passed an additional synthetic contract with 845 mock owners, deliberately shuffled qids and a negative test for swapped formula owners. .556 CPU-s and .271 GiB peak process RSS. Same reader.
