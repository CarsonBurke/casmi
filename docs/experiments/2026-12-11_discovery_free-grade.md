---
date: 2026-12-11
line: discovery
arm: free-grade
status: completed
result: "37654 masked K16 free 191 vs native 201 of 238, Δ−.04202 [−.07984,−.00769]. All five free-only hits already in search. Mix 195. Both menus eligible 236 each."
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

### 2026-12-11 · Paired release

37654 verified the [37644 resolution](../../data/tmp/discovery_free_writer_20261211/resolution.json) and produced [aggregate grades](../../data/tmp/discovery_free_writer_20261211/grade_21bffec33ea0d78295dc5bbba14d3dc0afca25ebac8cde42c10d812aeb150a5a.json), SHA-256 `a6f6fa6dc25093e5238cf8b2d2166b3f8f756b4a4c00f9df4b8e265b76f74cc4`. All 845 had offers in every arm. 1.249 CPU-s and .512 GiB process RSS, .923 CPU-s and .290 GiB sampled anonymous peak within the scope. Reusing the signed source channels avoided rebuilding the historical search archive. No GPU in grading.

| Development slice | n | Native hits | Free hits | Mix hits | Native MRR | Free MRR | Mix MRR | Direct MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Masked C3 | 238 | 201 | 191 | 195 | .61268 | .57473 | .60874 | .61614 |
| Masked NP | 97 | 71 | 67 | 67 | .48331 | .46926 | .47403 | .51214 |
| Masked e180 | 141 | 130 | 124 | 128 | .70168 | .64728 | .70141 | .68769 |
| C1 | 48 | 24 | 23 | 23 | .30351 | .29110 | .30984 | .93403 |
| C2 | 559 | 283 | 267 | 262 | .35158 | .31783 | .34604 | .80738 |
| Members | 607 | 307 | 290 | 285 | .34778 | .31572 | .34318 | .81740 |

**Primary.** Among 185 masked families, removing analogs gained five and lost 15, with 186 shared hits and 32 shared misses. Paired reach fell .04202 (95% interval for free minus native [−.07984,−.00769]). RR improved on 31 owners (+.03048 gross) and worsened on 48 (−.06844), net −.03796 [−.06985,−.00877]. NP had three gains and seven losses, e180 two gains and eight losses. Free reached six more answers than the upper forecast. At K1/4/8/16 native reached 120/175/192/201 and free 111/171/184/191. The 85/15 mixture MRR is .38751 native, .35457 free, .38301 mixed, .78721 Direct. A standalone writer would sacrifice member performance.

**Which omissions changed?** Against 193 masked search hits, native added 31 (+.13025 [.08812,.17673]), free added 26 (+.10924 [.07080,.15254]), and mix added 28. All 26 free additions occur in native. The five extra native recoveries are all e180. All five free-only answers were already in search. Native retained 30 of [36083's 32 historical writer additions](2026-12-11_discovery_writer-complement.md), free 26 and mix 27. No new member answer over search. There were 1,818 shared masked owner-key pairs, 1,986 native-only and 1,984 free-only. Extra diversity by itself did little for search misses.

Of the 17 masked keys missing among Direct's retained slots, each arm recovered one. Native produced an e180 answer at rank 14 missing even from the historical 225-hit union. Free produced one NP answer at rank 12 already in the search tail. Of 22 outside Direct's first 25, native recovered five and free four. Only six distinct recoveries across the two arms. The 512-draw combined ceiling is 206 masked answers across 5,788 distinct offers, or 224 answers with search, identical to native plus search. The 256-draw mix had only 2,820 distinct masked offers after eliminating overlaps versus 3,804 native, gaining two answers and losing eight for Δ−.02521 [−.05282,0]. Mix MRR Δ−.00394 [−.01313,+.00481]. Equal draw count does not guarantee equal distinct offers or latency.

**Where context helped.** Both predicted menus contained the recorded composition 236 times, including 235 owners in common. Among those 235, native still reached 200 and free 191. On 164 with identical ordered prompts, native reached 139 and free 133, with free minus native MRR −.03434 [−.06857,−.00160]. Even among the 45 search misses, free covered 44 compositions vs 43 native. Composition availability therefore explains little of the reach loss. Context can influence the identity and order of structures emitted under an unchanged formula. The paired intervention cannot separate rank truncation from failure to sample the right structure. For the 32 historical additions, native standalone MRR was .49707 vs Direct .19378. A more promising comparison would retain contextual evidence and test whether the ranker can recognize when to preserve the writer's preference among same-formula candidates. These are adaptive development diagnostics of one fixed checkpoint, with no retraining, independent confirmation, or leaderboard read.

### 2026-12-11 · Coverage scope

“Every arm” in 37654 refers to the three graded outputs at total budget 256, native K16, free K16 and the combined compact 8+8 prefix. An individual K8 half can be empty while the other supplies at least one offer. The individual 128-draw streams were never graded as standalone policies here.
