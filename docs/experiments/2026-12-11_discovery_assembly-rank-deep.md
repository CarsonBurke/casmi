---
date: 2026-12-11
line: discovery
arm: assembly-rank-deep
status: completed
result: "All 31 additional distal identities survived nomination but one entered the final 25. 80/739 .044850 vs 84 .045070, Δ−.000220 [−.000518,.000055]. One natural added, five prior hits lost."
topics: writer, generation, neural-ranker, eval-protocol, retrieval-recall
scratch: data/tmp/discovery_assembly_rank_deep_20261211
---

## 2026-12-11 · Introduce only the new distal nominations

### One preregistered comparison

[37224 and 37252](2026-12-11_discovery_assembly-search.md) give 82 hits at .037456 from graph votes over the distal search and estimate 131 possible identities from logs through rank 128, compared with 100 in the original four components. [37178](2026-12-11_discovery_assembly-rank.md) produced 84 hits at .045070 with a supervised likelihood and the original logs. [37250](2026-12-11_discovery_assembly-rank-extension.md) added 7 of 8 possible new answers but displaced 12 and lost .004124 through reordering of earlier successes alone. Test [molecular competition](../ideas/assembly-competition.md) while preserving every established vote and every established molecular probability ratio.

Keep the four old 25-slot lists exactly. For each of three families append the first 103 distinct *new* graph proposals from the signed 128 positions of the distal variant, in rank order (new_parent, pure, new_mixed). Skip any graph already represented in any original component. Keep the projected 32-model acquisition-source vetoes, graph identity, physical reader and log-odds coefficient 0.5 unchanged. Charge additional nominations as ranks 26–128 with weight 2 per family, shared among parent and site as a single tail. The prior of a newly appearing graph sums over the families in which it appears. If multiple spellings are available use the highest total spelling prior with original content-digest ties. No proposal can increase a previously logged molecule's prior. Do not activate connector-only offers or use any held outcomes in the rank rule.

Only treatment is this expanded set scored under the original learned rule. The single control is exact 37178. Freeze both arms (factual and full intensity permutation) before reading any answers. Use identical 25 paid slots including empties, denominators, natural/deleted/control slices, and 4,096 family resamples for paired RR and hit differences. Report genuine new hits, removed successes, change among shared successes, unoffered cases and final displacement. Verify old votes and scores exactly and original ordering preserved after excising new graphs. Distinguish the entire 128 logging opportunity from the post-suffix menus. Predict ≥20 additional possible answers and 3–12 net additional hits, with an uncertain RR change within ±.004. No additional policies. Same adaptive development set, no external data or board calibration.

### Resource forecast

At most 567,552 raw proposals before sparsity and cross-arm spelling overlap. Use the existing 82,284 plus 32,792 projection records only for exact spelling matches on requested arms. Any missing projection is computed once from the shared drawn store in bounded blocks. No mutable chemistry APIs in the reader. Prior projection including graph-cache fill cost ~21 elapsed seconds over 82,284 spellings on four CPUs. Predict 65–184 CPU-s for a new ≤400k spelling bank, floor ~45 CPU-s for shared graph creation, certification and sparse two-cut transforms. Four CPUs, 6G, 194s limit. Peak mapped RSS ~3.3 GiB, minimum ~1.1 GiB interpreter and narrow response bank. Predict 18–65 CPU-s for paired issue, 15–55 CPU-s grade, 7–16 CPU-s for fixtures at .9 GiB RSS with .5 GiB import floor. Revise budgets after actual inventory. Zero GPU.

### 2026-12-11 · Source release

37280 provides projection 9f4c9e64fd7140133d9af635465b1ada57262672949c2f84d3efb30247ec6201. [Signed decoder](../../scripts/discovery/assembly_search_deep.py) verifies the route trace, role, all first-25 elements and both full rosters. Use only drawings returned by this interface and the prior study. Restrict the projection increment to 32,768-row blocks to bound the peak memory observed in 37109.

### 2026-12-11 · Sparse chemistry fixed before scoring

37302 [projection](../../scripts/discovery/assembly_rank_deep_graph.py) froze 09f932abd9a46c455133f776c4297fa7dd7e63cd71abe8ee48012ce19bfce267. 375,519 distinct deep offers across both arms. Reused 81,324 existing projections, added 294,195 unique drawings. No graph or fragment refusal. 127.14 scope CPU-s, 2.13 GiB controller RSS, 2.25 GiB peak anonymous. Each graph-cache block started its worker pool independently. This limits resident graph buffers but spent ~2 s wall on process setup per block. No new stereochemical or metric labels are computed.

Recheck the maximum atom count allowed by the two-word fragment masks. Use integer votes with arbitrary-precision denominators through 128, one normalization to floating point, and hold the exact old fitted score center fixed. Reproduce the four stem streams, every continuous prior score and full ordering. Evaluate both query and shuffled input groups through the immutable reader. Predict 14–52 CPU-s (.015 CPU-h), 3.2 GiB controller RSS, 4.2 GiB anonymous against a minimum ~1.7 GiB for fully isolated readers, compact table and active largest group. Two CPUs 7G 98s. Floor ~10 CPU-s based on the prior 104k comparisons plus three times as many new molecules, sorted scores and projected response checks. Zero GPU.

### 2026-12-11 · Frozen deeper listings

37339 [worker and allocator](../../scripts/discovery/assembly_rank_deep.py) froze 8bc3250dfe49d34453647887b3a54cf63e9863b5035ecf8c1fea8852a7bb0e81. 376,479 distinct requested spellings. Every certificate has at most 98 atoms, inside the fragment kernel's 128-atom capacity. Factual SHA-256 3782b7893fc9b8d9c5e14bf45d327abf399365549ab511ba5d7420ab3cdd45e5, 263,370 candidates scored and 205,486 additional graph votes. Paired full shuffle e31683bbd940bf519b9a24949f8ac36014d74158e4a6527ff4cc333b264f884d, 263,275 scored and 205,740 supplementary graphs. The code verified every original score and the relative order of all original graphs. 15.73 scope CPU-s, 2.42 GiB peak controller RSS, 3.11 GiB anonymous.

Use a post-lock grouped canonical comparison over both arms and 4,096 family resamples, verifying all projection subsets, paid slots and primary responses. Estimated 12–47 CPU-s (.014 CPU-h), minimum ~6 s to check every graph and group label, ~1.1 GiB for offers, roster and key lookups. Anticipate 2.7 GiB mapped RSS, 2 CPUs 6G and 80s. Test final integration through one-file economics and paired extension checks ≤16 CPU-s, 3G 2 CPUs 48s. No GPU.

### 2026-12-11 · One registered outcome

37358 [judge](../../scripts/discovery/assembly_rank_deep_judge.py), [grade](../../data/tmp/discovery_assembly_rank_deep_20261211/grade.json) 2f3104cbf700fa851b83db59b8800a9fc30bf0e03a3151a7ba6dfbe81ebf88c3. 15.09 scope CPU-s, 2.00 GiB controller RSS and 1.75 GiB anonymous, 3.64 GiB including page cache. 37364 passed all 20 tests, including [the deep controls](../../tests/test_discovery_assembly_rank_deep.py) and guarding the atom-count bound.

| Population | Possible old → deep | Hits old → deep | RR old → deep | ΔRR [95%] |
|---|---:|---:|---:|---:|
| All 739 | 100 → 131 | 84 → 80 | .045070 → .044850 | −.000220 [−.000518,.000055] |
| Natural 159 | 26 → 35 | 24 → 25 | .053814 → .054145 | +.000331 [0,.001081] |
| Deleted 324 | 44 → 56 | 38 → 34 | .051249 → .050721 | −.000528 [−.001092,−.000120] |
| Controls 256 | 30 → 40 | 22 → 21 | .031818 → .031646 | −.000172 [−.000515,0] |

All 100 previous logged identities were also present in the raw depth-128 menus. The 103-position cap on each additional stream lost none of the 31 new answers. Just one new natural hit survived at rank 19, adding .000071. Five previous answers were crowded out, costing .000286. The 79 shared successes contributed −.000006 through movement of just one shared answer. The prediction of more available identities was supported, the prediction of a net increase in hits failed. Hit rate Δ−.005413 [−.012255,0]. The 659 misses include 608 not represented by the proposals and 51 lost at ranking.

Shuffled availability rises from 74 to 111. Hits move 60→59 and RR .029284→.029230 for −.000054 [−.000170,0]. The intensity interaction is −.000166 [−.000449,.000086]. Factual minus shuffled on the deep treatment remains +.015620 [.006652,.025295]. These reused development comparisons do not establish external generalization.

### 2026-12-11 · Post-outcome score anatomy

The rank of the one addition raises a calibration question. Among the new nominated answers, did the frozen reader assign a low compatibility even among the new candidates, or did correct new molecules regularly win their own pools and lose against prior successes? Reproduce each continuous term on the factual menus and compare with the same frozen records. Count the number of additional candidates ranked ahead by the prior, the learned molecular term, and the final sum, plus the number of previously offered competitors ahead in the sum. Decompose the joint failures into those behind ≥25 new competitors and those displaced by prior candidates. No new decisions, candidate sets, scores, fitted thresholds, models or variants. Only the judge uses the eligible terms after exact replay. Predict at least half of the new identities fall below rank 25 among new candidates alone. Two CPUs 5G 74s, zero GPU, forecast 10–36 CPU-s, 2.6 GiB mapped RSS, floor ~7 s and ~1.2 GiB for sparse readback, full signatures and cached canonical labels.

### 2026-12-11 · Why the added answers did not clear the cutoff

37399 [isolated score decomposition](../../scripts/discovery/assembly_rank_deep_margin.py), [margin.json](../../data/tmp/discovery_assembly_rank_deep_20261211/margin.json) 9a7440d7d98ce52c0358b4f3535bbb650d866a95291cde0eaedc21e4901bf5e2. Reproduced every factual ranking before conditioning on the 31 previously unseen successful nominations.

| Newly exposed support | N | Median new graphs | Median ranks among new graphs, prior / physical / both | Behind ≥25 new graphs | Lost only after including earlier graphs | Issued |
|---|---:|---:|---:|---:|---:|---:|
| All | 31 | 278 | 46 / 38 / 36 | 20 | 10 | 1 |
| Natural | 9 | 292 | 43 / 38 / 30 | 6 | 2 | 1 |
| Deleted | 12 | 219.5 | 38.5 / 19.5 / 23 | 6 | 6 | 0 |
| Controls | 10 | 277.5 | 69 / 63.5 / 46.5 | 8 | 2 | 0 |

The median overall rank of the best correct added identity is 88. An estimated 52 earlier graphs outrank it at the median. Median score shortfall to the original 25th is 1.375 log units. Only one clears the earlier cutoff and only one ranks first among all new graphs by pure physical compatibility. The prediction that at least half of the new answers are already behind 25 other new graphs held. Even removing all previously available competitors would still leave these 20 below the cutoff. More source-constrained training examples with generated hard negatives drawn from these same search distributions are a better test of conditional discrimination than an unconditioned prior change. This analysis is descriptive after the grade and tested no new policy.

### Reproduction

The 115,673,428-byte `data/tmp/discovery_assembly_rank_deep_20261211/` holds signed incremental projections, both response lists, proofs, aggregate grade and diagnostic. In a fresh output root run the modules `scripts.discovery.assembly_rank_deep_graph`, `scripts.discovery.assembly_rank_deep`, `scripts.discovery.assembly_rank_deep_judge` and `scripts.discovery.assembly_rank_deep_margin` via cpujob. Update the relevant local telemetry locks only for the new chain. Current signed rows are independently verifiable with the judge's `lock` and `model.DEST`. Margin analysis used 10.26 scope CPU-s, 11.69 process CPU-s, 2.90 GiB RSS and 2.44 GiB anonymous. The additional ~.3 GiB over estimate came from materializing the graph-to-path dictionary beside the shared projected table. 37402 passed 21 fixtures spanning all three studies and the score-margin read. Peak anonymous .46 GiB. No protected holdout, adaptive leaderboard estimate or product rollout.
