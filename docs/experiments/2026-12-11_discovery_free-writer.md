---
date: 2026-12-11
line: discovery
arm: free-writer
status: completed
result: "845 paired blind owners, 432,640 draws. 201/238 masked answers with analogs vs 191/238 without. Five unique to the latter already covered by search. Equal-draw mix 195. GPU 227.18 s, shared chemistry 337.03 CPU-s."
topics: writer, generation, c3-absent-truth, retrieval-recall, eval-protocol
scratch: data/tmp/discovery_free_writer_20261211
---

## 2026-12-11 · Can the decoder find new answers without a reference structure?

[Open molecular support](../ideas/open-molecular-support.md). The [compact generator](2026-12-11_discovery_compact-reach.md) cannot reach 301/304 in its particular vocabulary. Direct already contains [a generative branch](2026-12-11_discovery_writer-complement.md) that added 32 masked keys to v32 with 512 draws. It starts with no fixed scaffold but the encoder conditions on retrieved molecular examples. [The lineage analysis](2026-12-11_discovery_writer-lineage.md) identifies 16 wins distant from eligible sources. It does not establish dependence on those examples.

### Before inference

Use the signed 54727b31 projection only, all 845 opaque development inputs, 2,053 acquisitions. V5 remains frozen. Same measured mass and composition vocabulary, model, draw budget, selection, query order and coupled sampling streams in both arms. Native analog conditioning vs **no analog evidence** in either formula routing or token generation. Neither supplies a scaffold, structure candidates, ranker output, labels, ground-truth formula or grade to the generator. The no-analog arm still uses the learned parameters and composition table. This is an inference ablation of a trained writer. A model trained from the start for independent generation could behave differently.

Issue 256 samples per question per arm with 160, 64 and 32 on the three ranked composition routes. Preserve duplicate-route policy, token completion and native score order. Resolve the first 16 distinct valid keys per question. Also issue the first eight from the nested 80/32/16 prefixes, so one half from each arm can spend the same total draws as either single arm. Record empty responses. No heuristic choice of route from prior errors. The judge gets only completed, bound releases and the composition menus. The [separate grade](2026-12-11_discovery_free-grade.md) covers all masked cases with slice and family comparisons. Never use the reserved 992. No submission.

I expect ≥800 nonempty owners per arm. Predicted free minus native masked reach at K16 is −.04 to −.15. Expect at least one newly resolved C3 key unique to the independent route, and zero to three incremental keys beyond the existing Direct proposal union. Mere exclusion of a helpful donor can be costly. A free-only gain would justify separately training the two conditions and supervising search where analogs fail. Shared failure after successful formula routing points to generation or selection within a formula.

### Budget and checks

Use the [845 replay](2026-12-11_discovery_writer-complement.md) and [nested issuance](2026-11-28_np-denovo_prefix-decode.md) to cost the same 432,640 draws. CPUjob preflight and synthetic checks for both modules including no-analog inputs, route integrity and exact prefix resolution. Predict 10–32 CPU-s per process (.009 CPU-h), 2 GiB RSS, floor 2 CPU-s and .5 GiB for imports, plus a projected hash pass in preflight. 4G, two CPUs, 62s limit. No GPU before fixture verification. At 16–32 simultaneous queries forecast 110–205 GPU-s, .06 CPU-h, ~4.5 GiB anonymous, 5 GiB allocated VRAM, floor ~80 GPU-s at the earlier optimized decode rate, ~2 GiB active host input and ~3 GiB live KV plus weights. Use lead-owned mlq and gpuscope after resolving geometry and signing source. CPU chemistry and prefix verification need shared cached literal resolution. 36072 used 427 CPU-s in a cold 512-draw arm. Expect 260–925 CPU-s total (.257 CPU-h), .8–2.2 GiB anonymous, at least the cost of unique cache misses plus one token pass. Use cpujob with 4–6 threads after confirming the resolver plan. No fresh chemistry in the judge.

### 2026-12-11 · Geometry before preflight

Historical 29100 peak 4.03 GiB at 16×64. Use B32 × 32 rather than the 36038 memory-constrained B3 × 64. This puts 2.531 GiB in the self KV cache and about .55 GiB in cross-attention. Bound CUDA allocation to 6 GiB, declare 7 GiB VRAM, 6G host, four CPUs. Expect 135–210 GPU-s with a 325s ceiling. Allow CPU preflight 6G for the mapped checkpoint and fixtures. Use matched fresh streams for each batch and round, so early exits cannot change the next group's samples. Resolver 4G, four CPUs, 390s limit, expected 260–780 CPU-s and 1.2 GiB anonymous. Two K8 half-issuances share the same cached chemistry as both K16 issuances.

### 2026-12-11 · Inputs and paired streams

37614 used the pinned writer checkout bc677c7d and signed projection to verify 845 opaque inputs, all 2,053 scans and 13,488 analog nominations. The encoder can use up to four of those nominations per question. 9.97 scope CPU-s, 1.47 GiB process RSS and .59 GiB anonymous. 37617 passed three [synthetic controls](../../tests/test_discovery_free_draw.py) on unequal stopping lengths, the actual upstream decoder driver and a partial batch. Conditional sampling starts afresh each round at 173 + 5 × (3 × slab + route) + round. This prevents early EOS in one arm changing the next group's random stream. The [issuer](../../scripts/discovery/free_draw.py) at 88657f04 hides the bank, donor list and pack from the free arm in both calls. 37621 passed four [resolver controls](../../tests/test_discovery_free_resolve.py) for signed tapes, exact prefixes, mismatched formulas, cached negatives and aliases. [Resolver](../../scripts/discovery/free_resolve.py) e2995205 shares the literal and metric-key lookups for both arms and both budgets.

### 2026-12-11 · Paired issuance

37620 finished all 432,640 planned draws on all 845 opaque inputs. [Native 635d7bbd](../../data/tmp/discovery_free_writer_20261211/native/receipt.json) and [free 1c778006](../../data/tmp/discovery_free_writer_20261211/free/receipt.json) bind 81 token files and one route table each. Zero donor nominations reached the second arm. Combined elapsed 227.18 s including 1.80 s analog search and the cold graph build. Scope CPU 235.79 s, 2.19 GiB peak anonymous, 3.27 GiB with mapped files and pages, 3.71 GiB reserved CUDA. The receipts repeat the shared elapsed and memory figures. Summed per-arm sampling times are 110.92 and 105.10 s, with first-use costs charged to native. The old 36038 run took 457.7 s at the same total draw count with different grouping and memory pressure. This is a cost observation, not a controlled treatment ratio. The new run exceeded the upper 210 s estimate by 8% while sharing hardware with 37632 and 37635.

### 2026-12-11 · Exact prefix and rank outcome

37644 bound [resolution 21bffec3](../../data/tmp/discovery_free_writer_20261211/resolution.json). The four prefix questions share 306,869 distinct eligible strings. Of these 22,861 had prior cache entries, 38,131 required a description on the active fronts, 7,117 were skipped by the formula check and 14,184 new keys entered the shared cache. These counts overlap. 337.03 scope CPU-s, 89s wall, 1.81 GiB process RSS and .88 GB anonymous under cpujob. Native offers c01c7b25 and free offers b9b76cda have complete rosters.

[37654 independent evaluation](2026-12-11_discovery_free-grade.md) found 201 native and 191 independent masked answers in the first 16 positions. Both found 186. The free arm gained five and lost fifteen, paired Δ−.04202 [−.07984,−.00769]. All five additional answers already appeared in ordinary search. Splitting the budget between the two arms reached 195. Both menu sets covered 236/238. Only one new answer beyond the 512-draw historical union appeared, from the stochastic native arm. These development positions show that generation can work without any retrieved example but do not support dropping analogs from this model. A separate [full-spelling comparison](2026-12-11_discovery_density.md) supplies the writer probabilities for ranking even when a key does not appear in its 16 selected entries.
