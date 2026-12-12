---
date: 2026-12-11
line: discovery
arm: free-cost
status: completed
result: "Signed 845 × 2 V5 tapes used 23,467,669 of 65,121,280 positions (36.04%). Whole-query compaction at existing EOS checks projects 33,146,496 positions (−49.10%). No wall-speed or output-parity claim."
topics: writer, generation, speed, eval-protocol
---

## 2026-12-11 · Where does paired decoding spend its work?

[Paired Writer](2026-12-11_discovery_free-writer.md) job 37620 already finished in 227.18 s at 477 W mean and 87% GPU utilization. The [earlier prefix read](2026-11-28_np-denovo_prefix-decode.md) amortized repeated budgets but did not report how many of the concurrent sequences were active. [Live Writer](2026-12-11_discovery_live-writer.md) also demonstrates why preserving draw streams matters. A cache must never merge conditioning across owners, formula choices or arms, even if the next emitted token agrees.

### Before accessing the tapes

Read only the signed 37620 native 635d7bbd and free 1c778006 token receipts, their route tables and chunks. No answers, eligibility masks, identity tables, chemistry, persistent cache, fitted weights or repeat generation. Do not touch the running resolver. Verify source, every file digest, opaque axis, completed flags and exact observed stopping boundaries. The [frozen loop](../../scripts/discovery/free_draw.py) emits EOS repeatedly after termination until the whole batch stops. PAD can only occupy an unexecuted suffix. Count work in decoder positions across all 32 × 32 lanes including final-slab padding. Charge the first EOS and every attempted position of a truncated sample. Exclude graph construction and compiler work from token counts. Reconcile wall cost from the shared and per-arm receipts, identifying first-call costs separately.

Predict fewer than half the executed positions belong to active sequences. Expect the maximum over 1,024 streams to cost more than EOS rounding. Predict more than 10% repeated active prefixes within a single query and formula, with larger sharing under native conditioning. Count complete spellings at full and fixed half-budget prefixes and repeated formula routes separately. A unique token tape is only an upper bound on distinct released molecular keys. Compare cache calls for exhaustive spellings to the K16 frontier's output demand without resolving chemistry. No quality or candidate recall read.

Compare the observed schedule against deterministic online compaction of whole queries or individual lanes only after each 23-step check. Do not use future stopping lengths. Preserve logical RNG indices and route order. Measure a shorter check period and idealized prefix reuse as control bounds. Predict >25% fewer decoder positions with whole-query compaction. Report KV movement or footprint and distinguish token equivalents from wall-time forecasts. No new GPU jobs. A tiny scalar reference must match the branch accounting and verify stopping and padding counterexamples.

CPUjob only. One fixture and one full read each at 2 CPUs, 3G, 43 s limit. Forecast 2–7 CPU-s for tests and 4–16 CPU-s for 432,640 rows, <.007 CPU-h together. The minimum includes imports and a sequential digest pass over roughly 75 MB, ~1 CPU-s and .2 GiB. Allow .6–1.1 GiB RSS for sorting, imports and active buffers. Keep only the aggregate in this record and leave the signed source tapes untouched.

### 2026-12-11 · Work measured from both complete tapes

CPUjob 37669 passed [three synthetic controls](../../tests/test_discovery_free_cost.py), including comparison to a scalar set of prefixes, repeated EOS vs PAD, and a padded query forcing an extra graph replay. 37673 ran [free_cost.py](../../scripts/discovery/free_cost.py) at 6b6d3227 with `scripts/host/cpujob --threads 2 --mem 3G --time-limit 43s --name discovery-free-cost -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -m scripts.discovery.free_cost`. Both 82-file closures, roster positions, completion fractions, finite scores, EOS suffixes and graph stops checked. Cost 2.302 CPU-s, .395 GiB RSS, .242 GiB anonymous and .344 GiB including pages. Fixtures used .316 CPU-s, .157 GiB RSS and .073 GiB anonymous. No new persistent payload.

Correction to the preregistration's power figure. The 477 W and 87% card utilization refer to intervals with 37620 alone. All 23 ten-second windows averaged 490.67 W and 90.8% card utilization, peaking at 5.57 GiB card memory including concurrent jobs. `scripts/host/gpulog busy 37620` attributes 88.1% busy to this process. Its allocator reserved 3.715 GiB peak. See [the launch record](2026-12-11_discovery_free-writer.md) for shared CPU and admission figures.

| Measured on 216,320 draws per arm | Native | Free |
|---|---:|---:|
| Panel encoder seconds | 2.041 | 1.645 |
| Panel decoder seconds incl. archive write | 110.923 | 105.100 |
| First decoder call included above | 10.935 | 2.549 |
| EOS completions | 215,473 | 215,524 |
| First EOS positions p10 / p50 / p90 / p99 | 33 / 45 / 88 / 143 | 33 / 45 / 88 / 142 |
| Rounds at 92 / 115 / 138 / 161 steps | 7 / 26 / 57 / 126 | 5 / 28 / 58 / 125 |
| Active positions | 11,741,593 | 11,726,076 |
| Active positions per decoder second | 105,854 | 111,570 |
| Other real lanes waiting after EOS | 18,328,583 | 18,322,372 |
| Rounding after last real EOS to next check | 1,695,584 | 1,740,864 |
| Padded final-slab lanes | 783,104 | 783,104 |
| Executed positions | 32,548,864 | 32,572,416 |

The two encoder and decoder totals leave 7.469 s of the 227.178 s shared elapsed for input checks, analog search, formula routing and overhead. Native pays first-use setup. Timings include synchronization at decoder readback, so a difference between arms cannot isolate donor cost. Across both, active positions were 36.04%, waiting 56.28%, check rounding 5.28% and padding 2.41%. The 19 hidden lanes of queries in each last slab never forced an additional check. Of 432 rounds, 251 reached the 161-step limit despite only 1,643 of 432,640 real samples lacking EOS. The tail across concurrent draws is the main cost.

### 2026-12-11 · Repeated states and information retained

Count the state before each active output. Within an arm, a shareable state requires the same owner, formula and complete preceding token sequence. Sorting exact token rows within those groups makes the longest common prefix with the preceding row sufficient to subtract visited states. Never pool owners or the two conditions. This is a lower bound on separate neural evaluations under deterministic arithmetic. Each logical draw still needs its own random sample and score.

| Measured states or exact completed token paths | Native | Free |
|---|---:|---:|
| Distinct states if sharing within one 32-draw round | 8,848,286 | 9,000,882 |
| Distinct states if sharing across all rounds | 7,979,063 | 8,137,761 |
| Distinct states per observed decoder second | 71,934 | 77,429 |
| Distinct prefixes after 4 symbols, from 216,320 live | 57,042 | 58,377 |
| Distinct prefixes after 8 symbols, from 216,320 live | 105,632 | 108,402 |
| Distinct prefixes after 16 symbols / live | 141,889 / 215,959 | 145,834 / 215,944 |
| Distinct prefixes after 64 symbols / live | 47,168 / 53,984 | 47,380 / 53,508 |
| Distinct completions within owner and formula, half budget | 89,922 | 91,724 |
| Distinct completions within owner and formula, full budget | 174,213 | 178,048 |
| Distinct token strings across all owners and formulas | 174,104 | 177,939 |

Each arm had 15 single-choice, 17 two-choice and 813 three-choice menus. Only 47 of 2,535 route encodes repeat a formula for the same owner. Keep the repeated routes' independent draws. Sharing across all compatible prefixes removes 31.32% of active positions, beyond the 23.94% available within rounds alone. The 80 / 32 / 16 half prefixes consumed 5,870,552 and 5,863,974 active outputs. Selecting their contributing whole rounds from the recorded traces costs 20,348,928 positions per arm, 62.50% of the combined full run, because two routes cut a 32-wide round in half. These are work counts on the existing stream, with no timed half-only run.

There were 430,997 completed draws, 45,174 exact token strings in both arms and 306,869 distinct across the pair. The raw token grid took 70,087,680 bytes. Unique completed token bodies take 16,967,732 bytes before indexing, offsets, per-draw scores and multiplicities. Exhaustively resolving every distinct token string would consider 11.35× the 27,040 possible full-budget K16 slots. That ratio is a reference scale. Aliases, invalid chemistry, cross-owner reuse, cold cache misses and extra prefix demands prevent converting it to an actual number of chemistry calls from these tapes.

### 2026-12-11 · Faithful scheduling candidate

At each synchronized check use only already observed EOS. Pack either whole 32-draw owners until their last draw finishes or individual surviving draws. Round the batch up to 128 lanes. The estimates charge every packed lane until the following check, including tails. The copy column charges each surviving self-attention KV prefix once on each bin shrink at 16,384 bytes per position. It excludes cross-attention, indices, extra reads and launch overhead.

| Packing unit | Check period | Predicted model positions | Copied self KV GiB |
|---|---:|---:|---:|
| Whole owner | 23 | 33,146,496 | 387.73 |
| Individual draw | 23 | 31,359,488 | 288.72 |
| Whole owner | 8 | 30,196,992 | 719.82 |
| Individual draw | 8 | 28,584,192 | 584.74 |

Start with whole owners at the existing boundary. This preserves grouped cross-attention and recovers most of the available reduction without new synchronization points. Keep the original logical positions and generator state. Gather active owners into the next smaller fixed shape, scatter logits back into the original 1,024 lanes and run the original full-shaped multinomial, using EOS for retired lanes. Keep per-draw scores, terminal masks, original slab and route order. If byte-identical post-EOS padding is required, retain final-slab dummy queries through the stop decision. Smaller matrix shapes can change BF16 arithmetic. Require comparison against identical paired captures for tokens through EOS, score bits, completion, random streams, ranking and measured time before replacing anything. Prefix reuse would additionally require independently sampling each child and sharing the parent KV only until divergence. Existing captures and production code remain unchanged.

### 2026-12-11 · Independent resolver reconciliation

The [separate 37644 aggregate](2026-12-11_discovery_free-writer.md) reports exactly 306,869 distinct eligible literal strings. Its nested K16 and K8 frontiers sent 38,131 to chemistry, 12.43% of an exhaustive scan or 8.05× fewer descriptions. The 22,861 prior cache entries and 14,184 newly stored keys are overlapping accounting categories with the description count. Its 337.03 CPU-s include resolution orchestration. This comparison uses only the published aggregate. No key or grade was needed for the stop analysis. In the final slab, 19 padded query rows account for 608 of 1,024 decoder lanes in each round.
