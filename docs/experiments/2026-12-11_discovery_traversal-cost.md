---
date: 2026-12-11
line: discovery
arm: traversal-cost
status: completed
result: "34,453 shared original/canonical slots. After exact duplicates, 30.88% of 7,929,051 targets repeat a causal state. Reusing projected memory on 567 real sequences gave 1.182× free and 1.237× native on a tiny CPU Writer with zero score or count differences. GPU untested."
topics: writer, generation, speed, eval-protocol
---

## 2026-12-11 · How much decoder work survives more traversals?

[37744](2026-12-11_discovery_density.md) scored 6,222,157 targets in 12.68 GPU-s. [37818](2026-12-11_discovery_canonical.md) scored 11,983,686 targets in 20.70 s after collapsing duplicates and reusing unchanged triples. [The sampling read](2026-12-11_discovery_free-cost.md) found 31.32% of live positions shared a causal prefix. Distinct offered candidates have fewer common prefixes than repeated samples of a concentrated distribution. Also check a separate source of duplication. [Writer.read](../../src/casmi/aligned/writer.py) expands an owner and formula's memory before projecting its keys and values. Native context keys and values are projected again for every sorted read over that encoder batch.

### Before reading the arrays

Use only authenticated 37736 f32c8ef0 evidence and the canonical 37816 44ee1236 token and length sidecar. No fitting, grades, learned weights, resolver, catalogue, new strings or other traversal inputs. Keep only aggregates. Count exact distinct next-token states scoped to an owner and formula within each condition. The formula prior can ignore owner. Cross-owner sharing cannot be assumed for spectral conditions. Quantify a single spelling, two independent spellings and a two-spelling plan with duplicates removed. The 37818 triple is a published comparison for scale, not an input here. Predict <20% reusable positions among distinct spellings and greater than 90% repeated acquisition key/value projection work in the two-spelling plan. Estimate MAC counts for equal block geometry, keep memory costs explicit and separate CPU and GPU claims.

Implement an independent optional teacher read that projects each encoder batch once per layer and condition, retaining memory only for the current group. Compare scores and lengths against the unmodified public read under multiple owner addresses, spelling lengths, absent donors, reordering and duplicate draws. Require max absolute FP32 difference ≤1e−5 on the fixtures. Compare a tiny randomly initialized Writer on actual paired token blocks, with a narrower hidden dimension to keep CPU work small. Use the original projection and masks, no chemistry. Time original and reused projections in alternating order on the same frozen block sequence, including setup and all gathers in both. Expect a saving on native reads, little prior change. No deployment parity or GPU speed inference. Stop before GPU work given observed single-pass costs and re-batching arithmetic sensitivity.

CPUjob only, 2 CPUs 3G. Synthetic tests ≤38s, expect 2–8 CPU-s, .8 GiB RSS vs 2 CPU-s and .4 GiB import floor. Aggregate and representative timing ≤73s, expect 5–31 CPU-s, 1.25 GiB RSS vs one ~138 MB digest pass and Torch, ~2 CPU-s and .5 GiB. Budget .011 CPU-h total. Zero GPU jobs, no persistent cache or source changes to existing scorers.

### 2026-12-11 · Signed position counts

37834 authenticated the [37736 preparation](2026-12-11_discovery_density.md) and [37816 token sidecar](2026-12-11_discovery_canonical-spelling.md) using [traversal_cost.py](../../scripts/discovery/traversal_cost.py) 77a41bc3. Both spellings cover 34,453 common slots across 2,898 owner and formula groups. Of those, 19,795 spellings are identical. With the three conditions prior, free and native, reading both independently costs 11,076,045 targets. Whole-row reuse alone removes 28.41% (3,146,994 targets). 37818 already implements the equivalent duplicate elimination for its own triple. This two-spelling estimate excludes the third, uniform traversal entirely.

| On the shared slots | Original | Canonical | Both after whole-row reuse |
|---|---:|---:|---:|
| Sequences | 34,453 | 34,453 | 49,111 |
| Next-token targets per condition | 1,883,386 | 1,808,629 | 2,643,017 |
| Distinct owner + formula + prefix | 1,331,784 | 1,245,166 | 1,835,892 |
| Distinct formula + prefix for prior | 1,320,327 | 1,234,421 | 1,815,212 |
| All targets across conditions | 5,650,158 | 5,425,887 | 7,929,051 |
| Ideal distinct states across conditions | 3,979,798 | 3,720,987 | 5,480,628 |
| Further reduction in neural evaluations | 29.56% | 31.42% | 30.88% |

The <20% prediction missed. Relative to the combined distinct rows, repeated prefixes within an owner and formula explain 2,421,375 evaluations across the three conditions. Sharing the prior across owners only removes another 20,680. Removing the native branch when every donor token is PAD removes 6,368 states across 139 rows. Other conditions cannot share hidden states because their cross-attention already differs in the first decoder block. For the added canonical sequences after whole-row reuse, 1,500,830 new states serve 2,278,893 targets. This saving combines repetition among new and old sequences.

Sharing is concentrated toward the start. At depths 4, 8, 16 and 32 the combined per-condition unique/live counts are 12,070/49,111, 21,029/49,111, 30,627/49,021 and 37,339/44,233. The [exact adjacent-prefix count](../../scripts/discovery/free_cost.py) includes BOS as a state, scores EOS, and counts the state once even if two different next tokens branch there. This is an ideal causal evaluation bound. A batched triangular attention kernel would have to be replaced or reorganized to realize it. The 30.88% is a position fraction, without kernel or wall-time weighting.

### 2026-12-11 · Redundant memory projections

[Writer.read](../../src/casmi/aligned/writer.py) gathers 192 spectrum memory positions per sequence before each decoder layer projects K and V. Its analog attention also projects the full encoder group's 516 context positions per owner and formula, once per decoder read in each of four layers. The [optional projected reader](../../scripts/discovery/traversal_reader.py) 86308c6d projects both memories once per condition and encoder batch, retaining the same attention masks, owner addresses, padding, positional embeddings, cumulative remaining counts and teacher score sum. It uses the existing decoder blocks and context attention. Formula-only reads keep the original one-token path. No cache outlives the batch or crosses conditions.

| Decoder linears in TFLOP | Spectrum + analog K/V before | K/V once per group | Other linears incl. prior K/V | Reduction |
|---|---:|---:|---:|---:|
| 37744 geometry including repairs | 200.02 | 18.80 | 423.29 | 29.07% |
| Two-spelling plan at 128 groups × 64 slots | 308.59 | 15.61 | 514.84 | 35.58% |
| 37818 published triple geometry | 358.15–377.61 | 15.10 | 783.73 | 30.04–31.22% |

One K/V pair costs 4 × 512² FLOPs per position and layer including both multiply and add. Decoder projections per input position contribute 14 square linears in each of 8 layers, plus two in each of four analog layers when present. Counts include actual decoder padding and exclude SDPA, encoder, embedding, output, gathers and pointwise operations. For the triple, 31,025 changed slots give 485–506 batches of at most 64 split over 22 encoder groups of 115–128 rows. Other counts use [the reported geometry](2026-12-11_discovery_canonical.md). This bounds the redundant linear work without reading any uniform spelling or issued score.

The 128-row projected native group retains about 1.07 GiB at production dimensions if normalized spectrum keys use FP32, values and both context projections BF16. There is still a gather per layer and block. A reduced arithmetic count could be offset by device traffic or a changed attention kernel. Projection reuse and prefix savings target different terms and cannot be multiplied as speedups.

### 2026-12-11 · CPU implementation check and decision

37831 passed [five fixtures](../../tests/test_discovery_traversal_reader.py) including repeated owners, one absent donor, repaired conditions, variable widths, missing support, projected row instrumentation and an explicit prefix ledger. 2.50 CPU-s and .906 GiB peak RSS (.484 GiB anonymous). 37834 used 8.45 CPU-s and .888 GiB RSS (.476 GiB anonymous). The command was `scripts/host/cpujob --threads 2 --mem 3G --time-limit 73s -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -m scripts.discovery.traversal_cost`. No learned weights, GPU, grade path, graph build or persistent outputs.

The single-thread FP32 probe selected the middle-size 32-group batch by total reads, with 567 actual sequences in seven padded blocks. It used the signed token IDs, owner order, evidence and masks with a random 64-wide, two-decoder-layer Writer. The dummy lexicon assigns zero elements to ordinary tokens, so this checks score computation and cost only. The fixtures additionally check real token element costs. Each median below spans four reads after warmup per implementation in ABBA BAAB order. Each read includes all memory projections and gathers, excluding the common encoder. Scores and counts had zero maximum difference.

| Condition | Original ms | Projected ms | Ratio |
|---|---:|---:|---:|
| Prior | 137.51 | 137.55 | 1.000× |
| Free | 231.30 | 195.68 | 1.182× |
| Native | 343.23 | 277.36 | 1.237× |

Stop here for single-pass scoring. At the published 37818 target rate, ten independent 37736-sized three-condition traversals would cost roughly 98 GPU-s before whole-row reuse, subject to sequence lengths and packing. The two observed traversal conventions cannot establish how many prefixes a different traversal distribution will share. If many-traversal scoring becomes necessary, benchmark `projected_reads(model, formula, encoded, [(spell, owner), ...])` within each existing encoder group first. Recheck BF16 scores, ordering, ties, peak allocations and time using identical inputs. Projection batch shapes change and [37818](2026-12-11_discovery_canonical.md) measured substantial score drift under re-batching. A new prefix-aware attention path or permanent projection store is difficult to justify on these timings alone.
