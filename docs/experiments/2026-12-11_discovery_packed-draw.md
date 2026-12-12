---
date: 2026-12-11
line: discovery
arm: packed-draw
status: completed
topics: writer, generation, retrieval-recall
result: "14 synthetic CPU checks passed. Tiny Writer 70,656→35,328 model positions, 128.269→86.311 CPU ms/round (1.486×). Exact token and score bits, completion and RNG. No production or GPU result."
---

## 2026-12-11: packed-draw (discovery)

Can the conditional V5 Writer stop decoding owners for which all draws have
finished and preserve the original random stream and every output byte?
Records find on free-cost, free_draw, GuidedDecodeWorkspace, owner compaction
and packed-draw located [37673](2026-12-11_discovery_free-cost.md). Its
counterfactual removes 49.10% of model positions by binning whole owners
every 23 steps. The estimator drops hidden final-slab padding. Our schedule
retains those lanes through the stop decision, so its position count need
not match that estimate. [Paired streams](2026-12-11_discovery_free-writer.md)
already use a separate round seed for each route and slab, shared by both
conditions.

Control is the dense conditional [GuidedDecodeWorkspace](../../src/casmi/denovo/fast_decode.py)
step with the paired [round scheduling](../../scripts/discovery/free_draw.py).
Use a CPU eager loop as a surrogate for graph replay. In [packed_draw](../../scripts/discovery/packed_draw.py),
keep the entire 32 × 32 logical score, remaining-atom, token, done and RNG
state. Pack only model calls and attention KV into 128-lane bins using
[packed_cache](../../scripts/discovery/packed_cache.py) at chunk boundaries.
Scatter logits back to the original 1,024 lanes before applying the original
probability, multinomial and finishing operations. Skip a logical owner only
after every one of its draws reached EOS. Preserve all BOS, EOS and PAD
positions, original round ordering and the terminal stop including dummy owners.

Predict exact token bytes, completion masks, score bits and RNG state on
synthetic CPU fixtures with noncontiguous survivors, multiple shrink events,
conditional context, full-length draws and early stops. Expect >35% fewer
model positions on a deliberately heterogeneous tiny Writer fixture. Require
a dense reference, exact KV checks including grouped cross-attention, and an
independent indexing mutation check. The acceptance target concerns this
CPU implementation. No historical inputs, chemistry, checkpoints, held
panels, GPU jobs, issuer changes or claims of BF16 graph equivalence.

### Synthetic budgets before execution

All commands use cpujob and zero GPU seconds. Memory figures are GiB.
Predicted per invocation including imports, with a corrective rerun if needed.

| Fixture | CPUs / cap / run limit | CPU-s predicted / minimum | RSS predicted / minimum |
| --- | --- | ---: | ---: |
| [Model scheduling](../../tests/test_discovery_packed_draw.py) | 2 / 3G / 42s | 3–12 (.0034 CPU-h) / 1.8 | .95 / .38 |
| [KV transfer](../../tests/test_discovery_packed_cache.py) | 2 / 3G / 37s | 3–8 (.0023 CPU-h) / 1.6 | .80 / .38 |
| [Independent RNG checks](../../tests/test_discovery_packed_rng.py) | 1 / 2G / 25s | 1.5–6 (.0017 CPU-h) / 1 | .75 / .35 |

Minimum work is loading PyTorch and the decoder, projecting synthetic
observations once per update and executing one dense and one packed forward
for each parity check. The packed workspace shares the dense cache's self KV
storage, with live prefix transfers on actual shrink events. Report measured
cost and the limits of the comparison. For a warmed paired timing with one
CPU thread, forecast 4–18 CPU-s (.005 CPU-h) including the fixture, with a
~2 CPU-s floor and the same model fixture RSS and admission.

### 2026-12-11 · CPU parity and resource use

The isolated implementation uses [packed_draw](../../scripts/discovery/packed_draw.py)
`c2da9734` and [packed_cache](../../scripts/discovery/packed_cache.py)
`82327843`. All 14 checks passed. All five files passed Ruff and format
checks. No physical inputs or accelerator were used.

| Job | Tests | Findings | Cost |
| --- | ---: | --- | --- |
| 37741 | 6 | Grouped caches, exact prefix transfers, overlap, disjoint tail copy, stationary rows, untouched future storage, masks and shared position. Generator and contextual Writer logits bitwise equal through 47 steps with 12→8→4 owners. | 1.45s pytest, .43 GB sampled anonymous, .46 GB including pages |
| 37746 | 3 | Every survivor count from 32 to zero, exact outputs and RNG on real decoder layers, independent layer batch counts, early stop and partial final chunk after context replacement. | 2.89s pytest, .42 GB sampled anonymous, .54 GB including pages |
| 37749 | 5 | Independent 32→8→4 Writer comparison, all per-step generator states and scores on 5/2/1 round schedules, 80/32/16 prefixes and both arm orders. Deliberately wrong packed offsets fail byte equality despite equal terminal RNG. | 3.485 process CPU-s, .845 GiB process RSS, .44 GB sampled anonymous |

The independent reader's process RSS exceeded its .75 GiB forecast by .095
GiB, with roughly .4 GiB attributable to file-backed imports. In a scripted
13-real-owner final slab, one deliberately delayed draw of a hidden duplicate
changed the native stop from 23 to 46 steps. Preserving only real owners
would change the EOS suffix and RNG advancement even if no real token before
its first EOS changed. The two arms still realign on the next round.

### 2026-12-11 · Timed CPU differential

37752 ran the same tiny [Writer](../../src/casmi/aligned/writer.py) with
two decoder layers, nonzero attention and contextual outputs, d=8 and a
six-token vocabulary. Each synthetic trajectory consumed its prescribed
inventory in a sampled order. All 1,024 lanes stayed in the multinomial.
Actual model widths were 1,024, 384 and 128 for 23 steps each. All sampled
tokens, both score tensors, remaining counts, terminal masks and RNG state
matched the dense step. One long owner never reached EOS and another reached
it exactly on the last step. This input deliberately tests varied lengths.

| One 69-step round | Dense | Packed | Ratio |
| --- | ---: | ---: | ---: |
| Model positions | 70,656 | 35,328 | 2.000× |
| Median CPU ms | 128.269 | 86.311 | 1.486× |
| Median elapsed ms | 128.485 | 86.547 | 1.485× |

Each variant was warmed once. Two A B B A blocks timed sampling and cache
movement after memory projection, with output comparisons outside timing.
1.086 scope CPU-s, 3.105 process CPU-s including imports, .452 GiB sampled
anonymous, .859 GiB process RSS. Reproduce using
`scripts/host/cpujob --mem 3G --threads 2 --time-limit 42s --name discovery-packed-draw-profile -- env CUDA_VISIBLE_DEVICES='' NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=1 PYTHONPATH=. .venv/bin/python tests/test_discovery_packed_draw.py`.

For future paired comparisons, `PackedWorkspace(model, vocab)` exposes the
same key and per-round reseeding as `PairedWorkspace`. This implementation
executes eagerly. No graph capture, BF16 equivalence, accelerator speedup,
real length distribution or score improvement has been measured. The frozen
issuer is unchanged. Before deployment compare actual paired graph captures,
including shape-dependent arithmetic, cache-copy cost, returned score bits,
terminal RNG and the downstream ordering of proposed structures.
