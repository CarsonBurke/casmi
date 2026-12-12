---
date: 2026-12-11
line: discovery
arm: packed-draw
status: planned
topics: writer, generation, retrieval-recall
result: unknown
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
