---
date: 2026-11-20
line: legacy
arm: d18-historical-writer-q-precision-and-downstream-bindings
status: legacy
result: source-and-receipt inventory: sampler and D1 teacher both used BF16 autocast with FP32 logits and FP32/Float64 accumulation, so the same-token drift is upstream of the reductions; no reader switched precision
topics: inverse, likelihood-q
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 17185 at b2b89c7b
---
### D18 · Historical writer q precision and downstream bindings (2026-11-20)

Traced both historical A paths and the release/cross-writer q consumers.
The sampler and D1 teacher both used BF16 CUDA autocast for the network
and output head. Both cast the resulting logits to FP32 before taking
probabilities. The sampler and D1 teacher accumulated the chosen-token
scores in FP32. The archive's host drawing aggregation and D1's
spelling-buffer aggregation used Float64. The observed same-token
drift is upstream of these reductions. D16 shows that returning FP32
logits from BF16 operands substantially helps one control and leaves
a material residual on the other. No reader switched precision.

The unit fixture passes BF16 logits into native sample probabilities
and the masked teacher law, verifies FP32 results and sums 32 decisions.
Default-independent FP32 storage is explicit in the sampling score,
beam archive and forced-prefix accumulator. The fixture also checks
that BF16 rounding of the final sum would fail. No chemistry or
model evaluation was needed for this source-and-receipt inventory.
No new GPU runs or table reads were queued.
[Producer and consumer inventory](docs/history/q-precision-2026-11-20.md).

