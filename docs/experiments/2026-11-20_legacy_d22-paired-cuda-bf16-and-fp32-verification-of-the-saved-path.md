---
date: 2026-11-20
line: legacy
arm: d22-paired-cuda-bf16-and-fp32-verification-of-the-saved-path
status: legacy
result: q172005 path, incremental minus teacher logp: CUDA BF16 +.015980 nat, CUDA FP32 -.00000876, CPU BF16 -.135164, CPU FP32 -.00001928; FP32 reference clears 1e-4 gates, no production switch validated
topics: inverse, likelihood-q
parent: Frozen-f0 checkout-only merge
moved_from: ABLATIONS.md line 17852 at b2b89c7b
---
### D22 · Paired CUDA BF16 and FP32 verification of the saved path (2026-11-20)

On the same 44-token q172005 path, encode the native spectrum once
in BF16 and reuse that exact memory in both decoder arms. Compare
teacher forcing and incremental decode in BF16 and in IEEE FP32
with freshly projected FP32 caches. The one-path comparison uses
eager math SDPA in both arms. Incremental probabilities go through
the production sampler mask and log-softmax, which returns FP32.
The prior production-shape compiled CUDA replay is D16.

| Device and precision | Incremental minus teacher path logp | Max absolute token gap |
|---|---:|---:|
| CUDA BF16 | +.015980 nat | .034415 nat |
| CUDA FP32 | −.00000876 nat | .00001669 nat |
| CPU BF16 | −.135164 nat | .176714 nat |
| CPU FP32 | −.00001928 nat | .00001669 nat |

The controlled CUDA reference cleared the 1e-4 nat path and per-token
gates. BF16 drifts at position 1 on CUDA and position 6 on CPU, so
the position and magnitude depend on the execution. Both BF16 arms
already used FP32 probability reduction. The production score-buffer
dtype stays explicit as in D18. This confirms the reference
arithmetic. It does not validate a precision switch for the compiled
production-width writer or the stability of old teacher artifacts.

Job 22028 used the allocator override and completed on its first
attempt. Wrapper 4.2 s, CUDA event-bracketed interval 1.739 s
(includes host synchronization), peak device allocation .243 GiB,
3.13 scoped CPU-s, 1.968 GiB process RSS and 1.353 GiB scoped
anonymous. The latter two exceeded forecast. The scope had 1.275 GiB
of file pages at the anonymous peak. The CPU counterpart used
2.25 CPU-s, 1.074 GiB RSS and .595 GiB anonymous. Six decoder-law
tests passed. No population reread, q-store update or adapter fit.
[Predictions](data/tmp/denovo_precision_20261120/PREDICTIONS.md) ·
[Paired CUDA scores](data/tmp/denovo_precision_20261120/d22/cuda_positions.json) ·
[CUDA token positions](data/tmp/denovo_precision_20261120/d22/cuda_positions.tsv) ·
[CPU counterpart](data/tmp/denovo_precision_20261120/d22/positions.json).

D22 cross-device read on the identical saved token positions: CUDA
minus CPU is −.274711 nat dense and −.123567 nat incremental with
BF16 decoders, compared with −.006249 and −.006239 when both decoders
use the FP32 reference. Each device still encoded its spectrum in
BF16 independently. The residual is consistent with that encoder
difference and other device arithmetic, which this read does not
separate. It is smaller than the preregistered .01-nat residual
prediction. These are single-path observations. They do not re-estimate
D12's CPU-to-CUDA p99 on 660 drawings or establish that its difference
vanishes with FP32 accumulator buffers. Both historical reductions
already ran in FP32. Cached aggregation used .005 scoped CPU-s and
zero GPU. [Cross-device receipt](data/tmp/denovo_precision_20261120/d22/cross_device.json).

D7 precision-owner handoff. Published the 18 BOS-through-EOS token
paths, expected CPU FP32 masked and unmasked totals and historical
CUDA BF16 totals together with their 75 ordered physical scan rows.
Every stored chosen-token ID matches the archived D7 position
trace. The pack's legacy `spec_id` maps to a corpus array row. The
provider `spec_id` is a separate witness. Confusing the two caused
the first attempt to fail before output. The sealed CPU-only binding
used .718 scoped CPU-s, .321 GiB RSS and .158 GiB anonymous. Also
handed off the existing D12 660 path and 259 scan-pair inputs plus
their CPU/CUDA BF16 outputs. No new score or benchmark was run.
[D7 fixture](data/tmp/denovo_parity_20261119/fixture.parquet) ·
[Fixture receipt](data/tmp/denovo_parity_20261119/fixture.json).

