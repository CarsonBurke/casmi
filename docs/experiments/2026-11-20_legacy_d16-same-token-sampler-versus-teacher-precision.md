---
date: 2026-11-20
line: legacy
arm: d16-same-token-sampler-versus-teacher-precision
status: legacy
result: same 44 tokens score -10.685 incremental vs -11.130 D1 dense (CUDA BF16 paired gap .615 nat); FP32 paths agree within .00002 nat, BF16 gaps -.135/-.486; numerics not randomness
topics: inverse, likelihood-q
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 17099 at b2b89c7b
---
### D16 · Same-token sampler versus teacher precision (2026-11-20)

On the largest reported T-D gap (q172005 F-prefix draw 6), all 44 tokens
through EOS match D1 spelling row 2740295 exactly. The stored incremental
and D1 teacher scores are −10.685351 and −11.129838 nat. Replayed the exact
T-D encoder batch, eight-stem prefill and 512-lane incremental shapes on
CUDA. With forced tokens, the incremental score was −10.686325, within
.000974 nat of the archived draw. The D1-style masked dense decoder on
the same T-D memory scored −11.301307. The paired difference was **.614982
nat**, comprising .437172 from the first 16 forced positions and .177809
from the suffix. The discrepancy starts before the width change and
requires neither draw randomness nor different acquisition inputs. This
dense control uses one sequence and the T-D encoder. The remaining
.171469-nat difference from D1's historical dense score combines original
encoder and batch execution differences and has no separate attribution.

The same acquired views and fixed paths were passed separately through
eager incremental and dense CPU math-SDPA. FP32 path gaps were −.000010
and +.000020 nat for q172005 and q144187. BF16 gaps were −.135164 and
−.486466. Layer 0 had identical BF16 inputs and QKV projection outputs.
Differences appeared after attention and also in an FFN with equal
inputs. To separate output rounding from upstream error, reprojected
both saved final states using BF16 operands and a float32 result.
That changed the gaps to −.105543 and −.025389. Rerounding these logits
bitwise recovered both original BF16 logit matrices in both cases.
Widening the original operands as well gave −.056425 and +.023153.
Final logit rounding explains most of the q144187 gap and a smaller
part of q172005's CPU gap. Those fractions do not localize the CUDA
difference by operator. FP32 post-logit masking, log-softmax and summing
were already in place. The tests exercise both rounding amplification
on a minimal fixture and FP32 cache reuse including stale future slots.

News for D1: the clean-z archive statistics aggregate distinct raw paths
after canonicalizing each drawing. Their tape was not retained. D16
demonstrates a numerical discrepancy on exactly the same tokens, while
D1's archive-versus-cached drawing sum also depends on the spelling sets.
D16 cannot assign the historical excess to one of those mechanisms or
bound the error on the rest of the population. Keep q-based comparisons
under their stated engine/precision bindings. No served q law or
historical score store changed in this experiment.

The CPU rounding trace took 3.14 scoped CPU-s, 1.090 GiB RSS and .643 GiB
anonymous. CUDA job 22002 used 12.3 s wrapper time, with 2.63 s encoder,
.63 s dense decode, 4.44 s workspace/prefill and 1.25 s suffix windows
including any first-use compile and synchronization. Scope measured
12.25 CPU-s, 2.121 GiB RSS, 1.888 GiB anonymous and 1.636 GiB peak device.
The lease did not measure kernel-only active GPU time. RSS and anonymous
memory exceeded their forecasts. No new q-dependent experiment was
queued.
[Predictions](data/tmp/denovo_precision_20261120/PREDICTIONS.md) ·
[CUDA same-path replay](data/tmp/denovo_precision_20261120/cuda.json) ·
[Layer-level intervention](data/tmp/denovo_precision_20261120/layers.json).

