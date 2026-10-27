# Forward reduction result and canonical backend

The expensive strict reducer can be improved without changing model weights. This is an operator
result on a fixed padding-heavy fixture; it is not a leaderboard or whole-model speed result.

## Executed three-arm primitive

MLQ **15139/12075** succeeded once, exit 0, **27.290 s lease**, 26.337 s child wall, 24.943 s consumer.
Peak allocated GPU: 1,062,436,352 bytes. Child CPU: 26.018 user + 1.647 system seconds;
maximum child RSS 2,543,016 KiB. Startup, compilation, capture and all output writes fit the 120 s cap.

| Strict compiled CUDA FP32 operator | Median of three GPU replays | Relative speed |
|---|---:|---:|
| Archived scatter LSE, all sources | 1091.650 ms | 1× |
| Precomputed full stable segments, all sources | 245.240 ms | 4.45× |
| Guarded repeated-dummy collapse plus active segments | 0.261248 ms | 4178.6× |

All nine full 561600×42 native outputs match **byte-for-byte**, across repeats and arms. Finite/−inf
patterns agree; conditional analytical-bound violations are zero. The compiled scalar exp(0) control
passed every replay. Actual generated programs contain one amax/one accumulating index_put for the
baseline; two segment reductions/one copy for general; two segment reductions/two copies for collapse.
The producer's segment count of six included metadata strings; the independent AST count is two.

[Protocol and exact producer source](forward-segmented-lse-2026-10-27.json),
[result](../../data/tmp/forward_segmented_lse_20261027/result.json),
[independent raw review](../../data/tmp/forward_segmented_lse_20261027/result-review.json),
[resource receipt](../../data/tmp/forward_segmented_lse_20261027/guard-terminal.json).

The fixture has 1,900,032 sources, only 69,317 query-real sources and 1,830,715 identical finite
sources in one dummy group. Every output row, including empty and dummy rows, is retained. Source
review rejected an incorrect −inf-padding assumption before implementation; the model masks items
**after** this LSE. The shortcut has an actual finite, signed-zero-aware value-equality precondition.
Shared dummy indices do not establish that neural logits satisfy it.

The 10× point forecast substantially understated the shortcut's measured effect. Full segmentation
still takes 245 ms while collapse takes 0.261 ms; that points toward giant repeated-group processing
as a larger fixture cost than expected, without uniquely attributing native kernel internals.

GPU replay excludes the separately measured **2.013 ms value guard**, **1.565 s CPU descriptor
preparation**, input generation, transfer and output I/O. A changing production batch must pay its
own preparation and guard. The analytical FP32 bound remains conditional on stated library-rounding
assumptions; matching these outputs is not a global accuracy certificate. No gradient/backward,
production throughput or empirical neural dummy-equality claim follows.

## Canonical main implementation

**fc17d98** adds `pair_lse_backend="experimental_segments"` and explicit strict startup support.
The default remains `scatter`. Independent source review and **27 CPU/math/META/private-cache tests**
plus Ruff pass. The implementation uses the **general** route, not the conditional shortcut:

- `SegmentBatchShape` appends descriptors without changing the base layout, dataclass serialization
  or checkpoint parameters.
- Each actual host batch includes every pair, finite dummy sources and dense zero-length groups;
  it is validated again before GPU transfer.
- Experimental neural use requires eval/no_grad, strict policy admitted before CUDA, native BF16
  and no implicit precision or CPU substitute. Training remains unsupported.
- Existing candidate order, duplicate identity handling, shared cache and null unsupported scores
  retain their controls.

[Implementation review](../../data/tmp/forward_canonical_compat_20261027/implementation-review.json).
The dense fixed-shape implementation is not the compact grouping layout measured above; its GPU
compilation, neural parity and speed still need measurement. The shortcut remains a separate
promising direction with an unverified neural-value precondition.

## Next qualified software test

Reviewed job **15153** was submitted with one normal-priority lease/attempt and a **180 s total cap**.
[Exact preregistration](../../data/tmp/forward_canonical_nn_qualification_20261027/protocol.json),
[source/method review](../../data/tmp/forward_canonical_nn_qualification_20261027/review.json).

A named-field converter preserves the original 132 real spectra/1788 padding spectra, 61 candidate
items, 19 queries and 69 molecule units. The old raw buffer is not reinterpreted using the new layout.
Every common field, encoding constant and relevant encoder definition is checked; library names are
mapped explicitly. A small pinned 22-slot adduct asset and actual encoded bounds are checked. Both
main backends strictly load v2 step 5180 with 140 META state keys. Original training-time name metadata
is not reconstructed by assertion; the scope is a fixed software fixture, not scientific re-evaluation.
No new corpus records or cache featurization are used.

The three arms are canonical strict scatter/base layout; identical scatter/extended layout; and
experimental general segments/extended layout. Exact agreement across **all 1920 outputs**, warmups
and replays is required for the layout control **before** the candidate can execute. Any candidate
bit drift fails admission; speed does not waive parity. The point forecast is **3× neural replay speed
on this fixture**, with a 2× practical gate. Descriptor and transfer costs remain outside GPU-event
speed and inside total wall accounting. No result for 15153 is asserted in this preregistration record.

v3_set remains incompatible with canonical main: its seven extra config fields and 26 trained
fragment-attention tensors must be restored explicitly, rather than silently filtered. META loading,
source similarities and this future software test do not establish archive/main historical score
parity. Original 15094 remains failed; all holds, B1 STOP, discarded DiffMS direction and negative
trainer deferral remain unchanged.
