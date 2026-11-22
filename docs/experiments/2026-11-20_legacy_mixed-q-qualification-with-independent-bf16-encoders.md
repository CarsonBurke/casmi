---
date: 2026-11-20
line: legacy
arm: mixed-q-qualification-with-independent-bf16-encoders
status: legacy
result: pre-registration only: mixed q (independent BF16 encoders, FP32 decoder) on 18 D7 paths at .006 nat and 1.5x service gate; read in 2026-11-20_legacy_mixed-f-qualification-with-independently-encoded-fragment.md (22204: fails both, 2.387x)
topics: speed, kaggle-serving
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 19950 at b2b89c7b
---
### Mixed q qualification with independent BF16 encoders

Use all 18 D7 paths and the exact D16 q172005 tape. Each device
encodes the observed acquisitions in its own BF16 execution, then
uses the same IEEE FP32 decoder and projected FP32 KV in teacher
and forced incremental paths. Require .006 nat on both matched
formula-masked paths and independently across devices. Keep native
unmasked teacher as a separate cross-device measurement. Time five
production sampler replays at width 512 and length 162 under each
mode on one shared CUDA BF16 memory. Include the compiled D16
width-eight prefill and cache transfer replay. Report the 1.5×
device-service gate independently from numerical agreement.

Forecast CPU .003 CPU-h vs .001 minimum, .8 GiB scoped anon vs
.35 and zero GPU. CUDA predict 25–75 wall-s, 9–20 GPU-s versus
about 7 GPU-s of packed replay service, .02 CPU-h vs .004 minimum,
3.4 GiB scoped anon vs .5 and 3.8 GiB device vs 2.5 for the FP32 KV
working set. Lease 110 s with the allocator override.

