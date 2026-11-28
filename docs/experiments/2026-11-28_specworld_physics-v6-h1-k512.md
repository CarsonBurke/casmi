---
date: 2026-11-28
line: specworld
arm: physics-v6-h1-k512
status: completed
result: "On the same 38,814 H1 K512 offers, pass-11 lattice v6 .19044 vs Physics-v5 .57580 MRR@25, paired −.38535 [−.45241, −.31825]. Proposal recall identical at 128/154. Registered SwapGuard perm .10193 fails and rho .08404 passes."
---

## 2026-11-28: physics-v6-h1-k512 (specworld)

Replay the pass-11 Physics-v6 EMA on the original signed legacy-first V7 H1
K512 slate. The [native Physics-v5 read](2026-11-28_ranker-union_producer-crossfit.md)
measured .57580 MRR@25 on those 38,814 offers (154 queries, 128 truths
proposed). Predict the v6 model will trail v5 by at least .10 MRR@25,
given its .05726 on the archived H1 K128 lane. Preserve every drawing,
physical scan, and proposal absence. Freeze both score arrays before
reading truth, then report expected-tie MRR@25 and a paired 5,000-draw
family interval.

Use the verified bitwise-identical v6 EMA published by the registered
continuation. Project existing graph/spectrum arrays for 576,125 pairs.
Based on the H1 K128 projection and replay, budget 45–150 CPU-s for
projection, 1–3 GiB anon with a 4 GiB cap and four CPUs, and a GPU useful
replay floor of 10–20 s plus up to 120 s of cold graph setup. Declare
5 GiB host, 6 GiB VRAM and 210 s for scoring at priority 2. The resident
floor is the peak row batch and shared shape buffers, about 2 GiB on
device. Truth join budget 5 CPU-s and .8 GiB anon.

### Endpoint decision and registered-panel replay

Pass 11 reached probe NLL 2.38133. Pass 12 worsened to 2.38806, one
stale pass against the registered two-stale requirement. The lead later
authorized reading the pass-11 EMA at one stale pass and superseded the
continuation authorization. By receipt of that decision the previously
authorized continuation had already finished. Its three probe reads
were 2.38445, 2.43625 and 2.38017. None cleared the .003 minimum
improvement and its released checkpoint retained all 154 pass-11 weight
tensors bitwise. The registered-panel results already issued under the
two-stale rule therefore apply to the one-stale selection as well. The
K512 read uses the same released weights and involves no further fit.

| Registered panel | v6 MRR@25 | Forward-v4.0 | Paired delta, 95% interval |
|---|---:|---:|---:|
| W1 disjoint | .07565 | .31537 | −.23972 [−.25788, −.22168] |
| NP500 table | .30666 | .59727 | −.29061 [−.32857, −.25118] |
| NP500 K128 | .29439 | .59651 | −.30212 [−.34017, −.26419] |
| H1 K128 | .05726 | .21624 | −.15897 [−.21128, −.10760] |

SwapGuard permutation MRR@25 .10193 fails the .090 gate. Median
wrong-spectrum Spearman .08404 passes the .15 gate. The standard frozen
E2E blend reduced MRR@25 on every right-spectrum panel.
[Continuation and registered-panel read](2026-11-28_specworld_physics-v6-continuation.md).

The original job's warm update averaged 343.96 ms wall and 343.51 ms
across its CUDA events, with sampled per-process SM at 39.06%. Its
3,421.54 s total covered 12 passes. The close wall and event timings
leave little host-side delay outside that interval. A shared device can
add wait inside the event interval and suppress the sampled SM figure.
The later continuation averaged 166.2 ms and 61.71% sampled SM under
different load. A device trace is needed to separate contention from
time and utilization inside the count-trie and graph kernels.
The fit evaluates 654.8M live prefix states and 1.53B isotope edges per
pass. Static cost buckets averaged 201 ms CUDA at the light end and
1,183 ms at the heavy end. The per-prefix gathers, routing and count
head in `node_log_prob` are the first trace targets because they scale
with this measured expansion.

### Fixed-slate replay

The original scored V5 shape, with a 512-pair bound, reduced projection
from 10,313 tiles to 1,338 while preserving all 576,125 physical pairs
and 156,576,106 exact isotope edges. The initial GPU replay was
cancelled before admission. The replacement projection (CPU 28812)
used 41.18 CPU-s in its measured projection scope, .98 GiB peak anon
and 1.139 GB of compact output. Its label-free tape binds the original
drawing bridge, packed acquisitions and sidecar. The two endpoints
differ in their likelihood and share the exact same drawn candidates,
scan ordinals, and bag-sum aggregation.

GPU 28813 scored all 576,125 pairs in five static shapes. The device
replay scope took 129 s, 178.82 CPU-s and 2.90 GiB anon. PyTorch reserved
.97 GiB and mlq measured 1.7 GiB device peak against 6 GiB declared.
Padding expanded 73.97M live prefixes to 115.57M and 156.58M live
isotope edges to 271.10M. This read includes cold graph setup and shared
device execution.

| H1 K512 fixed-slate result | MRR@25 | 95% family interval |
|---|---:|---:|
| Pass-11 lattice v6 | .19044 | [.14011, .24271] |
| Physics-v5 | .57580 | [.50437, .64209] |
| Paired v6 − v5 | −.38535 | [−.45241, −.31825] |

The label join (CPU 28819) covered 154 queries and 143 families with
5,000 paired resamples. Both models had the same 128/154 truths
available. The ranking deficit accounts for the full paired difference
on this slate. This comparison controls proposal support and exact
drawings. The models differ in their representation and training
objective, so the ranking deficit does not identify either causal effect.

[Signed replay](../../data/tmp/specworld_physics_v6_20261128/h1-k512/score/manifest.json) ·
[Paired report](../../data/tmp/specworld_physics_v6_20261128/h1-k512/report.json).
