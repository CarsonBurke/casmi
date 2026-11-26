---
date: 2026-11-25
line: iso-rag
arm: e2e-staged-routes
status: completed
result: "On 64 signed fit, held, NP500 and H1 batches, staged library routes take 0.481–0.594 ms per supported forward + VJP vs 8.596–10.121 ms dynamically, with zero route syncs, exact posterior VJPs and 1.43e-6 max feature error."
topics: library-matching, analogs, speed, eval-protocol
code: src/casmi/isoformer/library_route_plan.py
scratch: data/tmp/iso_rag_20261125/e2e-staged-routes
---

## 2026-11-25

Replay the 64 sealed fit, held, NP500 and H1 route-dose batches on
the production CPU collation path. Bind each signed site and fragment
row to the final retained peak and candidate layout. Build one
formula CSR per supported candidate so scans and measured peaks can
reuse its drawn fragment slots. The keyed join uses the emitted
instance peak and formula, so exact carrier and isotope item identities
and the live denominator remain owned by native emission. Both arms
use the same staged forward, with detach/live changing only the
derivative through the native responsibility.

Prediction: stage only signed support on CPU, with a median under
3 ms for the sampled cases. Staged output and VJPs should match the
original dynamic graph within absolute 2e-6, and detach/live forward
bits should match exactly. Compare repeated interleaved GPU timings
of the dynamic join and weighted reduction, the fully cached trace
floor, and the staged join and weighted reduction on the same 64
batches. Predict zero CUDA runtime synchronizations in the staged
operator and a median forward plus VJP under 2 ms on supported
batches. Include the natural no-support case, where no route kernel
or incidence transfer is required. This measures the route readout,
without model training or a change to the route weight model.

CPU work includes one native replay of 705,427 edges, with measured
previous cost about 0.045 CPU-h and 2.11 GiB anonymous peak. The analytic
minimum is 0.03 CPU-h to read, stage and replay the fixed cohort plus
1.2 GiB to hold the model and native cases. Predict 0.04–0.11 CPU-h,
1.3–3.3 GiB anonymous peak and under 220 MiB written, with 5G memory
and four CPUs on cpujob. GPU work is the three resident contractions
and their responsibility VJPs, with analytic minimum 0.6 GPU-s and
about 0.8 GiB including runtime and loaded cases. Predict 1–10
useful GPU-s and 0.9–1.5 GiB device peak, with 2 GiB VRAM, 3G host,
two slots and a 90 s limit. The CUDA input must match the staged
geometry digest.

### Counted-zero correction

The first timing used the signed retained-ion support before consulting
the sealed per-instance edge totals. NP500 bag 464 has two signed peak
positions and zero emitted edges, so the first version still entered
the staged operator. Use the existing archive's exact zero counts
to remove those instances during CPU staging. This leaves positive
count instances subject to matching at their particular emitted peak
because the archive stores instance totals. Predict bitwise parity
between the two staged arms, the same posterior VJP on supported
entries, and zero sparse operations on this natural null. Replay
the same cohort once under the earlier CPU cap and a 1 GiB GPU
reservation based on the first measured .8 GiB peak.


### Measured production staging and contraction

CPU 26536 sealed 64 cases after replaying 705,427 counted edges.
Median staging was 1.776 ms, with a 16.04 ms maximum. The full
export took 142.9 CPU-s and peaked at 2.50 GiB anonymous memory.
Each staged peak's instance ID and candidate index matched the
finalized native bag. There were 13,625 signed peak positions in
63 supported cases. Of these, 2,075 spanned multiple 16-edge
kernel blocks, with at most 73 emitted items in one retained peak.

GPU 26538 ran three interleaved orders with two calls per case
on the RTX 5090. All staged detach/live forward bits matched.
The maximum absolute difference from the dynamic/cached
weighted features was 1.43e-6. VJPs to the native item posterior
matched exactly. Both arms use the same guarded weights and
drawn uniform route probabilities. Summation order accounts for
the measured feature delta.

| Lane | Cases | Dynamic forward + VJP | Cached trace + VJP | Staged forward + VJP |
| --- | ---: | ---: | ---: | ---: |
| Fit | 16 | 8.596 ms | .737 ms | .594 ms |
| Held | 16 | 8.732 ms | .669 ms | .481 ms |
| NP500 K128 | 15 | 10.121 ms | .715 ms | .522 ms |
| H1 K128 | 16 | 9.690 ms | .684 ms | .494 ms |

The measured staged contraction used zero CUDA runtime
synchronizations. The dynamic join used seven per supported
case. The remaining NP500 bag carried signed sites and two
scorable instances, both with zero counted edges. Staging
produced a zero host count on that bag, so production dispatch
skips the sparse contraction and still evaluates the independent
exact-scan comparator. Positive-count instances can contain a
signed peak with no individual match. The keyed join returns
zero on those peaks using the emitted table.

The bounded profile used 19 s wall, 1.7 GiB peak host anonymous
memory and .8 GiB process VRAM. PyTorch reserved 140 MiB.
These are post-emission contraction timings. Peak layout checks,
complete model training, selection metrics and deployment timing
were outside this profile.

[First CUDA timing](../../data/tmp/iso_rag_20261125/e2e-staged-routes/cuda.json) ·
[Counted CPU staging receipt](../../data/tmp/iso_rag_20261125/e2e-staged-routes/counted-geometry.json) ·
[Counted CUDA profile](../../data/tmp/iso_rag_20261125/e2e-staged-routes/counted-cuda.json)

CPU 26540 passed 152 tests with six deselected. Five are
GPU-marked tests. The existing lattice-count test calls CUDA
without a GPU mark and was excluded from the CPU-only rerun.
`python -m casmi.records check` passed.
