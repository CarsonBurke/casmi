---
date: 2026-11-26
line: codex-perf
arm: e2e-structure-parity-diagnosis
status: completed
result: "Token-row trim moves live atom states by up to .0685 and native likelihood by .0498. Fragment-chunk and formula-row trims independently preserve atom and row states and stay within 1.43e-6 likelihood error."
topics: speed, eval-protocol
code: scripts/iso_unfreeze/joint_step_perf.py
scratch: data/tmp/codex_e2e_perf2_20261126
---

## 2026-11-26

The cumulative compact replay 26763 reaches 200.49 ms but
fails shared-state parity. At step 0 its likelihood error is
0.04495 and 15 sampled candidate orders change. Isolate the
first native discrepancy by shrinking one of token rows,
fragment chunks, formula rows, or compact input tapes.
Compare exact live atom and row states, kinetic likelihood,
and edge log share on the same signed inputs and initializer.
Mask every padding row in these checks. Predict token-row
or fragment-chunk changes select different dense BF16 kernels.
Only qualify an isolated fast shape if a fresh common-state
training replay preserves the full parity gate.

The analytic minimum is one reference and four native
comparison forwards on each of four signed S2/S3 samples
from draws 0 and 5. Predict 1–8 useful GPU-s, 0.01–0.045
CPU-h, 2–4.5 GiB host and 4–8 GiB device. Declare 5G host,
10 GiB device, four CPU slots and a three-minute limit.

### Bounded native-only admission

The 10 GiB estimate covered backward activations for both
models in the paired replay. This diagnostic keeps one native
backbone forward live, with no head, optimizer or backward.
The padded S3 fragment intermediates are about 2.6 GiB.
Including the native graph, row and emission activations,
estimate less than 6.4 GiB allocator use. Submit a strict
6.4 GiB allocator cap and reserve 8 GiB in the queue, which
leaves margin for the context and libraries. Replace the
unstarted 26765 with the same qualified input and scope.

The narrower reservation also waited beside the v9 trainer.
Retain training's gradient-enabled forward dispatch while
discarding its unused saved-for-backward tensors. Reject any
backward inside this assay. The physical sample and comparison
are unchanged. This lowers the forward-only allocator limit to
5 GiB and the queue reservation to 6.25 GiB. Replace the
unstarted 26774 with that bounded diagnostic.

The shared controller leaves 3 GiB unallocated plus the
running job's registered growth allowance. Training's live
forward temporaries after saved activation release are
estimated under 3.8 GiB. Bind that allocator cap and declare
4.75 GiB to assay the same inputs within the shared envelope.
Keep 26776's larger reservation for the true backward replay.

Job 26778 was admitted with that reservation. It stopped
before the model loaded because the allocator API required
an indexed device. Use the current device and repeat the
same bounded assay.

### Measured isolation

Job 26779 measured all four axis bundles on the two signed
draws in both microbatch types. Every case preserved the
signed edge count. Token-row trimming moved live atom
states by .0500 to .0685 and log share by up to .3124. The
difference is present before fragment and kinetic likelihood
readout in the native `MoleculeEncoder`. Compacting only the
input tapes left atom states exact but moved S2 row states by
up to .0744. Fragment and formula trims each had exact live
atom and row outputs, and likelihood differences of zero to
1.43e-6. This is a forward diagnosis and neither isolated
trim qualifies training until its adjoint is checked.
The assay took 16 s and used 3.7 GiB device and 2.3 GiB
anonymous host memory.

[Native parity receipt](../../data/tmp/codex_e2e_perf2_20261126/structure-diagnosis.json)
