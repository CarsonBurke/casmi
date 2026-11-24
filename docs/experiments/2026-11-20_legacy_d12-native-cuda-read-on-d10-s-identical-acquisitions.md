---
date: 2026-11-20
line: legacy
arm: d12-native-cuda-read-on-d10-s-identical-acquisitions
status: legacy
result: CUDA BF16 repeat of D10 on 132 queries: A own-minus-donor -.0265 (CPU -.0379), F surplus .356 [.258,.455]; CPU-CUDA A path logprob p99 .70-.95 nat
topics: forward-model, inverse
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 16895 at b2b89c7b
---
### D12 · Native CUDA read on D10's identical acquisitions (2026-11-20)

After the 18-path D7 diagnosis was reported, job 21954 repeated A's native CUDA
BF16 score on exactly D10's 132 matched queries, 660 drawings and 259 scan pairs.
It reused the archived physical F rows. A own-minus-donor preference is −.0265
(CPU −.0379). F surplus is .356 [.258,.455] overall, and .403 [.303,.498]
on the 119 F-readable queries. Masked and unmasked candidate win fractions
coincide. CPU-to-CUDA A path log probability absolute p99 is .699 nat for own
and .945 for donor, with maxima .938 and 1.117. This is teacher-to-teacher
device variation on these token paths. The historical archive still lacks the
raw sampled tokens needed to assign its drawing-level mass discrepancy.

Writer wall was 8.64 s on a 14 s reservation (55 s lease limit), 4.57 CPU-s,
1.834 GiB process RSS, 1.127 GiB scoped anonymous and .694 GiB device.
The process RSS and anonymous forecast overruns were .384 and .077 GiB.
The scope had 2.61 GiB file pages at the anonymous peak, including mmap-bound
writer inputs and checkpoint pages. Individual process allocations were not
sampled. The small experiment used 57,738 active vs 71,280 scheduled positions.
Batch padding inflated token work 23.5%. The approved adapter will extract just
one state per distinct needed prefix.
[Predictions](data/tmp/denovo_crossed_cuda_20261120/PREDICTIONS.md) ·
[GPU result and resources](data/tmp/denovo_crossed_cuda_20261120/result.json).

