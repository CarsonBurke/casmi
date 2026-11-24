---
date: 2026-11-19
line: legacy
arm: d7-priority-parity-diagnosis-of-astra-s-18-canonical-drawing
status: legacy
result: parity on 18 identical token paths: incremental vs D1 teacher max .000029 nat FP32, .49 nat BF16, so gaps fit BF16 attention rounding; historical compiled CUDA sampler numerics unresolved
topics: generation, eval-protocol
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 16724 at b2b89c7b
---
### D7 · Priority parity diagnosis of Astra's 18 canonical-drawing gaps (2026-11-19)

Astra's `same_canonical` joins on the output drawing. The historical reach reader
deduplicates raw token trajectories at first EOS, canonicalizes their structures,
then saves the logsumexp of the drawn structure's distinct sampled paths. D1 sums
its fixed nine token paths. The historical reach table omits the underlying tokens,
so overlap and log probability of matching historical draws remain unknown. Under
the hypothetical common numerical law, the archive-to-cache ratios imply at least
.698 of sampled drawing mass outside D1 in every one of these 18 cases (median
lower bound .884). The inference is conditional on parity for the historical run.

Force the exact D1 canonical token paths for these 18 queries through both readers
in the archived aligned checkout. Checkpoint, query acquisition selection and
formula counts agree. Both branches use the same unaugmented evidence. The
sampler uses temperature one, the formula mask, first EOS and a summed score.
Run independent eager CPU readers with math SDPA and report per-position scores.

| Comparison over 18 identical token paths | FP32 maximum absolute difference (nat) | BF16 maximum absolute difference (nat) |
|:---|---:|---:|
| Incremental vs D1 teacher | .000029 | .492628 |
| Incremental vs saved D1 CUDA teacher | .535363 | .527205 |
| Incremental vs D1 on the EOS position | 0 | 0 |
| Native unmasked teacher vs D1 unmasked | 0 | 0 |

The formula mask adds at most .000651 nat, median .00019. The observed BF16
difference on exact paths is compatible with attention and rounding differences.
This read leaves the historical compiled CUDA sampler's numerics unresolved. Native
q is an unmasked token sum on the fixed inputs checked here. Candidate features on
other evidence or lengths require separate validation. D6 supplies an actual
sample-tape comparison with the newer RNG-fixed T-D runtime.

The first attempt hit a rank-one-mask restriction in fused CPU SDPA. Systemd recorded
6.96 CPU-s and 2.3 GiB total peak memory before it exited. The math-SDPA read used 10.21
scoped CPU-s, 1.168 GiB process RSS, .750 GiB peak anonymous and zero GPU. It scored
775 active and 972 scheduled positions per reader/precision. The scalar bridge used
.096 CPU-s. Reported to the lead and Astra.
[Predictions](data/tmp/denovo_parity_20261119/PREDICTIONS.md) ·
[Path scores](data/tmp/denovo_parity_20261119/paths.parquet) ·
[Per-token scores](data/tmp/denovo_parity_20261119/positions.parquet) ·
[Scope and totals](data/tmp/denovo_parity_20261119/result.json) ·
[CUDA bridge](data/tmp/denovo_parity_20261119/bridge.json) ·
[Replay](scripts/denovo/canonical_parity.py).

