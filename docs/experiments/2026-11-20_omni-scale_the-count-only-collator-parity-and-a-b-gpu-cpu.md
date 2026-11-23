---
date: 2026-11-20
line: omni-scale
arm: the-count-only-collator-parity-and-a-b-gpu-cpu
status: completed
result: count-only collator gives exact edge-count parity (0 mismatches, W1 149,666,222 edges) and count_pass 2.87x faster on kgroups (61.6k to 176.8k inst/s), 7.18x on W1 (13.7k to 98.0k)
topics: speed, omni
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 22500 at b2b89c7b
---
### 2026-11-20 · omni-scale: the count-only collator, parity and A/B (jobs 22448, 22449) · GPU + CPU

**What.** `kpack.CountShape` and `CountCollator` (6a3759d) build the edge
count's batch from only the columns `gpumatch.count_edges` reads, at
RaggedShape's capacities and dtypes. Packing uses the same RaggedShape,
so batch boundaries are identical. `ktrain.count_universe` uses it. The
lattice path is unchanged. Benchmark: `tests/benchmark_count_collator.py`
(0a45b40, 0902a0b).

**Setup.**
- Same boundaries, A B A B, the second turn read.
- Host turns each run in a fresh fork, as a loader worker does.
- Pass: `ktrain.count_pass`, 4 workers, kinetics isotope rows, 400k
  contiguous keys, window cap 32.

**Parity: exact.**
- 0 mismatches against the reference count on every turn (4 turns per
  sample): rung 2 kgroups.npz and W1's edges.npz.
- Total edges equal (W1: 149,666,222).
- Widest window 9 (kgroups) and 12 (W1), both within the cap of 32.

**Results.**

| | kgroups (few molecules a batch) | W1 (about a molecule an instance) |
|---|---|---|
| buffer bytes | 2.43x smaller | 3.02x |
| payload bytes a batch | 2.43x | 3.23x |
| host CPU-s (40 batches) | 3.1x less | 29x |
| host wall | 11.8x | 36x |
| minor faults | 2.1x | 15x |
| count_pass, warm | 2.87x faster (61.6k to 176.8k inst/s) | 7.18x (13.7k to 98.0k inst/s) |
| loader workers' CPU-s | 3.7x less | 8.5x |

Outputs are in `data/tmp/omniscale_20261120/countab/`
(`host_kgroups.json`, `host_w1.json`, `pass_kgroups.json`,
`pass_w1.json`). `host.json` is from the benchmark before forked turns
and is superseded.

**Correction.** An earlier figure of 4.0k inst/CPU-s, sent before forked
turns, does not reproduce. Ragged is 15.3k inst/CPU-s on W1 measured in a
fork.

