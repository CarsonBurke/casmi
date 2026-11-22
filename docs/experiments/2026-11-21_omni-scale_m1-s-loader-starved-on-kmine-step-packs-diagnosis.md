---
date: 2026-11-21
line: omni-scale
arm: m1-s-loader-starved-on-kmine-step-packs-diagnosis
status: legacy
result: m1 loader starved on scattered kmine reads (684 ms cold step, 42 MiB); step pack cuts it to 123 ms mean, 4.5 MiB; warm steps 83-86 ms, loader wait .006, GPU idle 0 (was .73-.96 wait)
topics: compute-infra, speed, omni
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 22912 at b2b89c7b
---
### 2026-11-21 · omni-scale: m1's loader starved on kmine; step packs · diagnosis, fix, measured (CPU)

**What failed.** m1 slice a (job 22567, 753 s) stopped itself for GPU
idle at step 1100. Its checkpoint was at 708. Loader wait was 0.01 at
step 200 and 0.98 by step 1000, and the GPU-idle share rose past the 0.20
kill line. Steps ran at 82 ms with a fed GPU.

**Cause (CPU, `data/tmp/omniscale_20261120/`: `train_loader_prof.py`,
`extent_prof.py`, `col_bench.py`, `row_split.py`, `nc_bench.py`).**
- **Rows per step.** An m1 step reads 483 distinct store rows: 146 from
  kgroups' fixed prefix and 336 appended. 64 of the 483 were already read
  by an earlier step.
- **Scattered reads.** Those rows sit in about 5,400 ranges over 14
  column files, plus about 450 spectra ranges. Of 12.6 MiB of records,
  the ranges touch about 182 MiB of 128 KiB extents (14x). The spectra
  need 0.23 MiB and touch 22 MiB (95x).
- **Cold steps.** One worker collates a cold step in 684 ms mean (p90
  1.12 s) and reads 42 MiB from disk. Six workers can't feed an
  80–105 ms step.
- **Why omni-kin2 coped.** Its steps on kgroups have the same structure
  but read 25 MiB at 243 ms cold. Within a run, a second pass over the
  same steps read 1 MiB per step at 30 ms, because its 36 GB store's
  steps reuse rows. kmine's 106 GB store reads each row about once an
  epoch, so caching can't help it.
- **Not decompression.** An uncompressed copy of one column read the same
  bytes and was only slightly faster (24 vs 17 ms a step).
- **Host contention made it worse.** Load ran at 56–62 on 24 cores, kswapd
  was busy, and other lines' jobs ran at nice 0. Profiles ran at idle CPU
  weight, so absolute times are inflated; comparisons are like for like.

**Fix (7bd8ced, 1237da4).**
- **Step pack.** A run's records are gathered in the order its steps read
  them: each step's distinct rows, ascending, packed again where a later
  step rereads them. The `train pack` stage builds it.
- **Reading.** `--step-pack` makes the collators read records from the
  pack, mapping a step's store rows to its pack rows. The batch buffer
  holds batch positions, so a step's batch is the store's byte for byte:
  tested on every step of both phases for group and rank units, and on 8
  sampled m1 steps over the real store. A run can resume onto a pack
  mid-way.
- **Checks.** pack.json records the plan digests, the store and its rows
  id, and the run refuses a mismatch.

**Built for m1.** 1,415,602 records over 2,832 steps (1,231,657 distinct),
37 GB. 791 s wall, CPU 825 s, anonymous peak 3.4 GiB. This first build
gathered in step order and read 499 GB (149 GB from disk) for 38.6 GB of
records, the scattered pattern again. Later builds gather once in row
order (one sweep a column) and permute into step order (1237da4).

**Result (CPU, cold, the same idle-weight host).** A step through the pack
collates in 123 ms mean (median 75, p90 258), reading 4.5 MiB from disk.
The store took 684 ms and 42 MiB. Six workers then supply a step about
every 20 ms against the GPU's 80–105 ms. Prediction for m1 resumed onto
the pack (job 22608, from step 708): loader wait under 0.05 and GPU idle
under 0.05 per window, the GPU-bound ~82 ms a step.

**Measured (job 22608, host load 81 to 91).** The prediction holds once
warm:

| window | ms/step | loader wait | GPU idle |
|---|---|---|---|
| store, 600–700 (slice a) | 114–155 | .73–.96 | .27–.46 |
| pack, 708–800 (first after compile) | 115 | .116 | .181 |
| pack, 800–1100 | 83–86 | .006–.007 | .000 |

Unrelated, seen while testing: `test_omni_loss_is_the_same_in_a_padded_shape`
failed 1 run in 5 on CPU (a gradient compared "to summation order"). It
predates this work.

