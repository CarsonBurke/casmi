---
date: 2026-11-11
line: legacy
arm: e2s-serving-path-local-rehearsal-on-the-full-pack
status: legacy
result: E2S serving rehearsal, 400 queries on 90.8M-row pack, RTX 5090: 181 s fp32 uncontended (pred 3-7 min), tower 76.6k structures/s, compiled 1.75x eager fp32; no T4 numbers
topics: speed, kaggle-serving
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10603 at b2b89c7b
---
### E2S serving path, local rehearsal on the full pack (2026-11-11; agent e2s-serve; job 19668; `data/tmp/e2s_serve_20261111/rehearse_full/work/all_0.json`, `tower.json`, `e2s_timing.json`, `tower_profile2.json`, `tower_levers.json`)

Kernel script in timing mode, 400 visible queries, full drawn pack (90.8M rows), untrained new tower
(pair_blocks 1), fp32, compiled, RTX 5090, 2 loader workers. Total 181 s. Predicted 3-7 min.
Stage seconds: load pack + windows 4.4 (page-cached, not a cold read); tower 52.3 device (4,005,850 unique
structures of 4,575,596 entries, 76.6k structures/s); readout 10.7 (13,402 cells); loader wait 15.9 (score stage
80.7); generation 91.2 wall (161 CPU-s, 0.40 CPU-s a query, pool seeds only, no analog seeds); score generated
4.5 (106,552 new structures; 2,882 of 109,434 products already in the database); write 0.75.
Memory: 3.1 GiB RSS main, 1.9 GiB largest child, 5.5 GiB GPU. Every query got 25 answers, 0 non-finite.
Tower rates (structures/s, width 32; job 19662 shared the card, so lower bounds): old tower eager fp32 16.2k,
compiled fp32 29.3k, compiled fp16 47.9k (clean, job 19651); new pair_blocks 1 eager fp32 29.4k, compiled fp32
79.7k, compiled fp16 108.9k; new pair_blocks 4 eager 16.7k. Eager fp16 = bf16 = fp32 within 3 % (19668).
One dynamic-shape compile (16 s) covers all widths and batch sizes. Compiled vs eager slots differ 2.6e-6 with
TF32 off, 9.5e-4 with it on (slot max 2.5): the gap is TF32, not the compiler. Warm collation 430-485k/s/worker.
Not measured: anything on a T4 (compile availability, bf16 rate, 4-core generation, cold pack read), analog
search time, rank agreement of half precision or TF32 on trained weights. Generation and scoring ran serially.
Second rehearsal of the reworked timing kernel (job 19676, 744 s for all steps, GPU shared with s0 training
throughout, so contended): full path bf16 136.4 s (tower 28.1 s = 142.6k structures/s, readout 12.7, generation
76.4); fp16 204.0 s (tower 74.6, readout 38.7); fp32 199.3 s (tower 74.7, readout 32.7). The bench in the same
job gives fp16 = bf16 = 132k/s compiled at width 32 (fp32 75.5k; eager 36.7k / 42.6k / 43.1k), so the bf16 run's
2.7x lead is read as contention, not precision. First compiled call 6.6 s, 1.6-1.7 s per further precision.
Compiled peak GPU memory 1.7 GiB half precision, 3.4 GiB fp32. Predictions (`predictions.txt`): readout 45-120 s
(got 10.7); bf16 total 150-180 s (136); compiled/eager 1.8-3x (1.75x fp32, 3.1-3.6x half); bf16 = fp16 within
15 % held at widths 32 and 48, failed at others by up to 1.6x either way. torch.compile's default worker pool
(one process a core, about 0.4 GiB each) was part of the memory load behind the oomd kills; serving now compiles
in-process and e2s jobs run with TORCHINDUCTOR_COMPILE_THREADS=2.
Third rehearsal (job 19694, 1,182 s for all steps; review fixes, per-step cold compiler caches; GPU heavily
shared, bench compiled fp16 at width 32 was 65k/s against 132k in 19676, so not rate readings): full path fp16
222.4 s, fp32 234.7 s, bf16 212.8 s, fp16 repeat 223.5 s. Cold compile 25-32 s per precision in the bench and
about 34 s inside each full path (19676's 1.6 s for a second precision was an on-disk cache hit); one compiled
graph per process; peak GPU 6.58 GiB over all bench cells (eager fp32). 19668 remains the only uncontended
full-path number (fp32, 181.5 s) and predates the per-step cold compile.

