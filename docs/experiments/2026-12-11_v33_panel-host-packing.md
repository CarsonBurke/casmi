---
date: 2026-12-11
line: v33
arm: panel-host-packing
status: completed
topics: speed, compute-infra, eval-protocol
result: "Two-worker host prefetch with sparse offset and payload hints cut warm packing from 379 to 86 ms/bag on 12 multi-scan queries and 215 to 160 ms/bag on six heavy cases. CPU only."
---

## 2026-12-11: panel-host-packing (v33)

### 2026-12-11 · Prediction before profiling

[Joint training record](2026-12-11_v33_joint-forward-pairformer-factorial.md), 35945. Warm full-slate host packing on 32 queries used 687 ms/bag sequentially versus 195 ms/bag with four workers. The repeated upgrade of status-1 heavy rows was expensive. This test asks how much CPU time is left on a second pass after using the registered, generation-checked heavy_3cut_v1 store.

Use 12 evenly spaced multi-scan questions in the first shard of eval_1012_v13cond. Keep the entire candidate slate and up to four scans. Batch size one. Compare two-worker prefetch with sequential prepack after filling missing heavy rows once. Use fresh reader and LRU per pass, same file cache, interleaved sequential, parallel, sequential, parallel. Exclude store construction from timing. Include one initial two-worker fill for context. Check shape and molecule/scan order, and a digest of used fragment and formula columns separately from timing. Record status-1 count and bytes, first-touch timing and host buffer size. Predict warm below 100 ms/bag and 1.2–2× wall speedup with two workers given enough heavy rows. A different sample and warm cache make direct comparisons with 35945 descriptive only. No model inference or checkpoint reads.

Cost 0 GPU-s. Floor one 112 MiB shard read and one packed batch per pass, several GiB of reads/gathers at RAM bandwidth plus first-touch fragmentation for uncached rows. Estimate 15–50 CPU-s, 1.8–3 GiB RSS including mmap, versus a resident floor of PyTorch/Numba, one shard, and up to three buffers. Use cpujob with 4G, two CPUs and a 95s cap, total CPU-h under .04. Unit fixtures on synthetic data under separate 3G cpujob, expected 10–20 CPU-s including imports, approx. 1 GiB peak. Use logs as evidence. The persistent row subset is part of the registered shared store.

### 2026-12-11 · Host profile and I/O hypothesis

35991 drew shard positions 0, 46, 96, 142, 185, 233, 279, 322, 369, 414, 463, 511. 2–4 scans and 463–608 candidates each, 7,043 unique drawings of which just 19 status-1, 921,744 new overlay bytes. Initial fill 684.86 ms/bag. Sequential vs async2 pass 1 839.71 vs 457.82 ms/bag. Pass 2 816.89 vs 477.93. Overall 1.77×, much slower than expected. Separate checks identical SHA256 86ba6374…372523. Host buffers mean 31.29 MB, max 118.58 MB. 19.40 CPU-s, peak RSS 2.31 GiB, .89 GiB anon, 3.80 including file pages. 35997 passed 38 CPU tests including bitwise natural and intervened scores, order/row/scan corruption and changed policy. Peak anon .58 GiB.

Sequential 10s wall / 1.4–1.8 CPU-s suggests page faults on random molecule columns and offsets on the 1.3 TiB shared store. [Existing MADV strategy](2026-11-27_e2e-v10-cascade_stage1-bienc-v1.md) applies random-page advice to row payloads. Group offsets have no such advice. Compare current two-worker pack to adding a worker-side MolStore.read_ahead before each batch, then additionally marking the offset and status mappings random and issuing their sparse read-ahead first. Interleave A B C C B A with fresh readers on the same 12 questions. Predict >2× for C over A if storage dominates, smaller gains on B. Include process disk bytes and major faults. Same observer, no GPU or additional writes, 4G cap, two CPUs, 85s. Read/gather one shard plus six passes minimum, 15–45 CPU-s expected with <.04 CPU-h total including 35991 and 35997. Peak RSS expected 2.5 GiB, memory floor unchanged.

### 2026-12-11 · Sparse I/O and heavy-row stress prediction

36002. A 520.16/237.82, B 167.61/109.52, C 102.12/69.41 ms/bag. Average 378.99 → 85.77 (4.42×), summed major faults 81,133 → 7,233 and process disk reads 1,459 → 451 MB. 13.84 CPU-s and 3.22 GiB peak RSS (.997 anon and 3.80 incl file pages in the job cgroup). The first pass includes initialization. Last A to first C alone also exceeds 2×. Under shared admission the page cache may warm or turn over. Earlier samples had very few heavy rows, so generalization is uncertain.

Test the integrated path on a separate sample from the second development shard. Take six multi-scan questions equally spaced in shard order among those with 30–90 status-1 slots. If fewer than six, retain those available. First fill the selected heavy cache once under treatment C then alternate A C C A with fresh readers. Compare process reads, major faults and timing again, with separate hashes for both modes on molecule, scan and used fragment/formula columns. Predict 1.2–4× with less room if heavy rows dominate. Max 540 new rows. No GPU. First touch and checks included in job budget, 25–45 CPU-s anticipated, 1.5–3 GiB peak RSS for torch plus one shard and three buffers consuming roughly 0.5 GiB. Cap 4G, 2 CPUs, 75s. Earlier tests and profiles used under .02 CPU-h.

### 2026-12-11 · Heavy-row read and residual work

36008 selected shard-1 positions 40, 81, 140, 221, 303, 474. 2,953 unique drawings including 327 heavy, all new, 16,986,884 overlay bytes. Integrated first touch C 609.80 ms/bag. Warm A 226.53/203.45, C 166.86/153.72 ms/bag, 1.34×. Major faults 10,867 → 2,355. Equal scan/molecule/fragment/formula digest eadfc10d…b33b2c. CPU 18.82s, peak RSS 2.96 GiB, 1.59 GiB anon. 36007 passed 75 CPU tests, .65 GiB anon.

The two C passes read 257 MB vs 192 MB for A, despite the overlay. C hints all base fragment columns, whereas status-1 rows normally consume only their atom and bond columns. Compare C D D C with the same six questions, D skipping hints for those base fragments. Measure advisory bytes for those rows, process reads, faults, numerical hashes and latency. Predict some volume saving with uncertain latency (±20%). Work minimum four host passes, no extra overlay writes or GPU. Expected ≤20 CPU-s and 3 GiB peak RSS at 4G cap, 2 CPUs, 48s cap.

### 2026-12-11 · Final choice

36013 C 305.86/134.71 ms/bag, D 151.94/150.59. The first C read 394 MB, the other three passes less than 1 MB combined. D avoided hints for 17.42 MB of base fragments. Same eadfc10d…b33b2c checksums. CPU 15.41s, peak RSS 2.67 GiB, 1.16 GiB anon. Differences in page residency prevent attributing a benefit. Keep C, which uses the standard MolStore read-ahead for every payload and covers cold overflow suffix reconstruction. This can read unused base fragments when an overlay hit supplies the full selected set.

The panel CLI uses two workers at depth two by default, capped by the CPU grant. Shared molecule caches use the existing heavy-row store. For the original path use `--async-pack-workers 0 --no-persistent-heavy-overlay`. Full, independently truncated, no-template, swapped-prior and same-formula permutation passes preserve the original ordering and batch boundaries. The two inference interventions each regenerate their candidate-dependent peak axes. The score receipt includes the heavy-row recipe and, when comparing the training policy, the selection tape. The report includes consumer wait, actual worker count and largest host buffer. Test files `test_v33_panel_prefetch.py` and `test_v33_joint_validation.py` check numerical equality on synthetic data, swapped scans, changed candidate slates and worker shutdown. No GPU speedup or accuracy claim follows from these measurements.
