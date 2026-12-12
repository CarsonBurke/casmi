---
date: 2026-12-11
line: v33
arm: physical-grid
status: completed
result: "CUDA BF16 36902 recovered all four outputs on 9,212/9,212 votes and both reversed and repeated copies. 18 calls of 512, zero errors in 4,007,220 scalars. 42.11% fewer ion rows to normalize."
topics: forward-model, speed, neural-ranker
---

## 2026-12-11: physical-grid (v33)

### 2026-12-11 · Registration

[36736](2026-12-11_v33_response-physics.md) evaluated 11,602 Forward instances for 10,749 unique measured scan and molecule keys, including 853 synthetic odd-width duplicates. The 9,212 votes have 355,434 measured ions and 18,424 candidate slots. [36715](2026-12-11_v34_response.md) froze the physical reader and its scaling. Retain a flat FP32 physical tensor per actual scan and graph directly from Forward, never match m/z again, and reuse it for every requested pair. Provide an explicit index for each ion including tied masses, empty scans and top-48 truncation. Compare candidate pairs only within a supplied scan and formula group, after the issuer has selected its eligible rows. Avoid all repeated and reversed reader evaluations via signed de-duplication. Query context and evidence stay independent of alternative scans.

Require exact reconstruction of all existing transfer observations and global values in their original order. On the first 512 unlabelled votes compare all four outputs of the frozen physics reader to the expanded reference using the same CPU BF16 settings and fixed shape. Check reversal, duplicated requests, empty inputs and mismatch rejection separately. Compare against direct Forward extraction on the first small repeated-scan group with the frozen foldA checkpoint on CPU. Predict exact equality for identical physical model outputs. Repacking changes BF16 geometry and warrants its own numerical check. Count unique work with and without duplicates across the transfer tape. No judge arrays, other spectrum, labels, historical decision, ranking results or confirmation inputs. No retained artifacts.

CPU fixtures via cpujob with 2G and one CPU for 38s, minimum ~3 CPU-s/.5 GiB runtime and a tiny graph, estimate 6–17 CPU-s and ~1 GiB RSS. Real verification via cpujob with 4G, two CPUs for 65s. Minimum 3 CPU-s and .8 GiB to authenticate arrays and initialize one checkpoint. Forecast 9–32 CPU-s and ~1.8 GiB RSS including mappings, peak 2.8 GiB. No GPU submissions. A possible CUDA check would compare the already archived physical tensors and frozen reader only, avoiding 13.23 s of duplicate Forward work.

### 2026-12-11 · Exact CPU replay

[PhysicalGrid](../../src/casmi/v34/physical_grid.py) indexes selected centroids by their original acquisition ordinal and binds the packed scan and molecule rows to the supplied Forward output. [score_unique](../../scripts/v33/physical_grid.py) computes only missing physical rows when given a set difference by the caller. Graph-first packing can group multiple scans into one shared graph forward. Two CPU workers at most prepare ordered host buffers. [The verifier](../../scripts/v33/physical_grid_check.py) authenticated the transfer observations, physics channels, reader and checkpoint before comparisons.

- 36851 reconstructed every FP32 channel and offset for 9,212 votes on 1,639 scans exactly. 10,749 valid instances replace 18,424 candidate slots, or 11,602 instances under the previous deduplicated packer. This removes 853 redundant Forward slots, 7.35% relative to that packer. There are 411,540 observed ion rows for the unique keys vs 710,868 for the expanded pairs. The standardizer therefore transforms 42.11% fewer rows. These are work counts. The speedup depends on packing, fragment sizes and reuse.
- The first 512 transfer votes and their duplicates and reversals needed one 512-wide BF16 reader call. Zero differences across margin, direction, intensity and per-ion contributions. An independent foldA CPU Forward check used the first qualifying odd scan, 5 votes, 5 graphs and 90 measured ion rows. Maximum errors in ions and global scores were both 0 against extraction on identical outputs and against an independently repacked legacy Forward. This last check covers one FP32 CPU group. New BF16 block boundaries require separate numerical checks.
- CPU job 36851 ran 7s at 5.82 CPU-s, 1.26 GiB peak RSS and .69 GiB anon. 36821 passed 10 tests before bounded prefetch. 36874 passed all 12 including two-worker ordering, one-CPU fallback, graph-first ordering and rejection of wrong molecules, acquisitions or conflicting duplicates. 6s wall, .57 GiB anon, 1.02 GiB including page cache. The optional graph ordering changes the order of the returned flat keys. Use keyed pair lookup or explicitly unpermute.

### 2026-12-11 · Optional all-vote CUDA verification registered before launch

Predict exact agreement with [the frozen reader](2026-12-11_v34_response.md) in CUDA BF16 on every one of 9,212 unlabelled votes and their reversed and repeated copies. Require zero unequal values in all four outputs and at most 18 launches of 512 votes each. The independent reference uses the old expanded evidence and identical 512-wide padding. No Forward execution, prediction files, grades or changes to selection. Command payload for the lead under mlq with 2 CPUs, host 3 GiB, VRAM 3 GiB, 32s limit, priority 2.

```sh
scripts/host/gpuscope --mem 3G --vram 3 --time-limit 32s -- .venv/bin/python -m scripts.v33.physical_grid_check --device cuda
```

Minimum work comprises 36 reader batches, 46 MB of FP32 physical evidence and one import and accelerator initialization (~2s, ~1 GiB RSS and .6 GiB context and arrays). Estimate 4–12 GPU-s including imports and hashing, .004 CPU-h, 1.4–2.1 GiB RSS, .9–1.8 GiB VRAM. Skip if this verification would displace actual physical export.

### 2026-12-11 · CUDA BF16 verification

36902 (mlq attempt 30839) passed on the authenticated observations. All 9,212 original votes plus a reversed and a repeat of each used 18 calls of 512 to the compact reader, with four padding rows total. Every signed margin, direction, intensity and contribution was exactly equal to the corresponding reference value, including padded ion positions. Zero changed among 4,007,220 scalars, maximum absolute error 0 on each output. The duplicate and reversal requests were deliberate stress cases. The original tape itself required 18 calls in the expanded reference. A measured wall-time speedup for unique pairs does not follow from this check.

5.04s wall including startup, 4.71 CPU-s in mlq and 3.92 CPU-s in the Python process, 1.89 GiB peak RSS, 1.18 GiB sampled anon, .238 GiB allocated on CUDA and 828 MiB observed VRAM. This completed between gpulog samples so device power and utilization are unavailable. Similar verification could use 1 CPU and 1.5 GiB VRAM. Code hashes at launch were 3bce61c2 (grid), 57e7028e (packer) and 3a9d4ca4 (verifier). This establishes equality given identical physical observations. A changed BF16 Forward geometry or an independently selected set of eligible rows still needs its own assessment.
