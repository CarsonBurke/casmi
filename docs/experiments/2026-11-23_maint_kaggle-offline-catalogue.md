---
date: 2026-11-23
line: maint
arm: kaggle-offline-catalogue
status: running
result: part A gated: isomers Morgan store byte-equal to the frozen featuriser on 2.05M rows (0 mismatches); staged at data/kaggle/casmi-isomers-morgan2, manifest 6c84bee1
topics: kaggle-serving, speed
---

## 2026-11-23: kaggle-offline-catalogue (maint)

Question. Kaggle make-fast step 1 (design: branch kaggle 4ba9fe1d,
docs/experiments/2026-11-23_kaggle_make-fast-the-kernel-profile-and-design.md): v7's kernel spends about 4,950 of
14,080 s featurising catalogue rows that never change. Ship them precomputed, built with the frozen W1 tree's
featurisers (overlay data/kaggle/casmi-overlay-s2o-nbl-mk-em1-fast-safe/src, RDKit 2026.03.3), in three parts:
(A) guided seeds' Morgan r2/2048 (about 1,300 s), (B) fp_morgan3-4096_ap2048_tt1024 and molgraph_a9_b3_max128 through
the v1 inverse catalogue (about 2,650 s), (C) morgan2 for analog and library features (about 1,000 s).

Found before starting (`records find`): docs/data.md already registers `isomers/fp.npy` (dense, 90.8M rows by
isomer row, built 2026-11-10 on DB sha a5ae36bc) and `kaggle/casmi-morgan-rows-v1` (servefast, 4.6 GB, all 91,048,415
DB rows, SMILES-hash bound, read by main's guided.py only, not by the frozen tree's). The legacy record
2026-11-20_legacy_kaggle-mount-and-reachable-catalogue-decision.md cites Kaggle's published limits as 200 GB per
dataset, 200 GB total private storage, 50 top-level files (kaggle.com/docs/datasets is rendered client-side and I
could not re-read it today; a web search finds the 200 GB figures in third-party books, an older edition 100 GB).
Measured Kaggle mount reads (data/tmp/pipefast_20261120/kaggle-mount-probe): 224 MB/s first sequential read,
2.05 MB/s for scattered 1 MiB reads, .047 MB/s for random 4 KiB pages, 89-131 MB/s coalesced at 32-64 MiB. So the
read pattern, not the bytes, decides whether a store saves time on Kaggle.

Kaggle account holdings today (`kaggle datasets list --mine`, listed sizes, first page): about 16 GB.
Catalogue size if every row is covered (coverage.py, first output line): 96.1 GB for fp+graph+morgan2+keys; the
visible test's 400 molecules touch 4.0M pool-window rows and 19.0M guided-window rows (of 91.0M).

### Part A gate (prediction before the run)

Gate: for 20,000 rows, seeded (0), one per equal-count stratum of the mass-sorted DB, plus every DB row in the
16-molecule e2e cut's pool and guided windows at 20 ppm (twice the kernel's 10, a superset whatever its mass
estimate), fp.npy[db_to_row[r]] equals the frozen tree's `morgan_fingerprints([smiles[r]])` byte for byte; the
local DB's sha256 equals meta.json's (what `guided.catalogue_fingerprints` checks); casmi imports from the frozen
overlay. It also counts the 4 KiB pages and 1 MiB extents of fp.npy the guided windows touch (Kaggle's read cost).
Script data/tmp/maint_20261123/catalogue/gate_isomers.py, cpujob 4 CPUs, 4 GB cap.

Prediction: 0 mismatches (the store was built from these SMILES with this function; RDKit pinned). Wall 2-5 min,
peak RSS about 2 GB (mono column 0.73 GB, one row group's SMILES, four RDKit workers), about 5 CPU-min. Analytic
minimum about 2 CPU-min (Morgan of about 0.8M SMILES at about 0.15 ms each, plus a 2.6 GB hash).
Locality: fp.npy is in isomer (formula-group) order, so a 10 ppm window is many short runs scattered over the file;
I predict read amplification at 4 KiB above 5x and over 10k distinct 1 MiB extents for the 16 molecules, which
at the mount's scattered rate (2 MB/s) would cost more than the 1,300 s it saves. If so, the fix that keeps the
frozen reader is a DB-row-ordered fp.npy (row i = DB row i, db_to_row = arange with -1 for dropped rows): each
window one contiguous run.

### Part A gate result (2026-11-23)

Passed. 2,050,195 rows compared (20,000 stratified plus 324,547 pool-window and 2,030,809 guided-window rows of
the 16 molecules), 0 mismatches; 159 sampled rows are dropped by the isomer store (fallback at runtime, as on v7).
DB sha256 a5ae36bc = meta.json's; casmi imported from the frozen overlay. 180 s wall, peak anon 0.81 GB
(mlq 23772). Evidence: data/tmp/maint_20261123/catalogue/gate_isomers.json.

First attempt (mlq 23757) was killed at its 4 GB cap: it held the whole mono column twice (pyarrow then numpy),
every sampled SMILES and both 1.5M-row fingerprint arrays at once, against my 2 GB prediction. The rerun streams one
row group at a time and has workers map fp.npy and compare their own chunks: 0.81 GB.

Locality prediction wrong. The isomer store is in mass order too (formula groups sorted by mass), so the guided
windows of 16 molecules touch 2.03M rows in 114 contiguous runs (604 distinct 1 MiB extents, read amplification 1.0
at 4 KiB), not thousands of scattered extents. Scaling to the 400 visible molecules (19.0M guided rows,
servefast's windows.json: 1,504 runs, median 10,452 rows), a run is about 2.6 MB on median. On Kaggle's mount that is the
difference between the 224 MB/s sequential rate (about 22 s for 4.9 GB) and 2 MB/s for scattered 1 MiB reads
(about 2,400 s, more than the 1,300 s saved). The frozen reader faults the store in through mmap in seed
order, so I can't tell from here which of the two rates it gets. The kaggle line should copy fp.npy to local disk with one sequential
stream at kernel start, in the background beside the earlier stages (23.25 GB at about 224 MB/s, about 105 s,
none of it on the critical path), or measure the mmap path in a probe kernel first.

Staged: data/kaggle/casmi-isomers-morgan2/ (fp.npy, db_to_row.npy, meta.json, clones of data/e2s/isomers sharing
its extents; manifest.json sha256 6c84bee15d5ebfa4893d53cb225b51b56a830bab97f963ea8f5cb458fc100c7a). Not uploaded.
