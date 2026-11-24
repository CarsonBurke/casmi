---
date: 2026-11-23
line: maint
arm: kaggle-offline-catalogue
status: running
result: parts A and B gated byte-equal to the frozen featurisers (A: isomers Morgan store, 2.05M rows; B: v1 inverse catalogue, 91.0M rows, 105.8 GB, 344k rows gated, manifest d52f708b); part C needs no data (morgan2 unpacked from the isomer store, maint-catalogue 18c9acc1); mirror of the e2e spans predicted ~147 s at 150 MB/s as built, ~58 s with untouched shards skipped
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

### Part B build: profile, price and prediction (2026-11-23)

The old builder looked each row group's SMILES up through `CSRCache.rows` (a random binary search of a 0.9 GB hash a
key, about 5 min a row group here) and gathered records in database order (random page faults over 140 GB of cache
files). The first shared-cache gate (mlq 23783) stalled at its 3 GB cap for 25 min: it held its sampled rows'
gather positions as int64 arrays (0.7 GB each). I cancelled it.

`scripts/pipefast/build_inverse_catalogue.py` now runs as three steps, all reading the shared caches without
extending them, under PYTHONPATH=frozen overlay (the manifest records the featuriser sources' sha256):
- map: hash the database's SMILES a row group a task, then merge per hash bucket with each cache's sorted key
  index and its tail parts. This gives the cache row of every database row and the catalogue's key index (byte-equal
  to `KeyIndex.refresh`'s, tested).
- shard: per row group, copy records in cache-row order on 4 threads, asking for the next batch's pages ahead and
  dropping each batch's pages once copied.
- seal: receipts and manifest.

Map (mlq 23824, 4 workers): 93 s wall, 223 CPU-s, peak anon 3.55 GB (I had predicted 1.6 GB: four bucket threads
plus the key-index writes). Every one of the 91,048,415 database rows is in both shared caches: 0 misses, so the
build computes nothing.

Locality, from the map (sorted cache rows of a row group, distinct 4 KiB pages touched vs record bytes):

| group | fp runs | fp pages / records (GB) | graph runs | graph pages / records (GB) |
|---|---|---|---|---|
| 0 | 116k | 0.48 / 0.13 | 150k | 0.57 / 0.14 |
| 23 | 217k | 1.05 / 0.35 | 303k | 1.25 / 0.28 |
| 45 | 439k | 1.93 / 0.45 | 586k | 2.27 / 0.34 |
| 70 | 143k | 1.16 / 0.64 | 181k | 1.11 / 0.46 |
| 91 | 355 | 0.08 / 0.07 | 863 | 0.08 / 0.08 |

Profile (one item, cpujob 4 threads, 4 GB):
- Group 45, mlq 23829: 62.9 s wall (fp copy 50.4 s, graph 9.0 s, digests 1.1 s), 32.7 CPU-s, peak anon
  0.71 GB. The cgroup sat at its cap with 3 GB of page cache, so pages asked for ahead were evicted before use.
- Group 46, mlq 23833, after dropping each copied batch's pages (posix_fadvise DONTNEED): 37.9 s wall (fp 22.2 s,
  graph 11.4 s, digests 1.3 s), 29.8 CPU-s, peak anon 0.56 GB. The copy reads about 90 MB/s of fp pages and
  200 MB/s of graph pages.

Early gate on shards 45 and 46 (gate_catalogue.py, mlq 23839): 13,883 sampled rows (221 stratified-only and 13,446
e2e pool rows), 0 fp and 0 graph mismatches against the frozen `_fp_chunk` and `_graph_chunk`.

Price. A shard costs about 8 s fixed plus its touched pages at about 150 MB/s. The five sampled groups touch 0.2-4.2
GB, mean about 2 GB, so about 25 s a shard and about 40 min for the other 90, run one item at a time (host rule
2026-11-23: at most 4 workers, one item at a time unless the host is quiet). That is 25-35 CPU-min in all, with
peak anon under 1 GB an item.

Analytic minimum. The records are about 70 GB. A design that reads each cache file once in order (140 GB at about
2 GB/s) and buckets records by destination shard before a sequential permute costs about 335 GB of sequential I/O,
about 3-5 min. The per-shard sparse sweep is about 10x that in wall, but each item is under a minute, needs no
65 GB temporary, and leaves the code a single pass. Neither design computes anything, so I build per shard.

Prediction:
- The 90 remaining items succeed at 10-65 s each, mean 20-35 s, and about 35-50 min end to end, excluding
  admission waits.
- The catalogue is 60-80 GB (shards) plus 2.2 GB of keys.
- The full gate (20,000 stratified rows plus 324,547 e2e pool rows) finds 0 mismatches.
- Time limit 4 min an item: the worst predicted is 65 s, and contention can double it.

### Part B build result (2026-11-23)

Built and gated. data/kaggle/casmi-inverse-catalogue-v1: 91,048,415 rows in 92 shards plus the key index,
105,828,829,598 bytes, manifest sha256 d52f708b7f562da9de26d5d2a0f50ed1a4183703885c8ce2c4db1604706a50a4. It is
bound to DB a5ae36bc, RDKit 2026.03.3, and the frozen overlay's featuriser digests. `open_catalogue` accepts it under
that pin.

- Shards: 92 cpujob items run one at a time (mlq 23829 to 24113), 0 misses, 102.2 GB of records copied.
  - Item wall: total 4,627 s, median 39 s, p90 90 s, max 210 s. In all, 5,242 s ran and 5,887 s were followed,
    admission waits included.
  - 50.5 CPU-min; peak anon 0.71 GB an item.
- Gate (gate_catalogue.py on the sealed catalogue, mlq 24120): 344,472 rows (the 20,000 stratified and all 324,547
  e2e pool rows at 20 ppm) compared with the frozen `_fp_chunk` and `_graph_chunk`. 0 fp and 0 graph mismatches,
  lengths and bytes. 233 s, peak anon 1.87 GB. Evidence: data/tmp/maint_20261123/catalogue/catalogue_gate.json.
- Seal: 7 s (mlq 24116).

Prediction misses:
- Size: 102 GB of records against my 60-80 GB. The five sampled groups held smaller molecules than the high-mass
  tail (groups 85-90 hold 2-2.5 GB of records each, against 0.8 GB at group 46). The data.md provisional 75-125 GB
  had it.
- Wall: 77 min of item wall against my 35-50 min.
  - The tail's large records: group 90 copied 2.5 GB of nearly contiguous records in 130 s. That is about 20 MB/s,
    far below the device, so the copy is not read-bound there. Most likely it is writeback of the output's dirty
    pages inside the 4 GB cgroup, whose page cache stayed at the cap in every item.
  - Host contention: IO pressure 10-20% throughout; group 14 took 161 s and group 66 159 s, against a 30 s median.
- Item 90 hit its 4 min limit once (mlq 24101) and passed with 10 min (mlq 24107). A rebuild should copy with
  explicit pwrite and periodic sync_file_range rather than through a dirty memmap. I'd predict the tail's items then
  run near the read rate. Not needed now: the build is done.

Kaggle fit. 105.8 GB is under the 200 GB a dataset, and its 94 top-level entries are over the 50-file limit:
`scripts/pipefast/package_inverse_catalogue.py` groups it into 48 ZIPs, and the reader accepts the expanded
directories. Private storage: about 16 GB held, plus 23.3 GB isomers, plus this, leaves 50-60 GB of the 200 GB
(less if the ZIPs compress, as the pilot did 2.6x).

### Part C (2026-11-23)

No third CSR kind and no new data. The frozen `chem._morgan_bits_chunk` records are `flatnonzero` of the bit
vector, and the isomer store's fp.npy rows are `pack_morgan` of the same bits (part A gate). So a DB row's morgan2-2048
record is its unpacked fp.npy row (`np.unpackbits`, `np.nonzero`). I checked this on 2,100 real rows of groups 3, 50
and 88 against the frozen tree: equal.

maint-catalogue 18c9acc1 (off kaggle, both src and kaggle/frozen_w1_updates):
- With CASMI_INVERSE_CATALOGUE set, `morgan_cache().rows` misses (analogs.py, peaks.py, guided.py's fallback) are
  planned by `catalogue.plan_morgan`: catalogue key index to DB row, then `db_to_row` to fp.npy row, unpacked.
- Drawings off the catalogue and rows the store dropped (159 of the gate's 2.05M) are computed.
- Everything is computed when the store at `guided.ISOMERS` is not the catalogue's database (meta.json's DB sha
  against the manifest's).
- A mirror's spans do not apply: the store is read whole, so the kernel should copy it locally (part A).
- Tests: test_inverse_catalogue (morgan bound and unbound), test_cache, test_kaggle_writer and
  test_kaggle_writer_frozen: 103 passed.
- dacfe6ff: the store is used only when `ISOMERS/fp.npy` is a local file, not a symlink to the mount, and its shapes
  match meta.json; otherwise the rows are computed. Not yet merged into kaggle.

### Mirror reads: prediction (2026-11-23)

I reviewed kaggle's coalesced mirror (one reader thread, offset order, 64 MiB requests, gaps up to 8 MiB read
through) against the v1 shard layout. data/tmp/maint_20261123/catalogue/span_requests.py counts, on the built
catalogue's real offsets, the mount requests and bytes for a test set's 20 ppm pool spans.
- Time model, from the gcsfuse probe (data/tmp/kaggle_makefast3/ioprobe): each request costs 0.2 s fixed plus its
  bytes at 300 MB/s (32 MiB took 0.29 s, 64 MiB 0.375 s). I also give the same request count at 150 MB/s.
- Evidence: span_requests.json in the same directory.
- Span order: right. Shards are in DB-row (mass) order, so each span is one contiguous range per payload file.

Predicted seconds by gap threshold. Each cell is 300 MB/s / 150 MB/s.

| set (shards touched) | 0 MiB | 8 MiB (as built) | 32 MiB | 64 MiB | 8 MiB, untouched shards skipped | 32 MiB, skipped |
|---|---|---|---|---|---|---|
| e2e16 (12 of 92) | 134 / 147 | 133 / 147 | 133 / 147 | 133 / 148 | 49 / 58 | 49 / 58 |
| visible400 (54) | 323 / 356 | 281 / 316 | 251 / 309 | 276 / 362 | 241 / 274 | 211 / 267 |
| hidden398 (87) | 353 / 382 | 319 / 350 | 283 / 336 | 305 / 395 | 314 / 345 | 277 / 330 |

- The prediction asked for: the e2e span set mirrors in about 147 s at 150 MB/s as built.
  - Payload is only 0.31 GB.
  - The rest is per-file cost: 276 header requests and 280 whole files (3.64 GB: keys 2.19, offsets 1.46).
- Gap: break-even is the fixed cost times the rate, about 30-60 MB. 16-32 MiB is slightly better than 8 MiB, and
  64 MiB or more is worse.
- Skipping untouched shards is the larger cut for small sets: their files become full-size holes, with no header read
  and no offsets copy. That is safe only if plan opens no untouched shard's columns.
- Lane: concurrent mount readers drop to 2.4-2.8 MB/s in total. The mirror, the isomers fp.npy copy (23.3 GB,
  ~105-150 s) and part C must therefore share one serial reader lane. Part C reads the store only after the local copy
  is in place (dacfe6ff).
- Sent to kaggle via the lead. I'll check this against the kernel's logged mirror time when it runs.

Builder follow-up (low priority, noted under the part B result): copy with explicit pwrite and periodic
sync_file_range, not through a dirty memmap, so the high-mass tail's items run near the read rate.

### 2026-11-23: part C review, hardening; mirror follow-up

- **Correction to "Not yet merged into kaggle" above:** dacfe6ff is on kaggle (9f14a42d). Kaggle's mirror now reads
  no file of a shard that no span reaches, and reads through gaps of up to 32 MiB (38a1d89e). That is the
  "untouched shards skipped, 32 MiB" column of the prediction: e2e16 about 49-58 s, visible400 211-267 s, hidden398
  277-330 s. Keys (2.19 GB) and the touched shards' offsets are still read whole. The check against the kernel's
  logged mirror time is still open.
- **Independent review of 18c9acc1 and dacfe6ff** (a fresh reviewer, code only). No blocking finding.
  - For every store state, the served Morgan records are byte-equal to computing them. These were checked: bit
    order and dtype against `chem.pack_morgan` and the isomers builder, the db_to_row mapping, restore order,
    missing keys, and rehearsal or partial catalogues.
  - No Morgan path and no `plan()` opens a shard left as a hole by 38a1d89e.
  - Findings, and their fixes on maint-catalogue:
    - Medium, latent: the isomer store's meta.json carries no RDKit version. Not fixed: the kernel pins the dataset by
      sha, so it cannot change under it. Its next build should record `rdkit.__version__`, and the reader should then
      compare it.
    - Low: a hand-built or corrupt store could raise inside the cache lock, or serve another row (a db_to_row entry
      below -1). Fixed in 304798e2: the row map's range is checked once a process, before workers read it. A malformed
      meta.json, a truncated array, a linked row map, an array resolving into the input mount, or catalogue rows
      outside the store's database all give no store, so the rows are computed.
    - Low: the store's path no longer comes from importing generate.guided's stack inside the lock; it is named from
      `casmi.cache.ROOT`, the same path.
    - Low, a second review: an empty CASMI_INPUT resolved to the working directory, which rejected every store. Fixed
      in fed528a5.
    - Low, the tests: added RDKit parity for `unpack_morgan` and five more store states. 3f28c9aa makes the test patch
      the live module.
- **Tests:** test_inverse_catalogue alone, 18 passed. The kaggle set (writer, assets, derive_bundle,
  bench_catalogue, inverse_catalogue) gave 170 passed and 10 failed; kaggle's base b81bbe0a gives the same 10
  failures (164 passed).
  - The 10 are caused by kaggle's tests: test_kaggle_writer.py:786 purges casmi from sys.modules, so later tests
    patch stale modules (test_mount_preserves_writable_append_order_and_bytes).
  - The release-run test needs a test.parquet input.

### Next isomers build: checklist (2026-11-23)

- Record `rdkit.__version__` in the isomer store's meta.json (`e2s.isomers` build_store, or a marker written by
  `stage_isomers`). Then `catalogue.isomer_store` rejects a store whose version differs from the running RDKit, so
  the rows are computed (review finding, medium, latent; today's store is sha-pinned).
- Keep `db_to_row` int32, with -1 for dropped rows: the reader checks the range once a process (304798e2).
