---
date: 2026-11-23
line: maint
arm: serve-pool
status: completed
result: "call 0 only; call 3 (the 16G shape) not run. np500 call 0 (24463): the pool path (records gathered in place from the built table's packed store, every record checked by source row) 18.5 s against the window's 62-87 s; match 1.3 s, count+read equal (14.8 vs 14.7 s), no fill, nothing pinned; channels within the window-window spread (5.0e-4 score, 0 null mismatches); a pool without source rows pays a 6-48 s graph check; merged on call 0 by lead decision"
topics: omni, speed, compute-infra
---

## 2026-11-23: serve reads a built table's own packed store in place (maint)

**Question (lead, after 2026-11-23_maint_serve-fill-layout).** That record's option 1: a call over a built table's
rows (np500, W1) gathers its records from the table's own packed store, where they sit in a few runs, instead of
filling a window from the shared store, where they sit one in about 130 rows. Does the call then pay no fill, with
the same channels, and what is the held call's floor?

**Treatment (branch maint-servepool).**
- `serve.Pool(dir)`: a built table (`evaluate.pack`'s: table.parquet's (qid, ik14) -> packed `row`, its `packed/`).
  Opening it refuses a compact store, `build.json` rows_id != `rows_id(packed)`, a store failing its canary, a
  repeated (qid, ik14) (ik14 drops stereo, so no first match is taken) and rows outside the store.
- `Pool.rows(p.t, p.mols, p.rows)`, once per call: every call row's (qid, ik14) is the pool's; the call's records
  and their pool rows are one to one; the pool's status equals the cache's for every record; and 64 records spread
  over the call are byte-equal to the cache's, every packed column (catches a pool packed under another
  featuriser, which (qid, ik14) cannot see). Anything else is a refusal.
- `OmniServer.score(..., pool=DIR)` / `--pool`: on a match the batches gather in place from the pool's map
  (`GatheredStore(PackedStore, rows)`). There is no fill stage and nothing pinned (table_bytes 0). Its maps are
  read-only and file-backed, held between calls and reopened when the pool's files change. On a refusal the call
  takes the window (or the map, with `table` off). The log line `records: pool|window|map` and
  `self.last["records"]` / `["pool_refused"]` name the path and the reason.
- No fill stays. The collators already gather each batch into its own buffer, so a window copy would add a stage
  and pin memory, and would save only page faults. Those are a few runs' worth here, asked for ahead by each
  batch's `read_ahead` (`MADV_WILLNEED`), against 13x read amplification on the shared store.
- Default pool resolution (omni's point 1): not built. A serve call's T carries SMILES, and a built table.parquet
  has none (`pack` drops them), so a call's table is never a built table and has no packed link to follow. The pool
  stays an explicit argument. A wrong or stale one is refused by the same gate.

**Control.** The window path (`molstore_window`) in the same held server.

**Unit tests (tests/test_omni_serve.py, CPU).** The pool's gathered records equal the window's byte for byte,
every packed column and the pair codes included, with a record named by two SMILES as one row. Each refusal is
tested: missing key, not one to one both ways, sampled record, status, rows_id, duplicate key, row out of range,
compact. The fallback and its log, the map path, and reopening a held pool on a file change are also tested. 19
passed.

**Pre-registered: the paired parity and before/after, call 0 (serve_bench --ab 0 --pool).** One held server, 2
workers, omni-kin2 ema_2822 at fp16, the family from 23725 (`servebench/family.json`). A warm-up call (4 queries)
comes first. Then window, pool and window again on np500 call 0 (203,572 rows, 2.84 GB of records in 2 runs of the
pool). The pool's files are evicted from the page cache first (`posix_fadvise DONTNEED`; np500's own files, used by
no one else), so the pool leg is cold. The window leg is as cold as the shared store happens to be. It cannot be
evicted whole, since it is shared.
1. The pool leg is served by the pool (the bench asserts it), and its match stage (`table` lap) takes at most 1.5 s.
2. Pool against window: no null mismatches. Each channel's max |diff| is at most 2x the window-against-window
   spread on the same call (24155: 1.05e-4 score, 4.6e-5 ll).
3. Pool leg count + read: within 25% of the window leg's. Loader wait under 20% of the read.
4. Pool leg total: 15-35 s (the GPU floor). Window leg total: the same plus its fill, 10-45 s.
5. Peak anon at most 5.5 GB (24155's A/A, two windows of call 0: 5.3). VRAM at most 14 GiB (13.46 reserved).

Call 3 (9.85 GB, the largest records) follows as its own job. Its memory is declared from call 0's measured peak
plus its window (9.27 GB), so its predictions are registered once call 0 has run.

## 2026-11-23: the red-team's gap, closed before any run

**Finding (independent review; omni raised it too).** Matching by (qid, ik14) plus a 64-record sample let through
a pool whose records are partly other molecules. ik14 drops stereo, and SMILES spelling varies. At 1% such rows,
about 0.99^64 = 53% of calls would pass with wrong records. Job 24350 was cancelled before it started, since it ran
the old check.

**Fix (58950121).**
- `pack_store` now records each packed row's cache row (`source_rows.npy`, and packed.json "source": the cache's
  resolved root). `append_store` extends it from the same cache, `permute_store` permutes it, and `append_records`
  or an append from any other store drops it.
- `kpack.name_source` backfills an older store, after checking every row's graph.
- `Pool.rows` requires every record to be its cache row's: by source row where the pool names the same cache, and
  else (or for a row naming another cache row) by `same_graphs` over the cache's graph columns. With the same
  featuriser, equal graph arrays are the record. An enantiomer drawn in the same atom order is the same record,
  byte for byte, and is accepted; alanine drawn in another atom order is refused, and a test shows both.
- The 64-record byte sample stays, as the featuriser's check.
- Omni's per-group length check is subsumed: equal graphs or equal source rows imply equal lengths.
- Also fixed: an empty pool falls back instead of raising TypeError; the stamp is taken before reading; the sample
  compares bytes; the dead canary check is removed (a packed store is never computed). The one-to-one test is
  replaced by the per-record check, so a cache row that two of the call's SMILES name is no longer refused.

**Pre-registered: the backfill (cpujob, 4 threads).** np500's table is reflink-copied to
data/tmp/maint_20261123/servepool/np500, and its packed rows are named by `cache.found` over rows.parquet's SMILES.
1. All 815,084 rows have equal graphs (`same == rows`). Any mismatch means np500's records are not the cache's
   current ones, and that alone would stop the pool path for np500.
2. Lookup 5-60 s. The graph check of every row, cold: 20-200 s. Graph columns are about 3% of a record's bytes, but
   they are read at the shared store's amplification. A pool without source rows pays a quarter of that a call.

**Measured: the backfill (cpujob 24382, 43 s, peak anon 0.96 GB).**
1. Holds. All 815,084 of np500's packed rows have the graphs of their SMILES's cache rows, and the copy's packed
   store now names them (`source_ok`).
2. Lookup 0.8 s, below the range. The graph check of every row took 3.3 s of read-ahead plus 16.5 s of
   `same_graphs`, within the range. Rerun warm inside `name_source`, it took 16.7 s again, so the time is the
   comparison itself (about 20 us a row), not the read. Page cache sat at 7.6 GB of the 8 GB cap, so some re-reads
   cannot be ruled out. A pool without source rows therefore pays about 4-5 s a 200k-row call. A pool with them
   pays a gather of one int64 per row.

**Pre-registered: the paired parity and before/after, call 0 (serve_bench --ab 0 --pool COPY NP500).** One held
server, 2 workers, omni-kin2 ema_2822 at fp16, the family from 23725. A warm-up call (4 queries) comes first. Then
on np500 call 0 (203,572 rows), in order: the window; pool0, the copy (checked by source rows); pool1, np500 itself
(checked by graphs); the window again. First, both pools' files are dropped from the page cache, and so are the
shared cache's pages holding call 0's rows (per row, padded 1 MiB). The window leg is therefore cold. Pool1's graph
check reads graph pages the window leg just warmed.
1. Both pool legs are served by their pools (the bench asserts it). The match stage (`table` lap) takes at most
   1.5 s on pool0 and 2-8 s on pool1.
2. Each pool against the window: no null mismatches, and each channel's max |diff| at most 2x the window-window
   spread on the call (24155: 1.05e-4 score, 4.6e-5 ll).
3. Pool count + read within 25% of the window leg's. Loader wait under 20% of the read.
4. Pool0 total 15-35 s (the GPU floor). Window leg: the same plus a cold fill of 10-45 s.
5. Peak anon at most 5.5 GB, VRAM at most 14 GiB.

**omni's re-review (folded in after 24387 was queued).** The source-rows shortcut trusted the path alone. Now
packed.json also pins the cache's row-number generation (`cache.generation_of`, its first index part; a rebuild
writes another), and `kpack.is_source` takes the shortcut only when root and generation are both equal; otherwise
every record goes by its graph. A test rewrites the cache under a pool and gets "graphs". The compaction swap
(columns renamed, index untouched) keeps the generation, and its rows keep their molecules (canary-checked). The
np500 copy got its generation key by hand, since its graphs were checked in 24382. 24387 failed at once: the
worktree lacked its data/runs links, so the snapshot found no cache (92 MB, nothing run). It was resubmitted as
24427 on 5e7e4ec9, the final code. The floor without source rows is the graph check, about 4-5 s a 200k-row call, against about 0 with
them.

## 2026-11-23: call 0 measured (mlq 24463; 24427 crashed after its pool0 leg on a bench JSON bug, 47a9bd24)

One held server, 2 workers, fp16, 4-query warm-up first. The pools and call 0's cache pages were evicted first.
Seconds:

| leg | records (check) | table | count | read (loader wait) | graphs | total |
|---|---|---|---|---|---|---|
| window (cold) | window | 41.65 | 6.01 | 8.67 (0.00) | 3.15 | 61.6 |
| pool0: copy | pool (source rows) | 1.26 | 5.73 | 9.04 (0.02) | 0.56 | 18.5 |
| pool1: np500 | pool (graphs) | 47.81 | 7.47 | 13.48 (0.00) | 0.12 | 70.7 |
| window again | window | 47.53 | 5.89 | 8.68 (0.00) | 0.16 | 63.6 |

The aborted 24427 ran the same window leg first: table 56.92 s, total 87.4 s.

Channels, max |diff| (null mismatches 0 in every pair):

| pair | score | ll | r_cell | spec_* |
|---|---|---|---|---|
| window / pool0 | 5.02e-4 | 4.58e-5 | 5.02e-4 | <= 1.9e-6 |
| window / pool1 | 5.02e-4 | 3.81e-5 | 5.02e-4 | <= 1.9e-6 |
| window / window again | 5.02e-4 | 3.88e-5 | 5.02e-4 | <= 1.9e-6 |

Peak anon 5.40 GiB of the 7 GiB cap, VRAM 10.9 GiB (nvidia-smi) and 13.46 GiB torch reserved. It reclaimed at
MemoryHigh 242k times: the cap holds anon plus about 1.6 GB of page cache, so every leg's reads were cold, the
second window's included.

**Against the predictions.**
1. pool0 holds: 1.26 s for the match, the source-row check and the 64-record sample, against at most 1.5. pool1
   fails, at 47.8 s against 2-8. The read-ahead of all 203k records' graph columns was taken back by the cap's
   reclaim before `same_graphs` reached them (the backfill's 8 GB cap with 1 GB anon had room), so each compare
   faulted at the shared store's amplification. Fixed below by chunking, and being measured.
2. Holds. Both pools' gaps are the window-window gap, to the digit in score and r_cell, and within it in ll (4.58e-5
   against 3.88e-5, under 2x). The fp16 read's run-to-run spread on this call is 5.0e-4 in score, larger than
   24155's 1.05e-4. The prediction was relative to the spread on the call, and holds as stated.
3. Holds. Count + read: pool0 14.77 s against the window's 14.68. Loader wait 0.02 s of 9.0.
4. Holds. pool0 took 18.5 s in all, at the floor (prepare 1.5 + count 5.7 + read 9.0 + layout and graphs 0.9). The
   window's cold fill took 41.7-47.5 s (56.9 in 24427), just over the 10-45 s range. The held call goes from about
   62-87 s to 18.5 s: 3.3-4.7x.
5. Holds: anon 5.40 against at most 5.5, VRAM within 14.

**The floor, stated.** A held 200k-row call over a pool that names its cache rows costs the GPU's count and read
(about 15 s here) plus 1.3 s of match and about 1.5 s of prepare. Nothing is filled or pinned (table_bytes 0). A
pool without source rows pays the graph check on top: 47.8 s unchunked at this cap, no better than the window.
Chunked, it is being measured. That pool is fixed once and for all by `kpack.name_source` (a minute for np500).

**The graph check, chunked or in one pass (cpujob 24505, 2.5 GB cap, 2 threads).** This is the check alone, np500
on call 0, with the call's cache rows evicted before each pass. Order: chunked, one pass, chunked, one pass:
6.6, 21.2, 14.1, 10.2 s. That gives no clear ranking (the host was under memory pressure, with a queue in
pressure_backoff). None reproduce the GPU job's 47.8 s, which shared its cap with the server's anon and the
collators. Chunking stays, on its argument (what is read ahead is compared before reclaim), not on this evidence.
A pool without source rows pays about 6-48 s a cold 200k call, against 1.3 s with them, so pools should be named
(`name_source`).

**Pre-registered: call 3 (mlq, serve_bench --ab 3 --pool COPY NP500, 58f543f9).** Same server and order as call
0 (window; pool0, the copy; pool1, np500; window again). Call 3 has 204,401 rows and 1.63M instances, with the
largest records: 9.85 GB in the pool, a 9.27 GB window. Eviction as before. Declared 16 GB: call 0's base (5.4 -
2.77 = 2.6 GB) plus the window gives about 12 GB, and 24130's call 1 base (5.4 GB) would give 14.7.
1. Both pool legs served by their pools. pool0's match at most 2 s; pool1's graph check 6-50 s.
2. Each pool against the window: no null mismatches, and each channel's max |diff| at most 2x the window-window
   gap on the call.
3. pool0's count + read within 25% of the window leg's, and loader wait under 20% of the read. This is the risk: the
   pool's 9.85 GB is read in place, and the cap leaves it about 3-4 GB of page cache.
4. Window leg's table (cold fill) 45-150 s. pool0's total 30-60 s (count + read about 1.9x call 0's, by
   instances).
5. Peak anon 11-14.5 GB.

## 2026-11-23: call 3 not run; merged on call 0 by the lead's decision

mlq 24522 (call 3, --memory 16G) waited about 2 h on exceeds_host / pressure_backoff and was cancelled on the
lead's instruction: a 16 GB job blocks this host's queue for hours. The pool is opt-in (`--pool`) and falls back
to the window on any mismatch, so call 3 does not gate safety. Call 3's predictions above are unchecked. Whoever
first runs the pool at call 3's shape (about 200k rows, 9.85 GB of records, 1.63M instances) should check them,
first of all peak anon 11-14.5 GB on the window leg (call 0's 2.6 GB base plus the 9.27 GB window), and the pool
leg's loader wait with the 9.85 GB read in place under a cap that leaves it 3-4 GB of page cache.

The parity, pool against window within the window-window spread (5.0e-4 in score, 4.6e-5 in ll, no null
mismatches), and the held call's 18.5 s against 62-87 s, are measured on np500 call 0 alone.

Merged on call 0 alone against omni's stated condition (call 3 as well), by the lead's decision.
