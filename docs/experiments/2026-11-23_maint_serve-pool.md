---
date: 2026-11-23
line: maint
arm: serve-pool
status: planned
result: unknown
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
