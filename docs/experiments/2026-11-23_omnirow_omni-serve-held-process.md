---
date: 2026-11-23
line: omnirow
arm: omni-serve-held-process
status: running
result: "23725 (cancelled): held calls 503 and 887 s per 200k rows against a ~35 s analytic minimum; host collation bound (read loader wait 235 of 243 s; count card-idle 129-513 s), call 1 recompiled as the cold family grew; GPU tests pass; not a speedup yet"
---

## 2026-11-23: omni-serve-held-process (omnirow)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

**Question (lead, make-fast).** omni's serve path (`casmi.omni.serve`) cost about 200 s of fixed setup per call
(fit, compile, capture), 0.4 ms per candidate on the host and 0.12 ms per candidate of GPU read. Does one held
process (`OmniServer`: the network, its reader graphs and a persisted shape family, reused across calls) remove the
per-call setup, keeping the read's numbers? gen's beam (calls of about 256k rows, about 30 a round) and the kaggle
kernel are meant to share this one implementation.

**Profile before (omnirow 336f2204's, on main).** np500 (815k rows, 5.3M instances, RTX 5090): setup 312 s, count
103 s, compile 74 s (graphs 85 s; 3 fxgraph misses), read 100 s. Kaggle T4 at 200k rows: setup 54 s, graphs 225 s,
read 76 s. Of the 0.4 ms per candidate, most is the `pack_store` copy (0.49 ms/row warm on a 147k-row slice, 2.0 cold:
I/O on the compressed molcache), not featurisation (featurisation saturates at 1.4 ms/molecule from 8 workers).

**Treatment (branch omni-serve-fast).** A: a fixed, versioned read-shape family per network structure
(`casmi.omni.shapes.ShapeFamily`: fitted caps, the canonical shape, a bucket ladder of `read_shapes`, a fixed count
shape), extended by an elementwise-max merge only when a table does not fit, stored as JSON. B: `OmniServer(ckpt,
...)`, a library object holding the network, graphs and family. `score(table, queries, work)` per call; the CLI is
one call of it. C (partial): records read straight from the molecule cache, no packed copy. The held server replays
its edge count's graph across calls.

**Control.** main's CLI at the merge base, one process per call (`--before 2`), same table and checkpoint.

**Data and code.** np500 table (data/tmp/verifier_20261122/np500/table), read kin2,
runs/omni/ladder/omni-kin2/ema_2822.pt, 4 held calls split by query, 2 before calls; `scripts/omni/serve_bench.py`.
Job 23725 (GPU tests `family_reads_as_the_fitted_read`, `table_reads_are_the_training_reads`, then the bench).

**Predictions (registered by omnirow 336f2204 before 23725 ran; copied here before the read).**
1. Held calls 2-4 compile nothing: graphs stage at most 5 s against 16-85 s per call before.
2. With compile gone, pack and count dominate a held call.
3. np500 end to end: 590 s → 260-320 s. Kaggle T4: 427 → 120-150 s (with shipped compile artefacts; not read here).
4. Read padding from the fixed family: +0-10% read time against a fitted shape.
5. Parity: fp32 channels within 1e-5 of the fitted read, fp16 within the read's parity bound; per-query truth rank
   unchanged.

## 2026-11-23: job 23725 read (cancelled at about 32 min)

**Tests.** Both GPU tests pass (`family_reads_as_the_fitted_read`, `table_reads_are_the_training_reads`), on the
snapshot 4b43ba24480d (branch at a071f8a7, before its merge of main).

**Held calls (np500 split into 4 calls, one OmniServer, a family starting cold).** Seconds by stage:

| call | rows | prepare | count | layout | graphs | read (loader wait) | total |
|---|---|---|---|---|---|---|---|
| 0 | 203,572 | 2.8 | 129 | 1.9 | 126 (4 fx misses) | 243 (235) | 503 |
| 1 | 202,730 | 2.8 | 513 | 1.6 | 137 (4 fx misses) | 232 (220) | 887 |

Cancelled by the lead's rule (no CPU preprocessing inside a GPU lease, no job over about 30 min without an analytic
minimum): calls 2-3 and the 2 before-calls would have taken another 45-50 min with the card mostly idle. The
before leg was not reached, so there is no paired before/after in this job.

**Against the predictions.**
1. Fails as run. Call 1 recompiled: the cold family's top chunk bucket grew from 4608 to 5120 for the second table
   (4 fxgraph and autograd misses, 105 s of compile). A held server reaches no-compile only once its family covers
   the tables it meets. That means fitting it once over the table set, or shipping one with headroom, not growing
   it from cold on the first call.
2. Holds, in a stronger form than predicted: with compile aside, host collation dominates every stage. The read waited
   on its loader for 235 of 243 s and 220 of 232 s, about 1.15 ms per row on a 6-CPU grant at host load average
   100+, against about 0.12 ms per row of GPU read. The edge count (`count_universe`, `gpumatch.EdgeCount`) was 0.6
   ms per row on call 0 and 2.5 on call 1, with the card near 0% (gpulog). Its count shape is still fitted per call,
   so call 1 had 494 batches against 239.
3. Not read (no full np500 pass, no before leg). Extrapolated from the held calls: np500 end to end about 2,800 s,
   against 590 s before on an unloaded host. The host load differs, so this is no comparison, but it is no gain.
4. Read padding: chunks padded mean 1,643 against 1,037 needed (1.58x) on call 0, 1,906 against 1,051 (1.81x) on
   call 1. That is far over the 0-10% predicted: the ladder's buckets fitted to the first table fit the second
   loosely.
5. Parity: not reached (the bench's parity join runs after all calls).

**Analytic minimum** of one 200k-row held call: about 25 s of GPU read and about 10 s of count, no compile and no
host-bound stage. Measured: 500-890 s.

**Reading.** The held process removes the per-call model load and process start. The cost that matters sits
elsewhere: host collation for both count and read, a cold growing family, and loose buckets. omni-serve-fast is not
merge-ready as a speedup.

**Next design (registered before any run).**
(a) Fit the family once, over the union of the tables in hand (or shipped with gen's and kaggle's tables), with
size-class headroom, so no held call compiles. Prediction: graphs at most 5 s on every call.
(b) Collation on the device. Gather each batch's molecule records from the shared store into the StaticBatch, as
inverse's GPU-side batch building and BatchRing do, for both the count and the read. Prediction: loader wait under
10% of read, and a 200k-row call in 40-80 s.
(c) A fixed count shape from the family.
The bench then runs as a short GPU job whose limit comes from its prediction, with an A/B interleaved before leg.

**Sizing the shared record table before building it (cpujob 24013, 82 s, anon 2.0 GB).**
`data/tmp/omnirow_20261123/devbatch/measure_table.py` measures np500 in the bench's 4 calls.

| call | rows | queries | distinct molecules | packed records |
|---|---|---|---|---|
| 0 | 203,572 | 79 | 203,572 | 2.64 GiB |
| 1 | 202,730 | 103 | 202,730 | 3.52 GiB |
| 2 | 204,381 | 130 | 204,381 | 4.56 GiB |
| 3 | 204,401 | 188 | 204,401 | 9.17 GiB |

Computing records once (`kpack.gather_into`, on a 20k sample of call 3) takes 2.45 ms a record on 1 thread and
1.20 ms on 4. That is 12x the 0.2 ms the molstore docs give for the typical molecule: np500's natural products are
large.

What this changes:
- No molecule recurs within a call, so a per-call table computed once saves nothing on the read. It also cannot be
  held: 2.6–9.2 GiB a call, against a T4's 16 GB that also holds the model.
- The floor of a held call is computing its records on the CPU. Count and read each compute them today: about
  200k × 2.45 ms = 490 CPU-s a pass, about 240 s wall on 4 threads. The "about 35 s per call" analytic minimum
  above holds only once the records are not computed per call, so it is withdrawn as this design's target.
- The levers left, by size:
  1. Read stored records for molecules this large instead of computing them. Reading 45 KB a record from page
     cache costs about 0.05 ms, about 50x less than computing it. This is the molstore line's store format, and its
     "computed beat stored" bench did not cover np500's size distribution.
  2. Compute once for count and read together: halves the work, but needs the count's batches to keep their records
     until the read, about 9 GiB on disk a call.
  3. Device batch building removes the forked collators (the host's 2-worker rule). It does not move this floor.
