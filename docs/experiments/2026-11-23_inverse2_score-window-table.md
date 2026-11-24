---
date: 2026-11-23
line: inverse2
arm: score-window-table
status: completed
result: "np500 220k-candidate slice, cpu4, cold: the per-window table makes the loop GPU-bound (busy .98, consumer wait 16-32 -> 0 s, worker CPU 46-58 -> 8 s); after init table/maps 0.78 and 0.81 in 24443's pairs, 1.33 in 24414 (larger fill pieces, serial ring start); the cold fill (12-46 s; 0.22 GB of records over 5.5 GB of pages) is the floor; outputs bitwise equal in all 14 legs; window 0.22-0.39 GB at the gate, 0.26 GB Kaggle-shaped"
topics: speed, inverse, compute-infra
brief: devbatch3 (inverse2's sub-agent): the inverse scorer reads each planned window's molecule records once, ascending, into an in-memory table through omni's casmi.e2s.graphtable
code: branch inverse-devbatch (casmi.inverse.score.MoleculeTable; graphtable.csr_bytes; scripts/bench/inverse_table_ab.py)
scratch: data/tmp/inverse2_20261121/devbatch/
---

## 2026-11-23: score-window-table (inverse2)

**Question.** The inverse batch scorer (`casmi.inverse.score.score_joint`) is read-bound at cpu4: in mlq 23950 its
loop took 32.8 s, of which the consumer waited 26 s and the GPU's kernels took 6.9 s. Its 54 tower parts spent 80 s
of fill wall for 31 CPU-s, the rest page faults on the memory-mapped fingerprint and graph caches (87 and 45 GB,
btrfs zstd), and its 141 pair parts read the graph records a second time for fragment evidence
(docs/experiments/2026-11-23_inverse2_score-fast-pinned-ring.md). Omni's serve path removed the same wait by
reading a call's records once, in row order, into a table (`casmi.e2s.graphtable`; 90 -> 27 s warm, 262 -> 72 s
cold, docs/experiments/2026-11-23_omnirow_omni-serve-held-process.md). Does the inverse scorer gain the same from
one table per planned window, and does the table fit at the gate's and Kaggle's scale?

**Treatment (branch inverse-devbatch).** `MoleculeTable`: as `JointBlocks.plan` plans a window (WINDOW_BLOCKS = 16
blocks of 16,384 candidates in graph-cache order: 262,144 candidates, graphtable's WINDOW), it reads the window's
distinct fingerprint and graph rows, ascending, through `graphtable.csr_window` (coalesced read-ahead a few pieces
before a byte-balanced copy on at most 4 threads, maps advised random during the fill), then unmaps the touched pages
(`release_random`). The table is a `FingerprintStore` and a `GraphStore` over the window's rows, so the packing code
(`chunk_plan`, `collate_chunk`, `_evidence`) is unchanged and reads it at the window's local rows: one table serves
the plan, the tower parts and the pair parts. The forked ring workers share it copy-on-write (read-only arrays). The
next window's table is filled on the planner thread while the current window is scored, as its plan was before.
`graphtable.csr_bytes` (new, additive): `csr_window`'s bytes from the offsets alone. Control: `JointBlocks.table =
False`, the parts fault records from the maps (main's path).

**Parity (CPU tests, tests/test_inverse_scoring_context.py).** Every part (tower batches, fragment evidence with
alternatives) collated from the table is byte-equal to the part collated from the caches, with equal plans, for one
window and for a window a block; the table's records equal the caches' and its size equals `nbytes`; `score_joint`
outputs and every pair sink argument are bitwise equal table vs maps. On the real path: the A/B below compares every
column of every leg bitwise.

### Predictions (before cpujob sizes and the A/B job)

Sizes (`inverse_table_ab.py sizes`, from the offsets): np500 molecules (natural products, large) about 2.0 KB a
molecule [1.5, 3.5] (fingerprint entries 3 B each, graph about 9 B an atom and 5 B a bond); a full window of 262k
distinct molecules 0.55 GB [0.4, 0.9]. Kaggle-shaped pool (the frozen 502k retrieved pool, DB molecules) about 1.0 KB
a molecule [0.6, 1.8], 0.27 GB a window [0.15, 0.45]. At most two windows are resident (the one scored and the one
filled ahead), so the scorer's peak anon grows by at most 2 x a window: under 2 GB at the gate, inside a 6G
declaration beside the 3.4 GB measured before; on Kaggle's 30 GB host it is no constraint.

Fill of the A/B slice (np500's first 100 queries, 220,445 candidates, all distinct; 4 threads): cold 5-40 s (the
spread is the unknown density of the slice's rows in the caches and the read amplification of 128 KiB compressed
extents), warm 0.3-2 s. Peak anon of the sizes job 1.5-2.5 GB (declared 5G), wall 1-4 min.

A/B (one GPU job at cpu4, order A B B A, each leg cold then warm on the same slice; times in s; loop = wall - init -
first plan - encode, and the table's fill is in the first plan, so after-init = plan + loop is the comparable figure):

| | A cold (maps) | A warm | B cold (table) | B warm |
|---|---|---|---|---|
| plan (B: with the fill) | 4-7 | 3-5 | 8-45 | 1.5-4 |
| loop | 25-60 | 11-18 | 7-13 | 7-11 |
| after init | 30-65 | 14-22 | 15-55 | 9-14 |
| consumer waited | 18-50 | 4-10 | 1-5 | 0.5-3 |
| fill CPU (workers) | 38-50 | 30-42 | 24-34 | 24-34 |

B over A after init: cold 0.6 [0.35, 0.95], warm 0.6 [0.45, 0.85]. Main-process CPU rises by the fill's copy (2-6
s). Outputs: every column of every leg bitwise equal (p = .97). Job: anon peak 4.4 GB [3.6, 5.0] (declared 6G =
1.25 x 4.8), VRAM reserved <= 8 GiB (declared 10); lease 7-10 min (limit 20 min), of which the analytic GPU minimum is
the kernels, about 7 s x 8 legs = 55 GPU-s; the rest is the CPU work the job measures, compile and setup.

### Sizes and the fill alone [M] (cpujobs 24241, 24247, 24248; scratch devbatch/sizes.json)
Table bytes from the caches' offsets (`MoleculeTable.nbytes`), windows of 262,144 candidates in cache order:

| pool | candidates | windows | bytes a window | a molecule |
|---|---|---|---|---|
| np500 (the gate) | 815,084 (500 queries, all distinct) | 4 | 0.25, 0.37, 0.39, 0.04 GB | 0.96-1.50 KB |
| frozen retrieved pool (Kaggle-shaped, DB molecules) | 501,836 (40 queries) | 2 | 0.26, 0.23 GB | 0.97-1.00 KB |
| the A/B slice (np500's first 100 queries) | 220,445 | 1 | 0.22 GB | 1.01 KB |

Below the prediction (2.0 KB [1.5, 3.5] for np500; Kaggle's 1.0 KB inside). At Kaggle's 5.6M-row pool that is 22
windows of about 0.26 GB, at most two resident: about 0.5 GB on a 30 GB host. At the gate, at most 0.76 GB. It fits
the host rule with room, so one table per window serves the plan, the tower parts and the pair parts.

The reads are not dense. The slice's 220k molecules sit over all 114M fingerprint rows (median row gap 7, so in
clusters), so its 0.22 GB of records lie on about 1.1 GB of distinct 4 KiB pages, 4.5 GB of `read_ahead`'s merged
spans (16-page gaps) and 125k distinct 128 KiB blocks of the zstd-compressed files (16 GB uncompressed-equivalent).
The fill alone, 4 threads (24241 at a 5G cap; 24248 at 9G, three cold/warm pairs in sequence):
- cold 24.7 s (5G); then 30.8, 13.2 and 11.1 s (9G), each after evicting the slice's pages. The first cold fill of a
  job also reads btrfs metadata (extent and checksum trees) that later "cold" fills find cached: order dominates,
  and the 16-page against 0-page gap variants (30.8 / 11.1 against 13.2 s) do not separate. No change made.
- warm 23.3 s (5G), 17.8, 6.1 and 2.7 s (9G). After a fill only about 40% of the sampled pages were resident: the
  job's page cache is charged to its cgroup and was at its cap (4.75 of 5, 8.55 of 9 GB), so a "warm" leg re-reads
  what its cap evicted. Main-process CPU 2.4-7.2 s a fill.
- Peak anon 0.99 GB (predicted 1.5-2.5).

Revised before the A/B (registered now, the first predictions above stand as made): B's plan (with its fill) cold
10-35 s, warm 3-20 s at the A/B's 6G cap, so B over A after init cold 0.8 [0.5, 1.1], warm 0.7 [0.4, 1.0]. The
cold leg is bounded by the store's layout: about 125k compressed blocks read for 0.22 GB of records, the same blocks
the map path faults in.

### Red-team fixes before the A/B (no correctness bug found)
- A window's plans (and so its table) are dropped here as soon as its ring's workers fork, not when its window
  ends: before, ring k + 1 forked while window k's plans were still held and inherited table k, so three tables were
  resident where two are needed (the JointScoringContext lookahead pinned them the same way). Test: each ring forks
  holding its own window's plans alone, and none are left after.
- The fill's unmap is scoped to the table's own source maps, whose advice returns to the default after it
  (`release_random` was process-wide).
- Tests now put other molecules in the caches first (table rows are not cache rows) and replace the cache records
  with wrong ones once a window is planned, so a part that bypassed its table would differ (checked: with the plan
  made to ignore the table, the test fails); a table of bit fingerprints (`val` None).
- Bench: the sizes job's own maps are dropped before its eviction (they kept the offsets' pages resident).
- Known, unchanged: a JointScoringContext lookahead's ring can fork while another chunk's planner thread fills a
  table (fork beside running threads, as it could beside the planner's plan threads before).
- The 4-6 eager scoring tests that fail only when run beside tests/test_inverse.py ("initialises CUDA without the
  gpu mark") fail the same way on afc28572; each file passes alone.

### The A/B's lease against the 20:00 rule (registered before 24275 runs)
The A/B measures how long the GPU waits on host collation, so its lease cannot be busy: expected card busy share over
the lease 0.10-0.20 (kernels about 7 s a leg over 8 legs of 15-65 s, plus compile and setup), the treatment legs
higher than the control's. It is one lease of about 8-10 min and the only way to time the GPU loop with its real
consumer. The fill and sizes were measured under cpujob (24241, 24248). VRAM declared 10 GiB = 1.25 x the 7.89 GiB
reserved peak this scorer measured in 23950; host 6G, as 23950, so the control is comparable. Only the `-m gpu`
tests run in the lease (one file, seconds); declarations go through snap_submit (env).

### Results [M] (mlq 24414, 860 s lease, cpu4, 6G; scratch devbatch/ab4/; 24362 died after its first leg on a bench bug)
The gpu-marked scoring-context tests passed (9). The host was heavily contended: `init` (`featurise.ensure`'s index
lookup, not touched here) ran 18-90 s. Seconds; busy = GPU busy (kernels and copies, union) over the leg's wall / over
its loop.

| leg | resident before | plan (B: + fill) | loop | after init | consumer waited | workers' fill CPU | main CPU | kernels | busy wall / loop |
|---|---|---|---|---|---|---|---|---|---|
| A1 cold | 0.15 | 4.9 | 34.3 | 39.3 | 21.3 | 50.2 | 36.1 | 15.2 | 0.19 / 0.45 |
| A1 warm | 0.02 | 5.2 | 38.9 | 44.3 | 23.2 | 49.1 | 46.2 | 18.7 | 0.14 / 0.49 |
| B2 cold | 0.01 | 28.1 | 17.8 | 46.0 | 0.00 | 7.6 | 31.6 | 17.3 | 0.25 / 0.98 |
| B2 warm | 0.04 | 39.2 | 19.4 | 58.7 | 0.00 | 7.5 | 34.8 | 18.8 | 0.22 / 0.98 |
| B3 cold | 0.00 | 34.1 | 23.7 | 58.0 | 0.00 | 9.0 | 36.2 | 23.1 | 0.30 / 0.98 |
| B3 warm | 0.00 | 45.9 | 12.7 | 58.7 | 0.01 | 8.6 | 29.9 | 12.2 | 0.10 / 0.97 |
| A4 cold | 0.02 | 6.5 | 36.3 | 43.1 | 25.7 | 45.4 | 27.9 | 11.2 | 0.13 / 0.31 |
| A4 warm | 0.06 | 7.4 | 35.9 | 43.5 | 24.2 | 45.3 | 28.5 | 12.4 | 0.13 / 0.35 |

rss.py: anon peak 3.7 GiB (predicted 4.4 [3.6, 5.0]), memory.peak 5.7 GiB with page cache; VRAM reserved 7.89 GiB
(predicted <= 8). Table 0.223 GB, as sized. Lease busy share about 0.18 (predicted 0.10-0.20).

Against the predictions:
- Parity holds: every column of all 8 legs bitwise equal to the first (A1 cold).
- The loop's wait is gone. B's loop is GPU-bound (busy 0.97-0.98 over it, consumer waited 0.00-0.01 s), against A's
  21-26 s waited of 34-39 s. Workers' fill CPU 45-50 -> 7.5-9 s: most of the map path's worker CPU was the page
  faults themselves, not packing. Loop B 12.7-23.7 (predicted 7-13: a miss high because the kernels ran 12-23 s
  under the profiler and contention, against 6.9 s in 23950).
- After init it loses: B 46-59 s against A 39-44 s, B/A 1.33 (predicted 0.6-0.8; the revision 0.7-0.8 also fails).
  The fill (28-46 s) runs before the loop, serially, and is slower than the map path's faulting, which overlaps with
  the GPU in 4 workers.
- "Warm" was not warm in either arm: residency before the warm legs 0.00-0.06. The slice's reads span 5.5 GB of pages
  (records 0.22 GB, see Sizes) and the 6G cap's page cache, beside 3.7 GB anon, keeps none of it between legs.
- Main-process CPU did not rise measurably (A 28-46, B 30-36; it includes init's lookup).

What the GPU waits on in B: nothing during the loop; before it, the window's fill. The lever is to overlap the
fill with the scoring: smaller windows, each filled on the planner thread while the window before is scored.

### Predictions for the pipelined fill (before 24415+, registered now)
Change: the next window's ring starts as soon as its plan and table are ready (once the current window's last
block has begun), or when the current window ends. Before, the consumer waited on the next plan at the start of the
last block, so with small windows every fill would be serial again. Fill pieces drop to 4 MiB (`TABLE_PIECE`),
because graphtable's 32 MiB pieces would leave a 1-2 block table on one thread. Arms in one job at cpu4 and 6G,
order A B C C B A, cold legs only (warm legs measure nothing under this cap): A maps, windows of 16 blocks; B table, 16;
C table, 2 blocks (32,768 candidates; 7 windows on the slice).
- C after init 36 s [28, 46] = first window's fill (6-12 s: the heavy blocks come first) + the remaining fills
  (about 25 s), overlapped with the GPU (13-20 s). C/A 0.85 [0.65, 1.05]; B/A 1.3 [1.1, 1.5], as measured.
- C consumer waited 5-20 s (the fill bounds it now), C loop busy 0.5-0.8; workers' fill CPU about B's (7-10 s).
- Parity: every column of every leg bitwise equal (p = .97).
- Lease 10-13 min (limit 25 min), anon peak <= 4.0 GiB, VRAM 7.9 GiB (declared 10), busy share about 0.2.

### Results, pipelined fill [M] (mlq 24443, 685 s lease, cpu4, 6G; scratch devbatch/ab5/ab.json)
Code 6ea4f65b. B and C both run the new code (4 MiB pieces, the next ring started when its table is ready); they
differ only in window size. Cold legs, seconds:

| leg | plan (+ fill) | fills (n) | loop | after init | consumer waited | workers' fill CPU | kernels | busy wall / loop |
|---|---|---|---|---|---|---|---|---|
| A1 (maps, 16) | 4.9 | - | 45.5 | 50.9 | 32.3 | 58.0 | 12.2 | 0.06 / 0.27 |
| B2 (table, 16) | 12.8 | 12.7 (1) | 26.5 | 39.5 | 0.00 | 7.7 | 25.9 | 0.14 / 0.98 |
| C3 (table, 2) | 6.6 | 16.9 (7) | 33.0 | 40.0 | 0.00 | 9.5 | 32.1 | 0.49 / 0.98 |
| C4 (table, 2) | 5.0 | 14.8 (7) | 34.8 | 40.1 | 0.00 | 8.9 | 33.6 | 0.52 / 0.98 |
| B5 (table, 16) | 11.7 | 11.6 (1) | 20.2 | 32.0 | 0.00 | 7.5 | 19.7 | 0.38 / 0.98 |
| A6 (maps, 16) | 5.1 | - | 34.2 | 39.5 | 16.0 | 46.2 | 19.7 | 0.36 / 0.58 |

Parity: every column of all six legs bitwise equal to A1. Anon peak 3.9 GiB (rss.py; predicted <= 4.0), VRAM
reserved 7.89 GiB. Lease busy by gpulog (main's `scripts/host/gpulog busy`): 24443 6.8% of 682 s, 24414 6.2% of 850
s (predicted about 0.2). The per-leg profiler shares are higher because a leg's wall excludes setup and compile, and
because a kernel's measured span includes time it shares with other tenants' kernels. This branch's rss.py
predates 3a057e0a, so its "0% of VRAM" reads nothing.

Against the predictions:
- C (2-block windows) after init 40.0 and 40.1 s against A 50.9 / 39.5 (C/A 0.89, predicted 0.85 [0.65, 1.05]). The
  pairing is weak: against A6, the A leg run under the same load, C is 1.01. Its fills overlap the scoring (plan
  5-7 s against B's 12), but its loop is the GPU's: kernels 32-34 s against 6.9 s uncontended (23950). The card's
  other tenants set C's loop, not the fill.
- B (one window of 16) after init 39.5 and 32.0 s against A 50.9 and 39.5. B/A in each palindrome pair: 0.78 (B2/A1)
  and 0.81 (B5/A6); mean 35.7 against 45.2 s (0.79). The prediction (1.3, from 24414) fails. Its fill took 11.6-12.7
  s, against 28-46 s in 24414. The 4 MiB pieces put more reads in flight, but the host's load also differed, so the
  share each explains is unknown.
- Consumer wait 16-32 s (A) to 0.00 (B, C). Workers' fill CPU 46-58 to 7.5-9.5 s.

### Read
- With the table, the scoring loop is GPU-bound: busy 0.98 over it, no consumer wait. The map path's 4 workers spend
  most of their 45-58 CPU-s on page faults. Packing the same parts from memory takes 7.5-9.5 CPU-s.
- The fill is serial before the first window's loop, and it is the floor: 12-46 s cold for 0.22 GB of records,
  because they span 5.5 GB of pages and about 125k compressed 128 KiB blocks (25x by pages, about 70x by blocks).
  That is the store's layout (a pool's molecules scattered over 114M rows), not the copy, and "warm" does not exist
  under a 6G cap.
- At windows of 16 (the default kept), the table beat the maps in both pairs of 24443 (0.78, 0.81) and lost in
  24414 (1.33, with 32 MiB pieces and the old ring start). n = 2 pairs per job on a contended host: a direction,
  not an interval. Smaller windows (C) gained nothing measurable because the GPU's contended kernels bound the loop.
- Levers below this floor, by size: (1) read the pool's records in their layout order from a compact per-pool copy,
  or a cache compacted in pool order: 0.22 GB sequential is about 1 s against 12-46 s, and the gate rescoring
  np500 for every checkpoint pays this fill each time; (2) a read-ahead without 16-page gap merging, which cuts the
  page cache a fill needs from about 4.5 to 1.1 GB, so a second call can find its pages warm (24248 inconclusive);
  (3) on an uncontended card the loop would be about 7 s of kernels, so the fill would dominate even more.

### Lead decision: landed opt-in (`JointBlocks.table = False` by default)
- Why opt-in: the merge rule asked for the C arm to beat A after init with an interval below 1.0. C/A6 is 1.01, and
  two pairs on a contended host are not an interval.
- Evidence for flipping the default later: B/A 0.78 and 0.81 in 24443's two palindrome pairs, plus bitwise parity
  in all 14 legs. A read that clears the rule (more pairs, a quieter card) flips it.
- What stays in the tree: the parity tests, which set `table = True`; the non-blocking next-ring start and
  `TABLE_PIECE`, which the map path runs unchanged; `graphtable.csr_bytes` (37dbacaa).
- Not built now: the pool-ordered compact copy. It is the next lever, but no more make-fast work goes ahead unless
  it shortens a model experiment's loop.
- Lease structure: gpulog has both leases at 6-7% busy (24414 6.2% of 850 s, 24443 6.8% of 682 s). Most of each
  lease is the candidates' cache-index lookup (`featurise.ensure` in `JointBlocks.__init__`: 15-150 s a leg here),
  compile and setup. Whoever next needs this scorer inside a model loop should move that lookup (and the fill) out
  of the GPU lease: rows precomputed under cpujob (`JointScoringContext`'s `mapped_rows`), the lease holding only
  the scoring.
