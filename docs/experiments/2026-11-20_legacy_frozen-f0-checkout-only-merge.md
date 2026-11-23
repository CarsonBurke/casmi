---
date: 2026-11-20
line: legacy
arm: frozen-f0-checkout-only-merge
status: legacy
result: trunk merge (b3a1478) f0 reader replays 43,076 views, median error 0, max 1.43e-6 nats vs integrated checkout; 8.80 s vs 9.72 s, no new package payload
topics: compute-infra, speed
moved_from: ABLATIONS.md line 17813 at b2b89c7b
---
## Frozen-f0 checkout-only merge

The f0fast worktree merges trunk b3a1478, which includes aligned f45e9fa.
Keep trunk's resolved ktrain and forward model. Run f0 challenge, placebo
and centred ledger entry points from their own checkout for preparation and
scoring. The q release reader keeps its checkpoint-specific source. The
137 focused CPU tests cover F, MolStore integration, placebo, ktrain and
aligned readers. Five GPU tests were skipped in the CPU run.

Before CPU preparation, reuse the registered 43,076-view holdout sample
selection and existing spectra. Expect .003 CPU-h vs .001 minimum, .8 GiB
anon vs .12 GiB minimum and zero GPU. The old integrated checkout at d0905ca
will supply the matched raw control. No snapshot code enters the replay.

Before queueing, run the already qualified d0905ca packages and the new
source-keyed candidates against the identical input panel. Require all
four buckets, no unread slots, exact coverage, .001 median and .006 max
nats. The writer, chemistry utilities, denovo tokens and MolStore files
change the raw source binding. The reference and treatment require about
6.54 GPU-s of actual packed service versus 5.18 GPU-s before edge
constraints. Predict 19–45 s combined wall plus process startup, .022
CPU-h vs .012 minimum, 3.4 GiB scoped anon vs .2 and 1.4 GiB GPU vs 1.1.
Lease 65 s and disable expandable segments for the current NVML issue.
Use staged hard links until all four shapes pass.

The projection used 10.93 CPU-s and .89 GiB anon, including the full
source index read before sampling. Job 22089 replayed all 43,076 views
with both checkouts. The merged reader loaded all four raw archives in
196 batches and took 8.80 s versus 9.72 s for the integrated control.
All masks matched and no view was unread. Median error was zero and max
was 1.43e-6 nats. The merged keys resolved to already published hard
links, so qualification required no new package payload. Both readings
used 1.26 GiB device allocation, with 3.12 GiB scoped anon peak across
the two processes and 59.12 CPU-s. Queue wall was 25 s. The allocator
override remained active.

[Input preparation](data/tmp/f0_trunk_rebind_20261120/prepare.log) ·
[Paired read and source keys](data/tmp/f0_trunk_rebind_20261120/verification.json)

