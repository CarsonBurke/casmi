---
date: 2026-11-21
line: bench
arm: bounded-clean-donor-guidance
status: unknown
result: unknown
parent: 2026-11-21 · Clean NP replay admission and channel retention
---
### 2026-11-21 — Bounded clean donor guidance

The 13:41 fit-base failure hit its own 12 GiB cgroup limit. The five
partitioned fits have since sealed at 4.50 GiB peak total, and the
streamed report has all 17,489,089 out-of-fold rows at 2.64 GiB
peak anon. The next donor phase also previously materialized the
entire 17.49M-row base pool. Merge complete 24-query spans, with
physical additions determined by the same identity keys. Label the
new products globally once so the shared skeleton and metric-key
caches do not get scanned once per partition. A two-bag fixture
matches the unpartitioned pool and addition outputs exactly.

Before launching donor generation, forecast 1,600–3,200 CPU-s
for 1,370 donor bags with four workers, using the 128-bag held
guide's 230.63 CPU-s as the scaling anchor. The analytic floor
is about 1,100 CPU-s for the required seed lookups and edits
plus one streamed read/write; the query merge's floor is one
complete span. Expect under 4.5 GiB peak anon and keep a 6 GiB
job cap. This phase has no GPU charge.

