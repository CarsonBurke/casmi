---
date: 2026-11-20
line: legacy
arm: approved-graph-and-guided-fingerprint-release-path
status: legacy
result: infrastructure: staged 23.8 GB frozen guided-fingerprint overlay (17 s); guided read reproduced all 8,800 seed rows over 3,481,829 window memberships in 5.5 s; 105 tests pass
topics: kaggle-serving, speed
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18748 at b2b89c7b
---
### Approved graph and guided-fingerprint release path

The approved canonical graph plan is already on pipefast. The 501,636
compared canonical records are exact legacy bytes. The nine legacy-only
drawings retain the former producer when a mounted drawn snapshot lacks
them. The graph fixture now asserts that only an uncovered drawing is
passed to that fallback and that the resulting legacy row IDs stay in
the prior sorted append order.

Guided asset preflight and stage prediction. Stage the existing
`data/e2s/isomers` metadata, row map and packed Morgan bits under a
separate frozen-replay overlay. Require the three files together and
the exact frozen database SHA-256. Preserve scorer/checkpoint/fold
bytes. The floor is one sequential receipt pass over about 23.6 GB
after reflink, plus validation reads. Predict 18–65 CPU-s, 22–105
wall-s, <1 GiB sampled anonymous memory and no GPU on two cores.
Use a 130 s cap. Separately rerun the graph, guided and overlay
fixtures (<100 CPU-s, <130 wall-s and <2 GiB sampled anon) on two
cores. For the same frozen 40-query guided sample using the staged
pack, predict 9–35 CPU-s, 10–45 wall-s and .8–2.5 GiB sampled anon,
at most six workers, zero GPU. Its floor is at most 557M packed
word intersections for the same 3.48M window memberships and the
exact top-k reductions. Use a 60 s limit.

Staging job 22098 wrote the 23,829,487,949-byte frozen overlay,
including 23,614,556,346 bytes of existing guided assets. It took
17.33 wall-s, 14.97 scoped CPU-s and .157 GiB peak sampled anon.
The 20 frozen model and scorer files matched their source digests.
All 105 graph, guided and staging tests passed in 10.21 wall-s
(10.07 scoped CPU-s, .852 GiB sampled anon).

Job 22101 opened the guided assets from the staged overlay using
the source's default path. It examined all 3,481,829 archived
window memberships and reproduced all 8,800 seed rows including
similarities and provenance. It used 5.50 wall-s, 10.70 scoped CPU-s
and .939 GiB sampled peak anon. The overlay is staged locally.
[Guided read and scope](data/tmp/pipefast_20261120/guided-staged-fingerprints.json) · [Driver](data/tmp/pipefast_20261120/check_staged_fingerprints.py)

