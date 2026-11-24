---
date: 2026-11-21
line: crosshead
arm: reuse-forward-acquisition-templates-within-a-query
status: completed
result: caching forward acquisition templates per query cuts host planner CPU time 0.786 to 0.115 s (median of 3, 128-bag NP shortlist); unit order, offsets and positions match exactly
topics: speed, forward-model
parent: 2026-11-21: crosshead, a peak x atom cross readout over omni's explanations (agent crosshead; brief: the lead's crosshead brief, archscout REPORT.md §3 rank 3; design `docs/crosshead-design-2026-11-21.md`; code `src/casmi/omni/crosshead.py`; runs `runs/omni/crosshead/`; scratch `data/tmp/crosshead_20261121/`)
moved_from: ABLATIONS.md line 30670 at b2b89c7b
---
### 2026-11-21 — Reuse forward acquisition templates within a query

Forward peak export had been clipping and summing the same scan
lengths twice per candidate. Cache the scan chunks, clipped counts
and relative offsets once per query. The unavoidable work is one
template per bag and one set of output offsets per physical unit.
Shared scan lists are read-only in the packer.

On the saved 128-bag NP shortlist with 64,000 supported rows and
303,000 candidate–scan pairs, median host planner CPU time across
three interleaved trials fell from 0.786 to 0.115 s. Physical
unit order, offsets, per-peak bases and acquisition positions
matched exactly. The profiler used 5.61 CPU-s and 0.64 GiB
peak anonymous memory. The first combined attempt was stopped
after consuming 10.43 CPU-s on an unnecessary molecule-cache bind.
The corrected comparison uses equal placeholder molecule ordinals
because the planner only copies them into the result. This scope
does not measure collation, transfer or model time. The 14 existing
CPU checks for forward prediction passed.
[Registered prediction and signed timing](data/tmp/bench_20261120/refit/whole-source-v2/np-series/forward-host-fast/timing.json)

