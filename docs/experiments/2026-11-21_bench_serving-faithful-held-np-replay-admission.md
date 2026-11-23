---
date: 2026-11-21
line: bench
arm: serving-faithful-held-np-replay-admission
status: unknown
result: unknown
parent: 2026-11-21 · Clean NP replay admission and channel retention
---
### 2026-11-21 — Serving-faithful held NP replay admission

W1 and S2o-nbL-mk select the ordinal top 500 after stage one's
guided ranker and run F and the peak readout on that shortlist.
The held replay applies the same rule across candidate formulas.
Its 1,488 bags have at most 744,000 shortlisted physical rows.
The signed base capacity is 5,281,283 candidate–scan pairs and
guided additions can take that to 5,336,000. These are shortlist
counts. The actual clean guided shortlist is pending. Guarded F
timed 303,000 pairs on a blind top-500-shaped NP slice in job
22643. It cost 73.14 leased s, including 62.35 s to export F and
peaks. The two-block resident service rate of 57.9k pairs/s gives
about 92 s of device service at full scale on those shapes. The
staged rate is roughly 4.86k pairs/s, with most of the seam in
staging, transfers and peak emission.

The clean 128-bag guide produced 616,620 addition pairs across 606
scans. Scaling by the signed full scan count gives 10.86M guided
pairs. Job 22695 timed the actual replay readout on the same 128 NP
bags' guarded peaks, with the released five-head width-32 weights
as a timing control. The donor heads are still pending. Both
reads returned exactly the same scores. There were 32.48M live
density cells and 39.32M padded cells. The first read took 11.675 s,
the repeat 1.485 s, and input verification 0.285 s. The lease used
17.783 GPU-s and 10.98 CPU-s at 1.23 GiB anonymous peak. Charging 16
independent launches gives 4.39 minutes. The older 2.56-minute
estimate used a different prepared readout and is superseded.

Using the upper shortlist capacity and the earlier exclusive inverse
rate gives **57.04 GPU-min** for the four-stage held replay. Base
inverse is 28.66, guided inverse 2.82, F 21.18 and peak readout
4.39. 54.80 minutes remain after the two successful base parts.
Using the slower measured inverse rate gives 71.91 total and 69.67
pending. This prices the held W1-shaped diagnostic, excluding donor
preparation and fits, failed attempts, and the S2o omni and writer
passes. The staged XE reader is pinned to the selected fit runtime.
Invfast training latency cannot stand in for measured XE inference
throughput. Full replay stays on hold.

The fixed-shortlist lab already tests Stage-2 changes. A replay
justifies its cost if a surviving upstream intervention changes
candidate reach or shortlist admission. A guard sensitivity claim
for the release requires paired guarded and split-only fits of the
same recipe on the same bags and a matching serving policy. Read pool
reach, top-500 truth survival and issued RR by stratum. Use the lab
when the paired effect lives on a stable shortlist. If truth
admission changes materially, validate the upstream change on the
actual rebuilt lists. The clean W1 run by itself changes model,
reference and shortlist together and cannot identify that effect.
[Serving-bound price](data/tmp/bench_20261120/refit/whole-source-v2/np-series/inverse-fast/price-serving.json) ·
[Readout profile](data/tmp/bench_20261120/refit/whole-source-v2/np-series/inverse-fast/readout-timing.json)

