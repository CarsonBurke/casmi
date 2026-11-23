---
date: 2026-11-21
line: bench
arm: base-inverse-serving-scope-and-resident-reader-dependency
status: unknown
result: unknown
parent: 2026-11-21 · Clean NP replay admission and channel retention
---
### 2026-11-21 — Base inverse serving scope and resident-reader dependency

The staged S2o-nbL-mk serving path runs the base inverse on every
row of the mass-window retrieval plus NP-generated pool. It then
uses five already-scored stage-one candidates as references for
guided generation and runs inverse only on new guided rows. The
ordinal 500-row cutoff follows the guided ranker, before F and
omni. The held 116,664,831-pair base uses that same selection rule.
It is a sized held-panel workload, with no claim about the private
query workload.

The 16.8% busy NP sample had been packed before the GPU lease.
Its 4.01 s recorded mmap opening time excludes demand paging and
copies later in the score call. The separate held-catalogue GPU
trace measured 2.787 s pageable H2D for 719.3 MB, 1.363 s of
kernels, 0.070 s D2D, and 0.486 s idle over 4.705 s. This identifies
a real transfer cost in the current reader and leaves the cold NP
stall distribution unresolved. The native sparse-wire experiment
reduced bytes but failed to show a reliable first-touch speedup.

Invfast 8e784c93 supplies content-keyed molecule and spectrum
stores, device-side matching for two-cut fragment evidence, and
the collator. It does not change the staged inverse score entry
point. Integrating it must preserve reuse of spectrum and molecular
encodings across the replay's independent pairs, ordered acquisition
conditioning, exact score maxima, supported rows and top 64, and the
existing 1e-5 mean-score tolerance. Verify physical reads, host
collation, transfers and kernels on an exclusive mixed-shape read
before pricing production from the device path. No production replay
is needed for the current fixed-shortlist lab decisions.

