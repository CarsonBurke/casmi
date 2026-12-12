---
date: 2026-12-11
line: discovery
arm: writer-input
status: planned
result: unknown
topics: writer, generation, instrument-shift
code: scripts/discovery/writer_input.py
---

## 2026-12-11: writer-input (discovery)

### 2026-12-11 · Before opening the blind inputs

[Lossless encoder](2026-11-23_writer_lossless-evidence-encoder.md) introduced
same-adduct alignment, breakdown curves and 182 peak positions. [Writer
complement](2026-12-11_discovery_writer-complement.md) covered 2,053 raw
scans from 845 development queries, yet its issuer counts admitted scan
IDs before alignment. [Live writer](2026-12-11_discovery_live-writer.md)
uses these same acquisition and hypothesis packers. Locate the first losses
of observed information before inference. This is a label-free representation
audit. No claim about which retained peaks are informative or about accuracy.

Bind raw measurement digest 5dc3249f and projection 54727b31. Use its raw
arrays, ordered IDs and acquisition configuration only. No labels, donors,
predictions, role splits, protected panels, new chemistry or GPU. Compare
the raw scan roster, physical prefix, per-scan selection, same-adduct union
and the actual `hypothesis_rows(..., None)` memory. Count positive peak
observations and their within-scan normalized intensity, unique aligned
ions and those seen in at least two scans. Use the existing 10 ppm / 2 mDa
alignment and its same-scan doublet rule. Counts at different caps may also
change via realignment. Keep repeat detections separate from correctness.
Check precursor, fragment and collision energy precision and missingness,
adduct polarity, instrument identity and disagreement among measured neutral
masses relative to the nominal 15 ppm / 5 mDa formula window.

Predict zero lost scans or known adducts but over 5% missing positive
observations and at least one lost repeated ion. Expect fewer than 10
queries with a measured neutral center outside every contributing scan's
window. At the same memory length, replay the existing packing routine
using its full acquisition prefix per scan instead of the intermediate
128 limit. Expect at least 10 queries with a net increase in represented
observations. Track losses too. Any future adoption requires new calibration
and paired proposal evaluation, independent of these counts.

Under cpujob use two CPUs and 3G for the real audit, one CPU and 2G for
focused fixtures, no GPU. Floor one import, digest pass and linear input
scan plus the existing alignment sorts, roughly 2 CPU-s and .5 GiB resident.
Predict 3–9 CPU-s for fixtures, 5–24 CPU-s for packing with possible Numba
specialization, .008 CPU-h per real pass, peaks .9 and 1.4 GiB resident
respectively. Limits 28 and 60 s. Keep only aggregate counts in this record.
