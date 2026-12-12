---
date: 2026-12-12
line: discovery
arm: reference-odds
status: running
result: unknown
topics: library-matching, retrieval-recall, eval-protocol, shortcut-leakage, inverse
code: scripts/discovery/reference_odds_fit.py
scratch: data/tmp/discovery_reference_odds_20261212/
---

## 2026-12-12: Can measured spectra move exact candidates before the physical cutoff?

Records search for observed-early, analog-memory, source-held, reference odds and reference likelihood found [39009](2026-12-12_discovery_raw-references.md), [38931](2026-12-12_discovery_observed-early.md), [the FIT assay](2026-12-12_discovery_analog-memory.md). At fragment similarity ≥.70 with at least four matched peaks, 66 of 78 best keys were correct on 1,438 alternate, only 16 of 107 historical and zero of 43 FIT-only prospective. A common hard gate would transfer poorly. At least 15 true strong alternate keys were admitted but previously lost by 128. Forecast +.010 RR@25 alternate against the full early gate, +.003 from before vs after 128, −.003 historical because reference access is suppressed and high-similarity isomers survive. Expect a measurable opportunity cost on prospective FIT-only no-exact control. These are exposed diagnostics, never a blind score.

Train a physical measurement likelihood using only approved 424,020 FIT scans. Hold the complete first source of each multi-source identity out of all donors, draw natural negatives by the same procedure from a fixed subset of single-source owners. Match by observed polarity and precursor ±10 ppm without composition. Reject processed copies and mirrors across whole acquisitions, including same-owner transitive components, and remove source siblings. Inputs are pairwise coincidences, counts, entropy, carrier and mass error aggregated on each identity alone. No labels, provenance, candidate inventories, corpus identifiers or masking flags enter features. Train with an explicit outside state and equal total available/unavailable weight. Include a no-answer view for positives with competitors by deleting the positive after measurement. Keep the base negative features identical. Recover energy from log density vs the outside state and the odds of access to any measured identity. Compare availability .01, .04 (primary), .15. Integrate by adding posterior mass before top 128 under the signed early scoring law, splitting over physical representatives and retaining the unrepresented outside state. Late control limits conditionally available candidates to the original prefix without changing prices.

Authenticate the entire prediction collection before opening any grade material. Evaluate paired reciprocal rank at 25 and support, first, retained counts. Use the prior .85/.15 historical mixture and all 1,438 prospective with old authorizations only, plus train-and-v13-clear sensitivity. No reads of 992 owners or the proposed future cohort. The inference tapes have already been contact screened and are barred from training. No public or hidden leaderboard extrapolation.

CPU-only index and low-dimensional likelihood estimation, no neural training. Forecast 11–23 CPU-s profile on ~400 distributed owners, 45–110 CPU-s (.031 CPU-h) complete fit, 35–65 CPU-s issue and 12–28 CPU-s read. Analytic floor one authenticated metadata and packed peak pass, one measured-pair pass and grouped matrix-vector solve (~10/30 CPU-s), then one early score pass and grouped sparse updates (~21 CPU-s) and one owner read (~8 CPU-s). Profile expected 1.3 GiB anonymous and 3 GiB RSS vs .7 GiB plus source mappings, fit 2.5 GiB and 5 GiB with tiled donors, release 2 GiB and 5 GiB with score mappings, read 1.4 GiB and 3 GiB. Use cpujob 2 CPUs, 6–8 GiB including page charge. Zero GPU-s.

### 2026-12-12: Measured costs

39084 profiled the complete FIT extraction path on every 32nd selected owner. 389 owners, 87,347 scan pairs, 4,223 contacts removed, 4,428 keys, 38 supported positives, 36 with rivals. Peak 1.72 GiB RSS, .82 GiB anonymous and 8.89 CPU-s incl imports. Full cost projected 2.8M pairs and ~140k keys, 2.7 GiB anonymous and ~5 GiB RSS, 58–108 CPU-s including family-disjoint query checks and convex estimation. Use 2 CPUs, 7 GiB and 136s wall guard with I/O headroom. Keep historical and alternate entirely out of estimation. Family checks reuse the reference axis as unlabeled exposures and measure out-of-fold query behavior only.
