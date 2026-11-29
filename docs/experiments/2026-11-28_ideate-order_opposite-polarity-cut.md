---
date: 2026-11-28
line: ideate-order
arm: opposite-polarity-cut
status: completed
result: "W1 258 exact dual-polarity native pairs, 18 true-axis complementary one-cut witnesses vs 0 shifted. Nine pairs hit, each hits both candidates. Zero swaps; rank-two oracle +.00453 [.00260,.00730]. Both forecasts hit."
topics: forward-model, formula-adduct, eval-protocol
---

## 2026-11-28: opposite-polarity-cut (ideate-order)

### Cycle 10 · Predictions before the read

Read one archived [M+H]+ and one archived [M−H]− spectrum of
each W1 owner with both. Require calibrated neutral precursors
agree within max(8 mDa, 20 ppm). A cut-level witness is two
shared-parent complementary atom masks from the same native
one-bond cleavage. For either polarity orientation, add a proton
to one neutral fragment and subtract a proton from its exact
complement. Require each observed peak within 15 mDa and at
least 3% of its own base peak. The first scans in signed order
get chosen without using scores or labels. Use exact native
top-two same-formula drawings and the already packed graph
arrays. Treat cache misses as unsupported. Swap only when a
runner-up witnesses at least one joint cut and the winner
witnesses none. Control by shifting the negative product axis
±.37 Da while retaining both spectra's support and intensities.

Predict P=.65 that the number of right candidate/direct cut
matches is at least twice the mean shifted-control count.
Predict P=.75 that W1 class-weighted net is nonpositive.
The narrow policy also fails its +.01 gate if the perfect
recovery of covered true runner-ups cannot reach +.01.
Absolute precursor, charge placement and H-transfer uncertainty
can hide genuine cuts. A same-polarity model's internal
complement attention has already been tried. This read requires
measured products of both complements in separate acquisitions.
Estimate 3–35 CPU-s (floor 1 CPU-s for exact graph/scan gathers),
under 1 GiB anon. No fit or GPU; H2 sealed.
[Complement context](2026-11-27_codex-fwd-cascade_v4-cascade-normuon.md)

### Result

Both forecasts hit. 279 owners carry [M+H]+ and [M−H]−,
278 pass the neutral precursor agreement, 262 have exact
same-formula drawing pairs in the packed graph archive, and
258 have qualifying fragment centroids in both first scans.
The first two ions do give real mass-balance hits relative to
the offset control. Eighteen oriented candidate cuts match the
two acquisitions where neither shifted control hits. All 18
are shared between the winner and runner-up in nine pairs.
There are no exclusive votes and the fixed policy abstains
everywhere. Even the 14 rank-two truth opportunities offer
+.00453 [.00260,.00730] before harm.

Failure locus: inputs

The shared one-cut process is visible but common to the near
competitors under this grammar. The test omits hydrogen
rearrangement, sequences of cuts, and complementary charge
site likelihood. Broader atom-ancestry constraints remain
chemically possible and would need an independent advantage.
No reason to fit the fixed rule. MLQ 29872 used 2.51 CPU-s,
.77 GiB scoped anon and memory-mapped cached fragment arrays.
[Reproducer](../../data/tmp/ideate_order_20261128/opposite-cut.py) ·
[Receipt](../../data/tmp/ideate_order_20261128/opposite-cut.json)
