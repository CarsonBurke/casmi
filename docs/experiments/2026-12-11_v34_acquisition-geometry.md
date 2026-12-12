---
date: 2026-12-11
line: v34
arm: acquisition-geometry
status: completed
result: "Raw v33 pretraining restores serving parity on 6,810/6,810 fold-1 packs vs 22 legacy. Zero to 9,974 scans with precursor. FoldA mixture vs uniform +.01381 ± .00531 sqrt cosine on 82 visible steps. No rank read."
topics: instrument-shift, forward-model, architecture, formula-adduct
code: scripts/v34/acquisition_geometry.py
---

## 2026-12-11: acquisition-geometry (v34)

### 2026-12-11 · Predictions before the acquisition read

[Earlier scan fusion](2026-12-11_v33_scan-fusion.md) found 82 covered stepped scans after
serving caps, with fragment cosine .9628 for uniform parent mixing and .9830 for
cross-fitted nonnegative projection. [Latent CE](2026-12-03_forward_latent-ce-zeroce.md)
found native peak-level mixtures beat a scalar 40 eV on Forward-v5. Does v10 preserve
that distinction, and how much does the joint Pairformer see directly? The
[visible fixture](2026-12-11_board_acquisition-shift.md) is an execution check only.
Use the same pinned 400 visible and [6,810 fold-1 raw](2026-12-11_v33_training-slates.md)
bags, plus acquisition columns alone from pretrain_slates_20261211/queries/*-f1.parquet
for the [Arm A](2026-12-11_v33_joint-forward-pairformer-factorial.md) builder.
No truth, test membership, predictions, structure IDs, or other folds.

First check instrument, carrier, precursor, CE sign, missing values, and acquisition
counts. Compare the legacy training and raw serving paths on identical fold-1 scans.
Predict no loss of timsTOF domain, >99% carrier agreement, no truncation of distinct
visible energies at v10's four slots, and a substantial difference in precursor retention
if the pretraining clean field is used. Quantify direct conditioning collisions at
exact same mean and same adduct, domain and matched precursor, distinguishing within
bag from corpus-wide (no precursor or bag condition on the latter). Compare actual
joint peak selection against no quota, no precursor separation and the reference
matcher tolerance. Account for the charge-aware monoisotopic precursor separately,
including isolated scans. Look for divergent behavior between measured and supplied
acquisition columns before prescribing a treatment.

For separately measured, fully covered steps, isolate the v10 FoldA energy head
with measured single-scan spectra as inputs in place of predicted emissions.
Compare normalized square-root intensity mixtures using learned weights, uniform
and reversed weights, against the measured step. Include a control mixing linear
TIC before square root and the alternating-bin projection ceiling. Keep source
and energy fixed. Macro-average per owner. Expect small differences between learned
and uniform, and a larger shortfall to the projected ceiling. These measurements
cannot estimate rank, hidden distribution, model accuracy or leaderboard gains.

Use cpujob only, two CPUs and 0 GPU-s. Schema and counts, .2 CPU-s and .12 GiB
minimum for imports plus projected metadata, predict .5–3 CPU-s and .3 GiB, 1G cap,
16s. Fixtures 4–12 CPU-s, imports ~3 CPU-s and .7 GiB floor, ~1.1 GiB expected,
3G cap and 45s. Integrated read floor ~8 CPU-s and .85 GiB for one pass over ~17k
scans plus fold-1 builder and checkpoint metadata. Predict 15–40 CPU-s (.011 CPU-h),
1.6 GiB RSS, 4G cap and 86s. Aggregate stdout only.

### 2026-12-11 · Acquisition census and repair contract

36861 (.116 CPU-s, .074 GiB RSS) counted 1,213 timsTOF visible scans. The nominal
CEs are 20 (190), 40 (362), 60 (363), and 20/40/60 (298). All are positive and
all seven carriers are in the vocabulary. Fold-1 has 15,322 scans, including
4,281 timsTOF and 2,617 empty CE vectors overall. 36863 (.211 CPU-s, .190 GiB)
compared the paired raw and clean fields. At a strict .05 Da window, clean
retains zero precursors versus 10,378 raw, 2,486 on timsTOF. Clean is empty
on 41 scans. Mean timsTOF lengths are 22.58 clean vs 265.40 raw. 36872
(.201 CPU-s, .196 GiB) found no raw scan longer than 512 peaks, above pmz+2,
with nonpositive peaks or intensities, unsorted or with maximum intensity other
than 1. These are already sanitized raw observations. The pretrain packers at
c5b9ba647 both prefer the clean field. The standalone OOF Forward evaluator
and new training-slate export already use raw.

Repair the two legacy builders on fix/v34-acquisition-geometry. Keep explicit
legacy-clean reconstruction. Guard mixed-view resume. Require exact parity on
all packed fields including CE, instrument, carrier and retained peak weights
in synthetic tests. Count any mismatches on full fold-1 owner acquisition sets
after the four-scan cap. Include the joint and detached CPU integration tests
in addition to the fixture suite, under cpujob 3G, two CPUs, 0 GPU-s. Predict
10–26 CPU-s (~.007 CPU-h), .9–1.7 GiB, floor ~5 CPU-s and .7 GiB (Torch imports,
toy packers, two small synthetic trainer paths), 68s including JIT.

### 2026-12-11 · Repair and input-only controls

In 6f8c3cd9 the [joint](../../scripts/v33/build_joint_bags_from_slates.py) and
[detached](../../scripts/v33/score_and_pack_v33_bilateral.py) pretrain builders
read the raw observations by default. Their [shared reader](../../src/casmi/v33/pretrain_scans.py)
retains scan ordinals through rejection, preserves the raw sidecar for checking
absence, records the choice and rejects a resume across views. Use
`--pretrain-peak-view legacy-clean` for historical reproduction. Existing
packs and checkpoints are unchanged. 36922 passed 18 CPU tests, including
[replay controls](../../tests/test_v33_pretrain_scans.py) and both packers'
integration tests (10.11s pytest, .64 GB anon). 36964 passed all three
[measurement fixtures](../../tests/test_v34_acquisition_geometry.py) in 2.95s,
.45 GB anon.

36957 ran [the read](../../scripts/v34/acquisition_geometry.py) against 6f8c3cd9
(11.93 CPU-s, 1.223 GiB RSS, .778 GiB anon). Use
`python -m scripts.v34.acquisition_geometry` under cpujob from the root.
Input SHA-256 values are pinned in [scan_fusion_read](../../scripts/v33/scan_fusion_read.py).
The SHA-256 of concatenated binary SHA-256s of sorted fold-1 parquet parts was
`5468f57862cf82bbc9219cb1a4fcd7a66931171c3cd72a14e0b9a7991c6d8c72`.
Compare bags by a multiset of ordered packed scan digests, independent of owner
names. Exact means every per-scan array and peak weight. The following counts
use the joint cap of four valid scans and 128 peaks per scan, over the input
roster before candidate retention. This does not count exposures in the smaller
5,355-owner supervised subset.

| Joint pack | Exact vs raw serving | Matching acquisition metadata | Empty owners | Scans | Peaks | Scans with precursor | Owners with precursor |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fold 1 historical | 22 / 6,810 | 6,774 / 6,810 | 5 | 14,942 | 335,882 | 0 | 0 |
| Fold 1 repaired | 6,810 / 6,810 | 6,810 / 6,810 | 0 | 14,980 | 950,288 | 9,974 | 5,629 |
| Visible fixture | — | — | 0 | 1,142 | 123,604 | 623 | 353 |

The observed precursor window is max(.05 Da, 50 ppm) around supplied m/z.
All observed carriers and instruments mapped without fallback. At max(.01 Da,
10 ppm), 9,610 and 617 scans respectively have such a peak. These are window
hits without a chemical assignment. Four repaired scans contain only the precursor
window. The mean fraction of square-root intensity within the joint window moves
from zero to .07814 in fold 1 (.03687 visible). Linear TIC gives .12306 and
.06414. Consequently the clean builder makes precursor survival a constant and
withholds those observations from the Forward input. A narrower matching tolerance
cannot restore deleted peaks. Peak work may rise because 2.83 times as many
measurements enter Forward, even though the Pairformer cap stays fixed.

The actual 64-peak quota keeps 347,002 of 913,718 eligible fold-1 fragment
peaks and 24,191 of 118,684 visible peaks below precursor minus 1.6 Da.
Average retained fragment TIC was .95374 and .92859 (6,805 and 400 owners
with fragment signal, unit TIC per scan before fragment selection). Keeping
the precursor in the same quota gave .95205 and .92697. The quota preserves
most linear intensity but discards many weak peaks which could distinguish isomers.

Forward-v10 FoldA has four energy slots. 68 fold-1 vectors exceed four entries
and 2,572 have missing CE. None of the 1,142 visible vectors exceed four or
are missing. Direct Pairformer CE input uses only mean/100 and presence.
Across bags, 5,183 and 611 scans respectively have multiple energy schedules
for one domain, adduct and scalar CE. Within the same owner and matched precursor,
1,528 fold-1 scans on 764 owners and 374 visible scans on 187 owners collide.
Their full-spectrum square-root cosines averaged .83254 and .83803, their
fragment-only cosines .91241 and .91610. These are collisions in one input.
Forward emissions and observed peaks can still differ.

The frozen FoldA weights `be0e1c8a…103bee` calibrate each nominal energy against
measured precursor and instrument, then mix live slots by calibrated CE, m/z and
adduct. For exact parent coverage, group spectra on the scan-fusion mass axis,
unit linear TIC each. Replace predicted emissions with the measured single-energy
square-root spectra normalized to sum one. Compare mixture cosine against the
square-root step on alternating occupied bins, then reverse. Only the two
projection controls fit coefficients, using the other half. The comparison
includes precursor and isotope signal. Entries are owner means, one step each.
Intervals are paired owner-normal 95% half widths.

| Step proxy | Fold 1, 376 | Visible, 82 |
|---|---:|---:|
| Learned weights | .97449 | .97404 |
| Uniform | .95420 | .96023 |
| Reversed | .93457 | .95819 |
| Learned minus uniform | +.02030 ± .00389 | +.01381 ± .00531 |
| Linear mixture before square root, learned | .98036 | .97307 |
| Linear mixture before square root, uniform | .97998 | .96813 |
| Fitted square-root mixture | .98252 | .98621 |
| Fitted linear mixture before square root | .98849 | .98674 |

On 20/40/60 steps, the learned mean weights are .463/.145/.392 on 224
fold-1 owners and .463/.146/.391 on 82 visible owners. The learned gain over
uniform was larger than the gap to the fitted square-root proxy in both samples.
The proxy omits graph emission error, downstream noise gating, and candidate
selection. Copy exposure is possible in the visible and raw training fixtures.
These checks support repairing observation parity before judging the CE model.
No score estimate or decision about a new fit follows.

### 2026-12-11 · Conditioning controls before measurement

The learned-vs-uniform comparison cannot distinguish a fixed weighting by slot
from information in precursor, adduct and instrument. On the same covered
20/40/60 timsTOF steps measure each input's contribution to mixture weights.
One change at a time, replace precursor by 300 Da, domain by Orbitrap, and
adduct by [M+H]+ (report the latter only where it changes). Keep the actual
same-energy parent measurements fixed. Include the measured 40 eV parent
alone as a scalar-collapse proxy. This isolates the coefficients. Neither
the changed adduct's chemistry nor changed instrument's observation model is
simulated. Predict that replacing the entire schedule by 40 eV alone costs
more than any single coefficient input change. The mean learned slot weights
are already known here. The incremental comparisons are diagnostic.
Repeat 36957 against 1aca315a5, check registered digests and output parity,
two CPUs, 3G cap, 0 GPU-s. Forecast 12–17 CPU-s (.005 CPU-h), ~1.3 GiB RSS
vs 8 CPU-s and .85 GiB floor, 39s. Merge fixture checks in the same CPU job
where practical, ~5 CPU-s and .7 GiB additional peak if run separately.

### 2026-12-11 · Weight-only interventions

37003 on 1aca315a5 reproduced every prior reported JSON value exactly. Three
fixtures passed. The measurement took 11.61 CPU-s and 1.234 GiB RSS. Combined
job 16.29 CPU-s with .782 GiB peak anonymous memory. Entries give the original
minus the control on the same measured parents, paired by owner. The controls
alter only the coefficient calculation in the 20/40/60 timsTOF subset.

| Change | Fold 1, 224 | Visible, 82 |
|---|---:|---:|
| Use only measured 40 eV parent | +.13019 ± .00914 | +.13569 ± .01840 |
| Calculate weights at 300 Da | −.00074 ± .00189 | −.00318 ± .00290 |
| Calculate weights as Orbitrap | −.00034 ± .00176 | −.00305 ± .00271 |
| Assume [M+H]+ on other carriers | +.04049 ± .02210 (13) | +.04449 ± .03269 (4) |

The measured 40 eV scan is a poor substitute for its same-mean step. Adduct
conditioning moves the mixture on a small number of rare carrier examples.
Wrong instrument and fixed precursor improved the proxy slightly on the visible
fixture, with weaker differences in fold 1. These comparisons do not test
changing instrument or precursor for the graph readout or mass likelihood.
Keep the recorded metadata. Any rank comparison must separately control which
input view trained the score, and use fresh predictions after matching its raw
acquisition support.
