---
date: 2026-12-11
line: discovery
arm: precursor-rescue
status: completed
result: "17 of 33 public controls above 10 ppm retain declared keys and 2 more use alternatives. The blind MS2 correction plus existing alternatives reaches 2 of the 14 remaining, measured-peak oracle 3. All 3 have visible canonical witnesses."
topics: formula-adduct, instrument-shift, retrieval-recall, dev-panels
code: scripts/discovery/precursor_rescue.py
scratch: data/tmp/discovery_precursor_rescue_20261211/
---

## 2026-12-11 · Can measured precursors recover the high-error controls?

[Loss atlas](2026-12-11_board_loss-atlas.md) identifies the >10 ppm residual
cell on the 845 development roster. [Upstream accounting](2026-12-11_discovery_upstream-loss.md)
finds 16 member misses, all from public libraries. The earlier
[C2 inspection](2026-12-11_v32_c2-decomp-and-c3-arbitration.md) attributes
some large errors to adducts and isotope picks from mass deltas. Check that
interpretation against the actual measurements, independently of the v13
oracle precursor. [Precursor peaks](2026-11-25_c3-iterate_formula-precursor-peak.md)
and [mass coherence](2026-12-03_physics_ionize-and-ppm-coherence.md) gave
weak calibration evidence for other populations. This read targets metadata
or centroid disagreement large enough to lose the retrieval window.

Before reading individual rows I expect 16 of the 33 high-error controls to
lack full v32 support. I expect fewer than four new formula hits from an
input-only correction, zero from extra scans alone, and at least three that
remain inconsistent even after common ion reassignment. A compatible shift
is an opportunity bound. A missing explanation alone cannot prove that the
structure annotation or scan is wrong.

Issue one additional neutral-mass center per bag from the signed, opaque
845-query raw input, without labels. Search a half-Da region around measured
m/z, corresponding to nominal integer rounding, for an intact ion at least
2% of base intensity or at least two mutually coherent independent common
losses from the existing SIRIUS menu. Give priority to multiple agreeing
anchors, stronger support and then smaller movement. Use only the recorded
carrier. Keep previous centers. Compare against reflecting that same
correction about the recorded m/z and count added physical rows by interval
search on the masked grouped index. The placebo, trigger rate and row
inflation use the full 845 and the within-10-ppm controls as well.

Only after issuance join the pinned owner ledger. Compare physical formula
support from production clusters and element-filtered alternates, individual
scan conversions, retained MS2 precursor centroids, wider declared windows,
same-polarity carriers recorded in the open corpus and plausible isotope
offsets. Measure a second oracle allowing these interpretations together.
Distinguish nominal rounding, residual metadata disagreement, and supported
ions. Keep charged formula masses, canonical catalogue accessibility and
actual key retrieval distinct. No labels used for selection or tuning. No
new rank or leaderboard estimate.

CPU job under cpujob. Floor one 3.1 MiB raw tape, 190 KiB owner projection,
grouped interval offsets and signed asset checks, approximately 2 CPU-s and
0.2 GiB including imports. Estimate 4–14 CPU-s (.004 CPU-h), 0.7 GiB RSS,
2 CPUs, cap 2 GiB, limit 43 s. Synthetic feature tests under the same cap,
about 4 CPU-s dominated by import, 0.6 GiB, limit 31 s. Zero GPU. No model,
catalogue enumeration or additional holdout. Save query evidence for the
33 and aggregates in the named scratch directory only.

### 2026-12-11 · Signed controls and one additional window

Schema read 36472 verified 33/845 high-error controls, all public, in
the pinned owner journal. Six synthetic tests passed in 36500 (2.37 s,
0.53 GiB anonymous peak). 36501 issued all 845 blind proposals then
verified the archived baseline window counts and support. The read used
2.92 CPU-s of which 0.54 were in scope after import. Process RSS reached
1.03 GiB including mapped libraries, 0.53 GiB anonymous peak under 2 GiB.
See [aggregates](../../data/tmp/discovery_precursor_rescue_20261211/report.json)
and [per-control evidence](../../data/tmp/discovery_precursor_rescue_20261211/controls.json).

| Evidence in the 33 high-error cases | Count |
|---|---:|
| Already present in the ordinary 20 ppm / 4 mDa window | 12 |
| Already present through separate measured clusters | 2 |
| Charged cases already present by canonical identity | 3 |
| Already retained through an alternative precursor | 2 |
| New blind MS2 center covers the formula | 1 |
| Only a joint measured-centroid and ion assignment covers it | 2 |
| Consistent with rounding the recorded m/z | 2 |
| Within 0.5 Da, lacking any measured rescue above | 5 |
| Farther than 0.5 Da even after the extended menu | 4 |

The label-free arm selects one coherent set per bag, using normalized
intensity ≥2%, within 10 ppm / 4 mDa of one another in a single scan.
It triggers 663 times, adds physical rows on 500 owners, and costs 804,620
more rows over 10,266,969 declared (+7.84%). Its only new formula is
w1:125994. A strong retained ion at 793.4867 instead of 793.573 puts
the declared sodium ion within 0.58 mDa. The mirrored shift recovers zero.
Replacing existing windows would lose 48 of the 826 declared formula hits.
These counts describe search exposure before candidate selection.

Among the 14 absent from the full v32 archive no additional raw scan or
carrier × isotope reassignment of reported m/z reaches the formula.
The 50 ppm declared bound reaches two more catalogue keys and 100 ppm
reaches four, at respective whole-roster exposure of 25.93M and 50.20M
rows. The broad oracle also admits weak near-precursor peaks and recorded
corpus carriers of the correct polarity. It reaches three formulas,
including the blind hit. w1:152179 agrees with an M+2 halogen peak after a
−45.1 mDa shift. w1:53574 requires combining a retained peak with a radical
plus carbon-13, a weak mass coincidence with no independent proof.
These are physical bounds only. The four larger mismatches w1:23469,
w1:103694, w1:169108 and w1:31803 could be recording errors, wrong chemical
forms or unmodeled ions. For w1:23469, the 100.000014 Da gap and several
anchors near the recorded value argue against ordinary calibration error.

### 2026-12-11 · Follow-up before reading the corresponding key rows

The strongest untested interaction is the same blind center followed by
the existing production alternates. Expect the anchored M+2 alone to add
w1:152179, on top of w1:125994, and the remaining weak coincidence to
stay out. Freeze the earlier proposal digest. Reuse signed windows to count
incremental masked catalogue exposure across all 845. Check only the three
new oracle opportunities against stored row keys and the existing exact
key index at the corresponding formula positions. Return only affirmative
canonical witnesses, with no chemistry computation on a cache miss. Estimate
4–11 CPU-s, .003 CPU-h, zero GPU, floor one digest replay plus selected
index probes ~3 CPU-s. RSS ~1.2 GiB with the same imports, cap 2 GiB and 36 s.
Focused synthetic tests under the same first-run budget.

### 2026-12-11 · Existing alternate policy after correction

36527 passed eight fixtures, 3.25 s and 0.49 GiB peak anonymous memory.
36530 replayed the identical blinded proposal digest and checked every
baseline alternate row count. The [key audit](../../data/tmp/discovery_precursor_rescue_20261211/keys.json)
finds two new windows with visible, stored canonical identifiers in the
corresponding formula groups, versus zero mirror hits. The MS2 sodium
case has 20 group rows, w1:152179 has 11 and passes the original M+2
halogen filter. Additional exposure is 3,591,101 rows over 40,745,321 in the
full alternative union (+8.81%). The admission used 3.19 CPU-s, 1.11 GiB
RSS and 0.57 GiB peak anonymous memory. These are opportunities before
stage-1 pruning and scoring. The optimistic raw gain ceiling for just the
two newly accessible members would be 2 × .85 / 607 = .00280 if both
ranked first with zero displacement. Neither has a measured board effect.

w1:53574 has no direct source or sparse canonical match in its 9,017-row
formula group. Before accepting this as evidence of missing support, check
the remaining literal spellings only in this group against the read-only
prefix of MetricKeys. Expect at least one canonical match because the
physical ledger found one in the 100 ppm interval. No full scan, no RDKit,
no fresh replay. One vector lookup and import. Predict ~3–6 CPU-s, .002
CPU-h, zero GPU, 1.3 GiB mapped RSS, 2 GiB cap, 25 s limit.

### 2026-12-11 · Alias found in the third opportunity

36537 recovered [one canonical alias](../../data/tmp/discovery_precursor_rescue_20261211/aliases.json)
at row 59,588,497 for w1:53574. The exact index covered every one of
8,885 remaining spellings without a sparse key in that group. All three
oracle formulas therefore have a catalogue key. Only two are covered
by the blind correction plus the current alternatives. Process 2.53 CPU-s
and 2.12 GiB peak RSS. The binary probes touched more mapped index pages
than estimated, with 0.51 GiB anonymous memory and 0.84 GiB peak cgroup
charge including file pages. No index build or cache extension. 36538
passed the final eight fixtures in 2.42 s, 0.52 GiB peak anonymous memory.

For a clean replay run `python -m scripts.discovery.precursor_rescue`, then
`python -m scripts.discovery.precursor_rescue_keys`, then the latter with
`--aliases` under cpujob. The first and second readers bind frozen inputs
and the preceding outputs by digest. They refuse to overwrite the recorded
products. These are retrospective development controls. Keep the complete
roster and report this cell separately. A high median error alone neither
identifies a bad label nor justifies excluding a case. All 33 examples
come from public-library controls and none supplies evidence that broader
precursor searches will transfer to the test population.
