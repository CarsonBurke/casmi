---
date: 2026-12-11
line: discovery
arm: writer-input
status: completed
result: On 845 blind queries Writer V5 keeps all 2,053 scans but 30,412/77,472 repeated ions. Filling missing responses and unused positions from raw peaks adds 8,613 repeated ions at the same width, without removing any measured entries. Accuracy untested.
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

### 2026-12-11 · Geometry and carrier check before the replay

37606 verified the signed fit digest 8bed6d33, read the checkpoint's
primitive configuration via pickle opcodes without constructing its model,
and verified the raw input schema. Limit 21 s, actual 1 s, .01 GB anonymous.
The nine-scan, six-energy, 182-peak lossless configuration is confirmed.
Also check the numerical query projection used for analog search, without
opening a donor. Its four carrier classes share the measured precursor for
shifted matching and a coarse neutral-mass prior. Count collisions between
exact adducts and departures over 1 Da from the median measured neutral mass.
The aggregate effect on donor choice is outside this read.

### 2026-12-11 · First read and a stricter control

37615 passed five fixtures (.38 GB anonymous). 37616 replayed the two caps
in 3.32 CPU-s, .80 GiB RSS and .41 GB anonymous. All 2,053 scans supplied
positive peaks, but the measured input retained 147,842 of 389,815 positive
observations. Removing the inner 128 limit alone at 182 total increased
the count by 12,940, with fewer observations on five owners and fewer
repeat ions on six. The polarity check erroneously treated uppercase modes
as unknown, so normalize case and rerun the same comparisons.

For a stricter control keep every native token and every original nonzero
breakdown entry. Allow additional observations from below the original
per-scan cutoff, requiring strictly smaller weights than the 128th, unique
exact agreement on representative slot and m/z and agreement on every
occupied slot. Fill only vacant positions with additional ions separated
from native peaks of the same adduct by more than twice the alignment
tolerance. Prefer repeated observations, then highest weight. Measure on
the 182-per-scan acquisition and again on raw peaks. Expect over 1,000
additional observations without deleting any on the first control. Same
CPU fixture and real pass, budget 5–12 CPU-s (.0034 CPU-h), .9 GiB RSS,
import/digest and replay floor 3 CPU-s, .8 GiB, 2G and 3G caps, 28/41 s.

### 2026-12-11 · Measurement retention at the input boundary

37626 passed seven [fixtures](../../tests/test_discovery_writer_input.py)
with Numba disabled, 1.44 s and .40 GB anonymous. 37627 ran the compiled
[audit](../../scripts/discovery/writer_input.py) on the same signed roster
in 2.51 CPU-s, .76 GiB RSS, .38 GiB sampled anonymous. Reproduce under
cpujob with `python -m scripts.discovery.writer_input`. The digest-bound
raw projection reproduces both observed arrays, every adduct, the precursor
and the scan order exactly. The adduct calibration table matches the signed
fit buffer. The acquisition, spectrum, packing, writer, synth and analog
store modules used here match the 36038 source tree byte for byte.
Both the blind formula path and decoder call `hypothesis_rows` before
their respective formula annotations. This read stops before annotation.

| Stage | Positive observations | Aligned ions | Repeated ions | Normalized intensity |
|---|---:|---:|---:|---:|
| Uncapped with native alignment | 389,815 | 295,551 | 77,472 | 9,150.55 |
| First nine scans | 389,815 | 295,551 | 77,472 | 9,150.55 |
| Acquired top 182 per scan | 222,896 | 169,980 | 41,086 | 8,838.41 |
| Inner top 128 per scan | 174,269 | 132,603 | 31,770 | 8,656.35 |
| Actual 182 per query | 147,842 | 107,617 | 30,412 | 8,538.28 |
| Omit inner cap, still 182 per query | 160,782 | 113,764 | 35,680 | 8,601.33 |

All 2,053 scans still contribute. Each observation is a positive
scan-by-token weight. Sum the squares to restore intensity in units of
each scan's maximum. An ion here means one aligned token, repeated when
at least two slots are positive. The uncapped control uses the same
float32 m/z representation and greedy same-adduct alignment throughout,
so realignment can split or merge tokens. These are counts of detections,
which may include background, isotopes and intact precursor peaks.

The first 182 cut applies to 812 scans. The 128 cut applies to 995 scans
from 509 queries, 181 of them with spare final positions. The final
selection truncates the already aligned list on 334 queries. Overall
521 queries have fewer observations and 306 have fewer repeated ions.
The memory preserves 37.93% of observations, 39.25% of repeated ions and
93.31% of intensity. Dropping only the inner cut adds 12,990 observations
on 423 queries and removes 50 on five. Repeat counts rise by 5,328 on 290
and fall by 60 on six. Unchanged counts need not mean identical tokens.

| Additional entries with native evidence fixed | Queries | Observations | In existing rows | New rows | More repeated ions |
|---|---:|---:|---:|---:|---:|
| Acquired 182 per scan | 422 | 12,196 | 6,245 | 5,780 | 5,087 |
| All raw peaks | 426 | 17,583 | 11,217 | 6,049 | 8,613 |

The strict test operates on the weight matrix before learned pooling.
Raw additions increase repeated-ion count by 28.32% and intensity by
55.88 normalized units. The most targeted intervention is to recover
the 11,217 missing responses on already chosen tokens first. It leaves
their position, representative m/z, strongest peak and slot unchanged.
Compare with a control shuffling the recovered responses among compatible
same-adduct acquisition slots, then separately test filling vacant
positions. Use identical annotation, donor context, formulas and budgets
to isolate effects before a joint refit. Extra detections alter persistence
and collision-energy summaries and can reintroduce noise. No inference,
proposal, retrieval or leaderboard change has been measured.

### 2026-12-11 · Acquisition and precursor findings

- 620 queries have multiple scans, 388 multiple exact precursor m/z values,
  289 multiple adducts, 206 both polarities. Adduct charge agrees with
  all 1,554 positive and 499 negative mode declarations after lowercasing.
  Instrument identity (1,315 timsTOF, 330 QTOF, 408 Orbitrap scans) is
  absent from the Writer features. All 2,482 reported eV values survive
  exactly, with 435 stepped scans, none negative. The 401 scans missing
  eV have no original energy text. The encoder averages individual energy
  features and retains the number known.
- Float32 casting changes 2,040 precursor values and would change 385,267
  raw peak coordinates, maximum errors .0572 and .0596 ppm. The largest
  difference for the neutral mean is .0586 mDa. Thirteen queries span
  over 5 mDa in neutral units and two over 50 mDa. The formula mean's
  nominal window excludes at least one scan-derived center on four queries
  and all centers on three. No formula lookup or support claim.
- The separate [analog projection](../../src/casmi/aligned/analog_retrieval.py)
  emits 32,290 search and 77,139 matching peaks, two empty queries at
  each step. Four carrier classes collapse distinct adducts on 41 queries.
  A fixed class shift differs by more than 1 Da from the declared conversion
  on 282 scans (139 ammonium, 102 formate, 31 water losses, 10 chloride).
  Median-over-classes differs by over 1 Da from the declared per-scan
  neutral median on 150 queries. This affects input to the donor mass
  penalty and carrier geometry, separately from the formula mean. The
  coarse penalty is only .0005 per Da up to 200 Da. No donor was read.
