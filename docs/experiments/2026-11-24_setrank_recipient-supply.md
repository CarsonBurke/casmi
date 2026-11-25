---
date: 2026-11-24
line: setrank
arm: recipient-supply
status: completed
topics: neural-ranker, metric-key, eval-protocol
result: "40k roster retains 39,182 bags / 33,368 exact keys after the four-panel metric-key screen; guard-v2 forward used 33,360 owners in fit or selection. 20k retains 16,602 keys; kgroups5k 23,619 keys with fitted c2 scores. Common clean-reader training features remain unavailable."
code: scripts/setrank/supply.py
scratch: data/tmp/setrank_20261124/
---

## 2026-11-24 · Exact recipient and active-forward census

The prior ranker needed independent reader-scored training bags. The
registered 20k and 40k experimental recipient rosters predate the current
simdata four-panel guard. Count eligible bags, corrected metric keys,
same-formula DB support and overlap with active fit/selection owners. Check
the packed kgroups5k bags as a possible source of deterministic spectrum
and graph inputs.

Prediction from the earlier bench census and diagnostic investigator read.
The larger registry retains roughly 33k identities, the smaller roughly
16.6k. Nearly all of the larger survivors are active guard-v2 forward
owners. The kgroups alternative has over 20k eligible exact identities but
mostly Enveda-180 bags and its writer scores are fitted. This census tests
exact-key overlap only. Family, acquisition-copy, auxiliary and synthetic
teacher exclusions require their own signed witnesses.

Minimum work is a projection of 1.8M scan owners and one exact-key anti-join
per roster. Expect under .005 CPU-h, 0 GPU-s, and under 0.5 GiB peak anon.
Inputs are hashed on the same read to bind the result.

### 2026-11-24 · Read and fit decision

| Source | Bags after exact outer screen | Distinct corrected keys | Keys with ≥64 DB representatives | Owners in guard-v2 F fit or selection |
|---|---:|---:|---:|---:|
| 20k registry | 19,623 | 16,602 | 15,786 | 16,596 |
| 40k registry | 39,182 | 33,368 | 31,744 | 33,360 |
| kgroups5k | 25,935 | 23,619 | | 23,618 |

The 40k registry can cover the sample size. The archived guarded forward
fit cannot label this cohort. Its prior census removed 35.5% of forward
and 35.6% of writer fit scans when reserving the wider registry. Processed
copy closure was sampled on 768 scans and found four additional links.
These counts are before full processed-copy and family closure. Of the
surviving kgroups5k bags 17,982 are Enveda-180, its positives are inserted,
and its archived c2 features read fitted acquisitions.

The result blocks an all-reader fitting run. The economical next source
is one common 40k holdback with processed-copy closure, a disjoint
family calibration split and the four locked evaluation panels. Apply
the union to every reader's fit, initialization, selection, synthetic
teacher and aux roles. Veto the panel truth keys even as training rivals.
Keep the training guard out of label-blind candidate nomination.
Use one complementary fit per included reader, on the exact top-64
drawings and scans the downstream learner can use. Freeze the reader
checkpoints across ranker fit, calibration and outer evaluation. An
independent-reference C1 stream and blind, reached or missed C3 lists
are needed to fit class coverage and omission. The DB roster supplies
C2 discrimination. Budget and record each guarded refit and score
production using its actual signed candidate/scan census.

### Model and decision contract

`casmi.setrank.SetRank` reads standardized or otherwise scaled spectral
scores, candidate descriptors and acquisition summaries. Its pairwise
bias uses packed Morgan Tanimoto, shared nonempty Murcko scaffold,
measured one- and two-edit distance, and formula match. The row control
uses the same input encoder and heads with zero attention layers. A
separate omission logit trains against the miss outcome on blind slates.
Reader or embedding columns extend the input without changing the
model mechanism. Existing archives do not contain a complete edit-edge
or peak-residual export for these four panels.

The decision layer accepts calibrated mass for each formula/class cell,
the probability that the cell's truth is in the list and conditional
SetRank logits. Each key receives the sum of its mutually exclusive
cell contributions. Drawings in one cell are aliases of one event.
Unused mass goes to the omitted outcome for query NLL and ECE. The
default portfolio sorts unique posterior mass. An exact dynamic program
can enforce explicit C3 prefix bounds and returns the highest expected
MRR order consistent with those bounds.

The board probes constrain population scenarios. Prior-only .121 is
the popularity-only credit. The .157 read is `rows_library` and the
library-only anchor is .151. Their shared fit suggests C1 near .18
under its assumptions. `rows_not_pubchem` .063 is reciprocal-rank
credit for non-PubChem identities, including some other-catalogue
truths. The nopop −.016 comparison constrains the value of broad
provenance under its paired recipes. These aggregates leave individual
class probabilities, C3 coverage and per-candidate prior offsets
underidentified. The prior API therefore takes explicit base masses
and reference evidence, with a positive C3 floor. Calibration
coefficients and the ship gate remain open pending held inputs.

[Exact-key census](../../data/tmp/setrank_20261124/supply.json) ·
[Previous supply audit](../../data/tmp/ranker_20261121/supply/NOTES.md) ·
[Cross-fit protocol](../bench-crossfit.md) ·
[Board mixture evidence](../model.md)

### 2026-11-24 · Lead decision

The lead superseded the 40k complementary-refit proposal. Keep the
supply census as evidence of the cost and exposure problem. Use
current guarded W1 reader caches for the first family-held five-fold
proof and certified Stage 2 caches for promotion. The revised input
audit documents eligibility and the remaining writer blockers.
[Cache qualification](2026-11-24_setrank_cache-qualification.md)
