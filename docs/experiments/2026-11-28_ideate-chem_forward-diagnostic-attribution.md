---
date: 2026-11-28
line: ideate-chem
arm: forward-diagnostic-attribution
status: stopped
result: Stopped before per-peak projection when the lead retired the bounded static-rule line.
---

## 2026-11-28: forward-diagnostic-attribution (ideate-chem)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

### Predictions before attributing individual Forward-v4.0 peaks

1. The water-loss hypothesis may contain physical evidence
   already seen by Forward-v4.0. Its selected product could
   favor the cyclic alcohol in the model, while all other
   peaks collectively favor the same-formula rival. Inspect
   the signed q688 diol/lactone residual to distinguish a
   missing path from aggregation.
2. An expert can give one diagnostic product a larger weight
   than its intensity. At fixed candidates, ask whether
   boosting the laboratory rule's chosen peak would reverse
   adverse margins elsewhere, and whether the wrong bag
   creates equally persuasive local margins.
3. For a novel candidate, a strong diagnostic ion can be
   useful even if that mass is produced by two modeled
   pathways. The model's density and noise gate distinguish
   an unrepresented ion from uncertainty about its source.
   This signal could decide which partial graph to branch on.
4. A frequent neutral-loss feature can agree with the model
   only because both sample the same bright m/z bin. Include
   neighboring mass shams and compare same-formula rivals.

First use the graph-discordant water subset of the original
paired assay. Read the archived v4.0 per-peak densities,
noise logits and weights for exact literal candidate rows.
Verify the candidate/owner/peak coordinates through the
export receipt. Recover the relative mixed log density
against a uniform background by combining the signal and
noise gate. Use a fixed 18.010565 Da neutral loss on the
original high-resolution protonated scans. Use the fixed
.15 base trigger and the original tolerance, with ±.031 Da
sidebands. Compare the directional selected peak to the
rest of the scan and the total. Report NP500 paired
right-minus-signed wrong estimates separately if the
two archive roles and both drawings align. The per-peak
likelihood is descriptive attribution and no unique path
or kinetic claim follows. Treat the hand-selected W1 q688
as a case study. No simulation, fitting or new exposure.

Predict at least one literal q688 peak match with both
density endpoints (P=.70), mean model margin at the rule's
selected peak pointing with the motif for a majority of
eligible right cases (P=.60), and no fixed attribution-based
rescue above a +.01 W1 oracle with positive signed controls
(P=.85). Kill any water-specific production override if
it is redundant at the marked mass or if the favorable
coverage remains below +.01.

[Original graph and peak assay](2026-11-28_ideate-chem_diagnostic-pairs.md) ·
[Expanded baseline](2026-11-28_ideate-chem_archived-comparators.md) ·
[Forward peak export and minor-peak reweighting](2026-11-27_codex-fwd-cascade_casreadout-v1.md)

Forecast 4–35 CPU-s and .15–.7 GiB anon, with an analytic
floor of 2 CPU-s for bound candidate/owner joins and sparse
indexed vectors. Declare two CPUs and 3 GiB including
page cache. All reads are restricted to W1/H1/NP500.

### 2026-11-28 stopped before the read

The lead retired the static-chemistry line after the pooled and
archive-comparator results. No per-peak projection or fit ran.
The documented W1 diol/lactone case remains a one-scan residual
without a paired wrong-spectrum measurement.

Failure locus: budget. Downstream attribution cannot lift the
fixed rules' observed coverage above the adoption threshold.
