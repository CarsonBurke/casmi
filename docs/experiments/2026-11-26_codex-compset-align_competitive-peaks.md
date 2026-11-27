---
date: 2026-11-26
line: codex-compset-align
arm: competitive-peaks
status: planned
result: unknown
topics: np-chemistry, forward-model, eval-protocol, shortcut-leakage, neural-ranker
code: scripts/compset_align/run.py
scratch: data/tmp/codex_compset_align_20261126
---

## 2026-11-26 · Training-free rival-aware spectral contrast

[Idea 8](../ideas.md) asks whether the candidate set can
supply information that a pointwise scorer misses. The
[frozen four-engine audit](2026-11-26_codex-frontier-autopsy_frozen-frontier.md)
found that 117/120 shared Top-5 failures had a same-formula
consensus blocker. [Multistep TIC](2026-11-26_codex-multistep-tic_frontier-residue.md)
found more support is often shared and that tight two-cut
existence beat native existence on NP500. Searches for
set-normalized scores and lock-mass found no previous test
of this exact comparison.

Read all 500 historical NP500 K64 right and independent
table_perm queries, 154 H1 K128, and 1,713 W1 disjoint
from the same signed geometry and score releases. For full
slates build two-cut monoisotope product-ion matches in the
recorded and native (de)protonated channels. Compare
tight 5 ppm/.001 Da existence, smooth exact signed mass
evidence with a Gaussian at the same scale, and their
within-formula set contrast. No held labels, provenance,
candidate-only features or supervision enter the evidence.

Use retained observed product peaks and normalized sqrt
intensity. For observed peak evidence q in [0,1], pointwise
score is weighted log(1+4q). Within a formula group use
metric-key-level evidence and compare this pointwise score
to centered peak evidence weighted by 2 SD(q) or
max(q) minus mean(q). The latter weights precise minority
matches. Centering alone cannot change a within-formula
rank. Read unnormalized-to-candidate-set pointwise, pure
competitive residual, and pointwise plus residual. Include
singletons as zero set evidence and keep unsupported
drawings outside the competition, preserving all query
denominators at evaluation. No fitted per-peak weights.

There is no independent lock mass identified in the signed
pack. Test a separate hypothesis-conditioned sensitivity:
when the formula group's predicted precursor and recorded
charge/adduct agree within 15 ppm, use the signed residual
as a common multiplicative m/z adjustment for that group
and scan. Raw is the primary arm. The sensitivity uses the
same policy on the independent swap; it is neither
instrument calibration nor a truth-labelled offset.
Record realized correction eligibility and magnitude.

The guarded native monoisotopic Forward-v3.1 checkpoint
and all issued pointwise scores are archived. Its complete
peak emissions were not retained. Existing shared-yield
CPU replay from the exact checkpoint preserves 9,453
candidate-scan instances on fixed truth/blocker pairs.
Reuse its signed per-peak tape for a separate paired
diagnostic with the same pointwise vs set comparison.
Its BF16 CPU aggregates differ slightly from the native
GPU release, and its label-selected pairs do not form
full candidate slates or a swap gate. Whole-panel CPU
checkpoint replay extrapolates to ~22.6 CPU-h at the
measured 71.3 ms/instance, so the fast falsifier uses exact
geometry and archived Forward scores for the full read.
Gate results from the full geometry replay cannot certify
per-peak Forward on independent complete slates.

Read exact metric-key MRR@25 with expected ties,
right-vs-swap candidate Spearman on finite nonconstant
common keys, and five-family-OOF fixed-base additions to
the archived Forward-v3.1, four-engine frontier, W1
full_2q and H1 Stage 2. W1 full scores retain the entire
shelf with zero delta off the native neural window.
Within formula, also compare full slates with identical
pointwise score magnitude and query/scan normalizer.
Require NP500 perm <=.100 and median Spearman <=.25.
Call this fast feature promising for a learned CompSet
only if it yields positive family-paired ranking lift
over matched pointwise evidence and positive matched
increment over archived Forward, with evidence it is not
just a calibration or tie artifact on an out-of-NP panel.
Read 95% family intervals and all denominators. If no
headroom clears that bar, keep the learnable combination
untested and do not train an architecture from a negative
fast probe.

Prediction: tight continuous evidence improves on binary
support on mass-rich compounds. Competitive weights
expose structure-specific differences but can overweight
sparsely observed or false mass matches. Residual-only
rank may fail the swap gates even when the correctly
anchored pointwise correction passes. Within frozen
emission pairs expect small or heterogeneous gains.

One mmap geometry pass per issued drawing and one small
K x U calculation per physical scan and formula group
are the analytical floor. Compute no RDKit parses.
Forecast 140–840 CPU-s (floor 80), four cores, 1.1–3.0
GiB anon (floor .6), 6.5 GiB inclusive and 1,000 wall-s
on full combined geometry, or disjoint panel slices
under the same cap. Scoring and family fits take
25–155 CPU-s (floor 18), up to 2.0 GiB anon, 6.5 GiB
inclusive and 435 wall-s, four cores. The selected
emission replay read uses existing outputs only, estimated
5–35 CPU-s (floor 4), up to 1.2 GiB anon, two cores,
3 GiB inclusive and 175 wall-s. Focused fixtures
estimated 4–15 CPU-s, one CPU, 1.4 GiB cap and 100
wall-s. Zero GPU for this probe.

### 2026-11-26 · Controls and panel execution

Compute binary tight evidence with the observed-m/z
tolerance convention. Keep a linear-intensity binary
control to compare the earlier multistep result with the
main sqrt-intensity placement. In the matched read,
evaluate truth-formula-only ranks as a diagnostic on the
same query denominators. This distinguishes changed
isomer order from a different cross-formula score offset.
Archived base fusions are conditional on those frozen
predictions and do not imply end-to-end nested retraining.
Geometry executes as three disjoint lanes of work, with
NP500 right and perm in one job and H1 and W1 separate.
The forecast and total work remain as above. For W1 use
four cores with a 6.5 GiB cap and 1,000 wall-s, for NP500
both lanes two cores, 5 GiB and 620 wall-s, and for H1
two cores, 4 GiB and 430 wall-s.

### 2026-11-26 · Archived per-peak pair diagnostic

CPU 27302 read 1,668 signed roles from the fixed
Forward-v3.1 replay in 14 job wall-s and .69 GiB
anonymous queue peak. It reconstructed the saved CPU
mixture before comparing equal physical peak axes.
Compare forward product-only pointwise likelihood to
the same margin weighted by the candidates' absolute
difference in signal responsibility. The bounded
Bayes vote is a second arm, using the difference in
two candidate posteriors under equal priors.
These are pairwise reads, with no swap or K-candidate
context in the retained replay.

| Same-formula, clean pair cohort | Broad pointwise | Broad disagreement | Difference [95% family CI] |
|---|---:|---:|---:|
| NP500 shared failures (29) | 3.5/29 | 5.5/29 | +.0690 [−.0690, +.2069] |
| H1 shared failures (33) | 5/33 | 16/33 | +.3333 [+.1818, +.5152] |
| W1 shared failures (54) | 6/54 | 16/54 | +.1852 [+.0769, +.3019] |
| W1 clean fixed controls (1,548) | .6350 | .5142 | −.1208 [−.1472, −.0937] |

Forward contributed to the selection of shared
failures. The wins there bound what could be
recovered in those pairs. They do not estimate
the unconditional value of disagreement. The broad
Bayes vote is .6402 on W1 controls compared with
archived native .6424 and matched product-only
.6350. Its matched difference is +.00517
[−.00465, +.01506]. At tight tolerance disagreement
moves H1 8/33 to 15/33, and leaves NP500 and W1
severe wins unchanged. Ranks and swap behavior
remain untested for exact per-peak Forward on whole
slates.
[Emission report](../../data/tmp/codex_compset_align_20261126/emission/report.json).

### 2026-11-26 · Sealed geometry coverage

Jobs 27303, 27305 and 27304 scored the frozen NP500,
H1 and W1 geometry in 28, 17 and 68 job wall-s,
respectively. Peak anonymous memory was .88, .57
and 1.18 GiB. Each NP500 lane has 24,787 physical
candidate rows, H1 has 19,703 and W1 has 218,896.
Geometry supports 1,711 of 1,713 W1 queries
and 218,768 of its rows. Denominators retain all
queries. NP500 right uses 3,551 distinct retained
physical scans, with 3,511 formula–scan associations
eligible for the precursor shift. The swap has
only 44 eligible of 3,600 signed formula–scan
associations (2,781 distinct scans). H1 has 3,201
eligible of 3,201 associations, and W1 18,359 of
19,070. This imbalance is a reason to read raw
evidence as primary and treat the shift sensitivity
as hypothesis-conditioned. The full rank job will
apply both shortcut gates to each fixed arm and
the same fold-selected blend on right and swap.
