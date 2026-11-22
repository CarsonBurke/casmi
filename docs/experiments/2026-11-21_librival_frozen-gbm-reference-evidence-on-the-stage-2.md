---
date: 2026-11-21
line: librival
arm: frozen-gbm-reference-evidence-on-the-stage-2
status: legacy
result: pre-registration only: frozen libmatch GBM margin veto on S2o-nbL stage-2 shortlist (bench v3 dev); predicts fused NP C2 +.010 to +.040, pub C2 +.003 to +.025, pub C1 cost >= .015; read in librival frozen-gbm results record
topics: library-matching, neural-ranker
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 28047 at b2b89c7b
---
### 2026-11-21 · librival: frozen GBM reference evidence on the stage-2 shortlist · pre-registration

**Question.** Can the frozen libmatch GBM reject referenced rivals that still outrank the truth after S2o-nbL,
and which correct library matches would a hard rejection sacrifice? S2o-nbL already excludes each candidate's
own reference from analogue features. Compare its archived out-of-fold result against a fixed diagnostic that
masks candidates whose cached GBM margin against the list's null is negative. Read with and without late +2q,
after fusion, holding every other ordering fixed. Missing evidence keeps the original score. Masking every
GBM-covered non-truth is a label-informed ceiling for a covered-rival-only intervention. Neither mask is a
deployment recipe.

**Binding.** Bench v3 dev, same 1,371,319 W1 stage-2 shortlist rows and S2o-nbL score artifacts as omni-full
5c61fc5. The archived readout excludes held query keys, owners, spectra and confirmation formulas from fits,
but still permits held negatives. Upstream W1 and c2 are exposed. The GBM was trained under libmatch's series
guard and bench key holdout and its cached scores use the served reference mask. They are list-relative
LambdaRank margins from lists larger than the stage-2 shortlist. Join via (qid, canonical metric key) on the
packed bench mapping. Headline endpoint is the official single assigned key per query and expected tie RR@25,
paired against S2o-nbL on all and catalogue-only shortlist rows. Report np C2 by its existing truth-multiplicity
definition, C1 per pool, and C2 by reference coverage and fixed incumbent rival status. Preserve independent
C1 references under the cached mask. Project no unique board mix because the np/pub weights are unidentified.

**Predictions.** On all rows, fused NP C2 masking gains .010 to .040, with the covered-rival oracle gaining
.02 to .07. Pub C2 masking gains .003 to .025 and e180 C2 gains .000 to .020. The NP improvement is concentrated
on queries with a covered incumbent top non-truth, and declines after +2q if c2 lifts a different blocker.
Unconditional masking costs at least .015 on pub C1. C1 and C2 reference masks share the same GBM threshold of
zero. A viable replacement must preserve C1 RR separately and improve NP C2 relative to the incumbent and a
matched no-own-reference arm. The hard mask only diagnoses leverage and does not gate a replacement by itself.

**Price.** CPU only, two Polars threads and single-threaded libraries, expected 12 CPU-s, bound 1.5 GiB
anonymous peak and about 60 MiB logical inputs. The minimum is a projected read of the two score/metadata
tables, the compact GBM score and key maps, and one linear pass over shortlist rows per scope/score. Estimated
working-set floor ~120 MiB (keys, row selectors, two score vectors and GBM state). Compare measured CPU,
anonymous peak and RSS under a dedicated agents.slice scope. Zero GPU.

**Amendment before the obscurity read.** Lead message 167a3cec supersedes the multiplicity request. Prior2
407a1ef finds one distinct metric-key truth per NP C2 bag, with multiple W1 drawings of that key in 60.
Split NP by observed PubChem literature counts of assigned-key shortlist drawings: zero or missing, 1–5,
and >5. Preserve a separate unchecked bin if the assigned key has no shortlist row. Predict lower baseline
RR in the zero-or-missing bin and a larger oracle gap there than above five, since reference-bearing
rivals are expected to retain a relative familiarity advantage. Counts measure available annotations.
The annotation read uses the same bounds and reuses the cached model and rank scores.

**Readout parity correction.** The first pass counted 516 rows with empty metric keys. The bench's
`row_mask("all")` excludes them. Apply that rule before scoring or summarising support, then rerun
the same fixed treatment, controls and intervals. No prediction changes.

**Within-panel obscurity read, pre-registered after absolute-bin support.** The first annotation pass found only
one NP C2 truth at five or fewer PubChem literature counts. Keep those cuts to show absolute coverage. Also
split NP C1 and C2 separately at the observed one-third and two-thirds quantiles of assigned-key literature
counts, keeping equal counts together and unknown truths separate. Predict the C2 covered-rival oracle
delta is larger in the lower third than the upper third. This compares relative annotation within NP dev
and still cannot estimate performance on scarcely annotated chemistry. Price as the frozen read, plus
fingerprinting of the actual shortlist row index and an exact incumbent RR parity check.

