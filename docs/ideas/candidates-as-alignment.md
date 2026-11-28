---
idea: candidates-as-alignment
title: Candidates as an alignment
status: open
since: 2026-11-09
pitch: a query's candidates are an alignment of hypotheses: candidates attend to each other and are scored against the consensus
topics: neural-ranker, architecture
---

# Candidates as an alignment

## Claim

**Candidates as an alignment.** AlphaFold reads co-variation across an MSA. A query's top candidates are
an alignment of hypotheses: let candidates attend to each other (aligned atoms, set attention over the
list) so the judge scores each relative to the others and reads the consensus substructure.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-28: Cross-fitted Top3 set ranker

Candidates share evidence through learned attention slots under an exact
metric-key listwise objective. The test uses actual blind formula and
catalogue issuance, paired acquisition evidence, and four independent
producer complements. On H1, replacing the first legacy formula with
the blind Top3 shelf lowered V7 R@128 by .110 [−.180, −.047].

Failure locus: inputs. The tested proposal policy displaced reachable targets
before the set ranker could compare them. This read measures candidate
support and V7 order. The learned attention comparison is pending.
[Matched stack experiment](../experiments/2026-11-28_ranker-union_matched-formula-stack.md).

### 2026-11-28: Widen the serving formula menu

Keeping the Top3 drawings and appending the first legacy formula lane
improved the fixed likelihood blend by .01564 MRR on chemistry-weighted
W1 [.00858,.02298] and .07936 on H1 [.03073,.13704]. Proposal
contributed .01912 and .08593. Ranking where both policies contained the
truth changed by −.00347 and −.00657, respectively.

Failure locus: inputs. The first formula menu excluded recoverable truths.
The wider control also shows that added rivals can displace existing truths
under the simple blend. The same fitted set ranker still has to be compared
on both menus.
[Matched stack experiment](../experiments/2026-11-28_ranker-union_matched-formula-stack.md).

### 2026-11-28: Condition on independent measured acquisitions

On chemistry-weighted W1, the fixed exact-reference term changed MRR
by −.00158 [−.01353,.01063] and the fixed candidate-withheld analogue
term changed it by −.04740 [−.08664,−.00955]. Exact independent,
adduct- and CE-matched reference evidence covered 5 of 63 offered C1
truths and zero offered C2 truths. The broad simulation supplied far
denser positive support than the independent public held profile.

Failure locus: inputs. The fixed comparison measures sparse public
exact-reference coverage and this specific analogue fusion. A matched
reference regime with learned attention remains an open comparison.
[Reference experiment](../experiments/2026-11-28_ranker-union_library-reference-stack.md).

### 2026-11-28: Subtract candidate likelihood on background acquisitions

On fixed NP500 drawings, the blend loses .14199 MRR [−.17329,−.11216]
when the mean background likelihood is subtracted from each view.
The fixed-drawing rho rises from .13843 to .49161. Most background
spectra use nearby precursors with product and precursor m/z shifted
to the drawing's acquisition condition.

Failure locus: inputs. The estimated offset is shared across right
and wrong views and can add common candidate ordering. This test
rejects full subtraction using the measured background bank.
[Candidate null experiment](../experiments/2026-11-28_ranker-union_native-candidate-null.md).

### 2026-11-28: Add the native shelf to the exact historical ranker

Extending the historical ranker on its own W1 family folds raises
proposal coverage from 1,274 to 1,277 of 1,713. All three new truths
rank below 25. Plain MRR falls .00727 [−.01189,−.00283] and
chemistry-weighted MRR falls .00408 [−.00919,.00142]. Reusing the
same new features on the old shelf changes chemistry-weighted MRR
by +.00145 [−.00510,.00963].

Failure locus: inputs. The strong incumbent had already offered
almost every reachable truth from this append. Novel rows rarely
had original spectral-reader evidence. The trial tests a historical
ranker on a shelf with differing feature coverage. The V4 role-
matched set objective and generated-candidate training remain open.
[Incumbent-plus result](../experiments/2026-11-28_ranker-union_incumbent-plus.md).

### 2026-11-28: Compare native evidence on the reduced held union

At K128 the legal H1 legacy and V7 union gains .09740 recall
[.04667,.15287]. W1 chemistry-weighted recall gains .04408
[.02510,.06811]. Physics on the H1 V7-only proposals scores
.50376. Adding same-formula legacy rivals takes it to .17938,
close to .17935 on the complete H1 union. Physics on the W1
union adds .00025 chemistry-weighted MRR [−.00145,.00214]
against the same scorer on the old slate.

Failure locus: inputs. Comparable candidate likelihood does not
correct for the harder rivals that the legacy source nominates.
The measured contrast isolates candidate support. Whether the
set ranker can learn from these rivals remains open until the
fresh legacy fold tape qualifies.
[Reduced held read](../experiments/2026-11-28_ranker-union_reduced-legacy-v7-physics.md).

### 2026-11-28: Replace the first-formula dependency using isotope and lattice evidence

The blind measured menu reaches .973 of W1 disjoint and .994 of H1.
The fitted selector's top three reach .767 and .760 against the first
legacy formula's .939 and .974. The V7 three-formula hedge at K128 has
paired recall losses of .138 on chemistry-weighted W1 [.095,.180] and
.104 on H1 [.032,.182] against the previous Top3 selector.

Failure locus: inputs. The tested formula ordering removes many reachable
truths before the set ranker can compare structures. The observed menu
keeps most exact formulas. The read compares complete selector recipes and
leaves the isolated contributions of isotope and fragment TIC unresolved.
[Selector experiment](../experiments/2026-11-28_ranker-union_isotope-lattice-selector.md).

### 2026-11-28: Keep five plausible formulas in one exact-key slate

The stock MS2 posterior reaches .981 formula top five on H1, .928 on
W1 disjoint and .862 on NP500. At fixed K128, Top5 V7 gains .022
[.008,.043] in chemistry-weighted W1 recall and .040 [.020,.060]
on NP500 against Top3. The matched legacy-first V7 comparison changes
by −.008 [−.025,.016] on chemistry-weighted W1 and −.058
[−.105,−.014] on H1.

Failure locus: inputs and cost. A fixed allocation of candidate slots
can discard targets whose formulas are present. The exact paired Physics
tape exceeds the registered compute budget. The measured comparisons
leave learned joint ordering open.
[Five-formula experiment](../experiments/2026-11-28_ranker-union_latent-formula-top5.md).

### 2026-11-28: Calibrate V7 across plausible formulas and test H1 union support

The within-lane normalized score plus original formula log-posterior
gives .635 chemistry-weighted W1 R@128 against .651 for legacy-first
V7, delta −.016 [−.030,.002]. On H1 the union of both nominal K128
slates raises proposal recall from .636 to .708 against Top5 alone.

Failure locus: inputs and cost. This score calibration leaves a
proposal gap on W1. The exact Physics tape exceeds the registered
fit budget. The sealed H1 geometries leave learned joint ordering
and robustness to the serving union unresolved.
[Calibrated merge and joint ranker record](../experiments/2026-11-28_ranker-union_latent-formula-joint-ranker.md).

### 2026-11-28: Preserve incumbent drawings and append the clean Writer's candidates

On signed W1 family folds, the exact clean Writer K16 append raises
chemistry-weighted MRR from .808 to .822, paired +.014 [.004,.023].
C3 rises from .360 to .578. Chemistry-weighted proposal adds .025
while the ordering of shared truths contributes −.011.

Failure locus: comparison. The development fit preserves
archived reader values and reads fresh Writer evidence on appended
keys. The complete released shelf and the external guard remain
separate validation requirements.
[Clean Writer reach and order](../experiments/2026-11-28_ranker-union_clean-writer-reach-and-order.md).

### 2026-11-28: Trace clean Writer losses before ranking

[C3 routing trace](../experiments/2026-11-28_ranker-union_clean-writer-c3-routing.md)
shows that the clean Writer K16 introduces 295 exact keys on the
438 masked-parent misses. The old query policy would admit 192
on the same draw stream. Among the remaining all-query K16 misses,
33 more truths occur in compatible draws and 110 are absent from
them. Family-held ranking on the extended shelf reaches .57831 MRR.

Failure locus: inputs. The route and offer cap determine which
generated hypotheses reach the ranker. Within-shelf ranking
improvements cannot recover those removed upstream.

### 2026-11-28: Center clean Writer evidence within formula

The formula-relative features and explicit append flag jointly
change unweighted W1 MRR by −.00505 [−.00963,−.00050] against
the query-centered fit with identical keys. The chemistry-weighted
change is −.00126 [−.01032,.00745].

Failure locus: comparison. Relative to the held incumbent,
the fit loses .05160 on H1 and .02351 on the historical
NP500 supplied-formula shelf. Restricting the full scores back
to parent keys recovers .03945 on H1, locating most of its loss
in placement of appended false rivals.
[Formula-relative Writer experiment](../experiments/2026-11-28_ranker-union_clean-writer-formula-center.md).

### 2026-11-28: Mask prior and Writer blocks on the matched guard

The frozen exact 123-feature ranker gives permuted .32178 and
rho .84242. Masking only the clean Writer fields gives
.32419/.84034. Masking capped popularity gives .20669/.57298,
and masking broader catalogue provenance and both Writer
generations gives .10143/.08571.

Failure locus: inputs. The stage's original structure-derived
inputs dominate the permuted read in this intervention. A score-
free refit still needs independent evidence on the appended
drawings to test their ranking.
[Matched guard attribution](../experiments/2026-11-28_ranker-union_clean-writer-guard-attribution.md).

### 2026-11-28: Score clean Writer rivals with fresh independent readers

The family-held refit uses fresh E2E no-RAG, Physics, Forward
and guarded measured references on the shared shelf. W1 C3
gains .13177 [.07146,.18877] against the wider archive.
H1 loses .25447 at unchanged recall. NP500 permuted MRR is
.01670 and rank rho .16705, above the strict .12 limit.

Failure locus: inputs. The score-only recipe retained genuine
C3 proposal gains and lost ordering on shared truths. Coverage
from the four measured channels did not restore incumbent
ordering in this refit.
[Independent-evidence refit](../experiments/2026-11-28_ranker-union_clean-writer-independent-evidence.md).
