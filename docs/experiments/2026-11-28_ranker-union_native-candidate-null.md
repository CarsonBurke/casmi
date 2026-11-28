---
date: 2026-11-28
line: ranker-union
arm: native-candidate-null
status: completed
result: "NP500 full candidate-null subtraction lowers fixed-blend MRR@25 .45889→.31690 (−.14199 [−.17329,−.11216]) and raises fixed-drawing rho .13843→.49161. Raw perm and shuffle both .000. Reject this calibration."
topics: forward-model, neural-ranker, shortcut-leakage, eval-protocol
scratch: data/tmp/ranker_union_20261128/candidate-null/
---

## 2026-11-28: native-candidate-null (ranker-union)

NP500's fixed native likelihood blend gives raw donor rho .13843.
Within-physical-formula centering raises it to .15545, including on
the same usable qids, and lowers right MRR .45889→.43805. The
native models can prefer the same candidate for different spectra
within an isomer set. Estimate that general explanatory tendency
from independent background acquisitions before ranking.

For each unique drawing and observed adduct, use eight V4-admitted
public high-resolution donor measurements from other exact keys.
Prefer unrelated same-formula donors and deduplicate copy
components. If there are too few, fill from the nearest same-adduct
precursors within two neutral Da. Translate those fallback product
and precursor m/z by the same recorded shift so neutral losses are
unchanged. Keep the native matching law and both full-V4 models.
Compute the mean donor likelihood with the stock acquisition
aggregation. Subtract the same cached value from each drawing's
right and official fixed-right raw donor evidence. Preserve the
exact right slate, candidates without valid null coverage, and its
query denominator. Report both engines and the fixed blend on
right MRR@25, raw perm, shuffle and fixed-drawing rho, with actual
match and fallback support.

Predict blend rho from .09–.14 and right MRR from .44–.48. Same
formula exact donor coverage will be thinner for heavy or rare
natural-product formulas. Make no claim that lower measured rho
demonstrates stronger spectra unless right MRR holds.

Prepare at most 49,763 candidate/adduct targets and 398,104
candidate/acquisition terms. Shared formula and adduct structure
should allow fewer than 15,000 compact raw/translated scan views.
This stage uses the signed V4 role and spectrum mappings and
the existing NP500 fragment bridge. Budget 6–60 CPU-s (3 CPU-s
floor), 1.3–2.5 GiB anonymous, two CPUs, 4 GiB host and 100
seconds. Both native scorers together need about 730k–796k
terms. Based on the held right native job, expect 60–110 useful
GPU-s plus host setup and likelihood matching. Declare two CPUs,
5.75 GiB queue host cap, 4.75 GiB process host and 4 GiB VRAM.
Reserve 400 wall seconds for the measured packed native path
and its cold starts. No model fitting.

[Initial fixed-drawing guard](2026-11-28_ranker-union_matched-formula-stack.md).

CPU 28962 sealed 391,094 terms, of which 61,684 use a donor
with the exact same formula. The compact set is 10,667 physical
views, covering 49,678 of the 49,763 original drawing/query rows
through 49,676 distinct candidate and adduct targets. CPU scope
used 4.59 CPU-s and 1.10 GiB anonymous. Both request geometry
checks agree byte-for-byte with the signed native slate. Most
null terms are mass-shifted background, so a result alone will
not identify the same-formula-only counterfactual.

Read raw and residual variants on the exact NP500 right and
official fixed raw donor evidence. Use the same null offset in
both views and retain the raw score where no null bank exists.
For the right MRR deltas report 5,000 paired family resamples.
Read cost is forecast at 5–22 CPU-s and under 1.2 GiB anonymous,
two CPUs, 2.5 GiB cap and 70 wall seconds.

### 2026-11-28 · Measured right and donor results

GPU 28972 scored all 391,094 native terms per model. The likelihood
phases used 72.28 CPU-s for Physics and 43.05 for Forward, with 2.83
and 2.57 GiB anonymous and 1.51 and 1.10 GiB Torch reserve. CPU
28976 read the signed tapes in .64 CPU-s at .68 GiB anonymous.

| NP500 model | Raw right | Residual right | Paired MRR change, 95% CI | Raw rho | Residual rho |
| --- | ---: | ---: | ---: | ---: | ---: |
| Physics-v5 | .44468 | .29772 | −.14696 [−.17773,−.11687] | .12462 | .49055 |
| Forward-v4.0 | .45456 | .31188 | −.14269 [−.17244,−.11389] | .16192 | .49413 |
| Fixed blend | .45889 | .31690 | −.14199 [−.17329,−.11216] | .13843 | .49161 |

Right proposal recall stays .736. The official raw permuted
and independently shuffled whole bags score .000 in each arm, with
zero proposal recall. The blend's same-drawing wrong MRR is .03650
with the offset versus .04359 without it. Rho uses all 500 owners
in the residual arms, and 495–497 in the raw arms. All six arms
miss the .12 rho gate. Subtracting a common offset from both views
can impose shared candidate ordering. The mostly mass-shifted
background bank does not identify a same-formula-only calibration.
Keep the raw Physics channel for incumbent-plus and test the gate
on that fitted model.

[Scored NP500 receipt](../../data/tmp/ranker_union_20261128/candidate-null/np500-read.json).
