---
date: 2026-11-28
line: ideate-chem
arm: board-panel-transfer
status: completed
result: 34 scored submissions yield one complete issued W1 release family. Two adjacent exact deltas give .00355 MAE at .25× W1. Unit transfer fails, and original W1 class margins force ≥.4167 archived absence.
topics: board-probes, dev-panels, eval-protocol, prior-shift, kaggle-serving
---

## 2026-11-28: board-panel-transfer (ideate-chem)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

### Registered before fitting historical score transfer

The membership-head, absence and instrument probes inform
different estimands. A probe measures credited reciprocal rank
rather than prevalence. The host instrument describes the scored
cohort. The visible placeholder's adduct marginal is a sensitivity
scenario. W1 source NP, direct NP catalogue membership and genuine
PubChem absence are distinct concepts. The archived absence flag
also treats some unobserved candidates as absent.

Inventory every metadata row returned by the competition submission
API and distinguish numeric public scores, masks, confounded changes,
rehearsal copies and absent scores. Bind each response column to its
submission ID and release scope. Treat the literal issued W1, c2 and
.510 chain separately from older rank-tie/key proxies. Review .518
and .509 archives regarding exact paired offline support before
promoting them above proxy status.

Compare frozen zero and .25 uniform baselines, raw uniform, fixed
one-dimension reweights, and a fixed physical+chemistry panel.
Fit a scalar transfer and a nonnegative convex mixture of the
prespecified panels using the training submissions in each fold.
The mixture keeps unit scale. Also fit a bounded common scale on
the mixture as a diagnostic. Use training-side shared-anchor
covariance estimated from per-owner paired vectors. Do not use
held scores, their connected mask probes or score-derived weights
to fit the strict folds. Evaluate submission holdouts and whole
intervention-family holdouts separately. A frozen .510-probe
reweight may be shown only with its contamination marked, and
not qualify the gate. Report ranked absolute errors, material
signs and calibration scale, with a zero-forecast comparator.
No H2 inputs, new V4 exposure, neural fits or GPU.

Predict that the archive contains at most four scored releases
with directly comparable complete issued W1 reads (P=.85),
at least one 1× reweight will beat plain W1 on historical
proxy delta error (P=.7), and no reweight will meet the
deployment criterion (P=.85). Gate before examining fit results.
On the exact independent families, require lower held-out MAE
and material sign regret than zero and .25× uniform, a held-out
through-zero calibration slope in [.75,1.25], and at least
three release families with paired issued tapes to support
the comparison. Treat identification of a unique mix as a
separate claim. A useful panel can be predictive without
identifying the true prevalence.

The anticipated floor is one 2,750-row response/covariate
projection and a few dozen small covariance and constrained
fits. Expected 5–45 CPU-s and <.7 GiB anonymous memory.
Declare two threads and 2 GiB. [Existing transfer fit](2026-11-20_kaggle_the-public-board-as-an-instrument-cpu-only.md) ·
[Fixed mixture check](2026-11-28_ideate-system_transfer-regret.md) ·
[Protocol weighting](2026-11-28_kaggle_board-protocol-cell-panel.md) ·
[Population and release autopsy](2026-11-28_kaggle_active-v7-board-autopsy.md)

### Third-cycle predictions before stress-testing the two exact steps

Break the W1→c2 and c2→.510 steps apart on the same
2,750 owners. Predict that probe-derived chemistry moves
the insertion step materially closer to 1×, while leaving
the first step outside a .01 board-delta tolerance
(P=.85). The possible mechanism is a large insertion
effect in e180/absent with little effect in the NP cell.
The alternatives are a common scale or imperfect serving
comparisons. A hard timsTOF restriction removes all W1
pub rows, so an acquisition-matched population can still
leave the chemistry unsupported. Predict that the
target-free timsTOF plus visible-ion and host-median
scenario will fail to predict both exact steps within
.01 (P=.9).

Quantify whether the fit can be explained by changing the
absence fraction alone, with and without the W1
candidate-table presence proxy. Also find the range of
each held exact step when the other step is used to
restrict a capped cell mixture. In the protocol scenario
use a timsTOF-only panel, nominal host median, visible
ion margins or a ±.05 relaxation, C1 .13–.22 and
PubChem-absent .20–.27 as scenario assumptions. The
true public joint distribution is unknown. The exact-step
test is descriptive because the steps share a control
and all public outcomes are from the same board. Predict
that even the feasible two-step choice of weights, if
any, will depend strongly on the weight cap and protocol
assumptions (P=.8). An exact numerical fit supplies no
independent validation.

Estimate <8 CPU-s and .5 GiB anon or less, floor .5
CPU-s for two response projections and a small LP suite.
Two CPUs, 2 GiB declared.

## 2026-11-28 · Submission inventory

The authenticated Kaggle list returned **38 IDs**, with **34
numeric public scores** and **four blanks**. The November 21
and October 9 saved API lists add no IDs. The old libonly .151
appears as an aggregate anchor in the probe record, with no
verified submission ID in the current account listing. It is
distinct from the later .157 rows-library submission.

| Scope | Scored submissions | Interpretation |
| --- | ---: | --- |
| Complete issued W1 replay | 3 | W1 .484, c2 .498, inserts .510 on 2,750 shared query roles |
| Historical response or probe proxy | 20 | Original key/tie conventions or reconstructed masks. Eleven competitive release proxies enter the broader fit. |
| .510 mask projection | 4 | Absence, NP head, intensity floor and library-only. Shared parent and public slice. |
| Another panel or unresolved release | 7 | v7-fix .518 with H1/NP500 issuance and a W1 C3 subset, active-v7 .509 with 16 rehearsal copies, fsi-fix .518, nopop-safe .502, v6n .434 and two unnamed scores. |

The W1 and c2 archive columns match independently bound
per-owner RR on the 2,749 common rows. The omitted W1 role
has RR zero. The .510 comparison covers all 2,750 roles.
Known archive board labels agree with Kaggle. The recent
v7-fix W1 Stage-2 OOF score omits the issued list transition.
The .509 arm and .518 control completed their visible T4 runs
on 16 shared training copies. The nopop −.016 board versus
−.051 offline cell estimate also changes overlay. These
comparisons stay outside the exact holdout test.

[Submission registry](../../data/tmp/board_transfer_20261128/submission-registry.csv) ·
[Historical response semantics](2026-11-20_kaggle_the-public-board-as-an-instrument-cpu-only.md) ·
[Active-v7 autopsy](2026-11-28_kaggle_active-v7-board-autopsy.md) ·
[Provenance pair](2026-11-24_lead_board-member-advantage-from-nopop.md)

## 2026-11-28 · Exact replays and retrospective holdouts

| Direct projection | W1 → c2 | c2 → .510 |
| --- | ---: | ---: |
| Observed public | +.01400 | +.01200 |
| Uniform W1 | +.03543 | +.05580 |
| .25 × uniform W1 | +.00886 | +.01395 |
| C1/C2/C3 .16/.45/.39 | +.03446 | +.05219 |
| timsTOF-only | +.02904 | +.10832 |
| Orbitrap-only | +.03338 | +.01296 |
| Visible ion mix | +.03057 | +.06608 |
| Host median mass, all domains | +.03561 | +.05492 |
| Fixed source .11 pub/.75 np/.14 e180 | +.05534 | +.02074 |
| Archived absence set to .235 | +.03099 | +.02817 |
| .510-probe chemistry mix | +.04333 | +.01430 |
| Published nominal protocol mix | +.04722 | +.01777 |
| timsTOF + nominal median + visible ions | +.02795 | +.11304 |

The two chronological exact contrasts give MAE **.00355**
for .25× W1. Their raw transfer ratios are **.395 and .215**.
Fitting the first ratio on its own predicts +.02205 for
the second, an error of .01005. The nominal exact
leave-one-submission-out MAEs are .00449 for .25× W1,
.00683 for a refit scalar, .03570 for the unit mixture and
.00920 for the mixture with fitted scale. These three rows
repeat W1/c2 in opposite directions and use one future
anchor. The exact archive contains one operational family.

For the broader diagnostic, the family fit excludes the
held release and all peers in its declared lineage. The
fit never uses mask scores, held or otherwise, or score-derived
class and source masses. The fixed probe and source columns
are historically informed sensitivity comparisons. GLS uses a
shared-anchor covariance proxy from W1 per-owner contrasts.
Earlier-submission folds use dates from the API, which
does not report score availability timestamps. Family folds
can have later anchors and target historical interpolation.
Every fold reuses the same public sample.

| Near competitive proxy replay | Leave-submission-out MAE | Leave-family-out MAE | Earlier-submission MAE | Earlier-submission slope |
| --- | ---: | ---: | ---: | ---: |
| Zero | .0238 | .0379 | .0266 | — |
| .25 × uniform W1 | **.0188** | .0281 | **.0200** | 1.52 |
| Archived absence set to .235 | .0201 | .0161 | .0211 | .78 |
| Class-only match to .235 absence panel | .0201 | .0161 | .0211 | .77 |
| Fitted 1× mixture | .0223 | .0190 | .0249 | .50 |
| Fitted mixture with scale | .0208 | .0271 | .0221 | .61 |
| Fixed timsTOF + nominal median + visible ions | .0314 | .0357 | .0355 | .28 |

The near proxy has nine competitive arms, seven in the
earlier-submission fit. The all-competitive proxy pool has
14 arms. The .235 absence view gives all-arm
leave-submission-out MAE .0199 and slope .95, against
.0207 for .25× W1. In the near earlier-submission fold,
the .235 absence panel changes one material sign against
.25× uniform, A3, with a predicted delta of −.00092.
That is inside the ±.001 rounding range of a difference.
The class-only view reproduces the .235 panel's apparent
family-holdout improvement to within .00002 in MAE.
Accounting for rounding leaves the main model order intact.
The exact gate fails on required comparator families and error.

## 2026-11-28 · What the 0.25 coefficient hides

- **The insertion contrast is composition-sensitive.**
  The e180/absent cell gains .2921 from inserts. NP/absent
  gains .00165 and NP/present gains zero. Across C1/C2/C3
  the increments are −.00097, −.00207 and +.13661. The
  .510-probe chemistry mix reduces +.05580 to +.01430
  as a fixed weighted mean. The published bootstrap
  median is +.01385 [.00444,.02959], compatible with the
  board's +.012. Its inputs include the target release's
  .510 and two masks of its issued lists. The same weights
  worsen W1→c2 from +.03543 to +.04333 against +.014.
- **Instrument masking also changes source support.**
  W1's 1,250 timsTOF-only owners contain zero pub owners.
  Matching host median and visible adduct gives ESS 1,035
  with .811 e180 and .189 np. It overpredicts the insertion
  effect by .101. Orbitrap isolates a subset with a smaller
  offline insertion effect. The reported scored instrument
  is timsTOF. Mass or visible ion raking alone does little.
  The serve-errors adduct marginals use the visible
  training copies. Public per-query adducts are unavailable.
- **Archived absence and class share a data definition.**
  Every W1 C3 role has the candidate archive's absence flag.
  Holding original class and source margins fixed, the
  minimum attainable archived absence mass is **.41673**.
  A .235 target moves class composition to **.085/.686/.228**.
  The .16/.45/.39 target already forces at least .39 archived
  absence. The assumed .20–.27 genuine PubChem absence and
  .39 masked C3 are infeasible as simultaneous margins on
  these rows. The class-only control recovers the apparent
  predictive gain. W1 NP-source and NP-membership flags are
  also different covariates.
- **Exact numerical fit leaves wide held ranges.**
  Under the timsTOF, nominal host median, C1 .13–.22,
  archived absence .20–.27 and visible-ion assumptions,
  the 4× query cap is infeasible. At 8×, one mixture can
  fit both deltas within ±.001. Conditioning only on the
  first step leaves the held insertion **−.00865 to +.10467**.
  Conditioning on the insertion leaves the held fusion
  **+.00852 to +.07596**. The spans depend on the cell means
  and scenario constraints. They are compatibility ranges
  rather than sampling intervals.

## Decision

Keep .25× uniform W1 as the historical baseline for small
contrasts, with paired uncertainty. The archived absence and
physical panels are reproducible sensitivity scenarios.
Neither qualifies as a 1× release selector. A candidate
forecast panel needs true unmasked PubChem membership,
copy-closed timsTOF chemistry with support across class and
source, and complete issued tapes. Keep masked C3 as its
own writer stress stratum. Freeze a new panel before checking
independent later changes. Abstain on board direction when
compatible mixtures span both signs. The broader predictive
criterion includes improvement over both zero and .25× W1.

The six preregistered binary forecasts held under their
declared comparisons, Brier .0346. Independent review
identified the repeated exact edge and the coupling between
class and absence. The final replay checks both explicitly.
Job 29976 took .446 CPU-s and .126 GiB anon. Job 29984
verified the code, results and feasibility read. CPU only.

Failure locus: data. Only one release family has comparable
issued tapes. Existing archives identify differences between
selection regimes without validating a unit-transfer panel.

[Fit and diagnostics](../../data/tmp/board_transfer_20261128/transfer-report.json) ·
[Exact-step and feasibility reads](../../data/tmp/board_transfer_20261128/stress-report.json)
