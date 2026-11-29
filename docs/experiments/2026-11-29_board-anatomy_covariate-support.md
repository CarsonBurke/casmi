---
date: 2026-11-29
line: board-anatomy
arm: covariate-support
status: stopped
result: v7-fix archive matches all 400 visible training-copy IDs (1,213 scans). No verified scored-cohort feature tape or complete matched .518 response tape. Board overlap, weights and regret regions remain unidentified.
topics: board-probes, dev-panels, eval-protocol, prior-shift, shortcut-leakage
---

## 2026-11-29: covariate-support (board-anatomy)

### Forecast and identification gate, before fitting

For genuine hidden inputs and genuinely comparable query covariates, predict
held-out board-vs-panel AUCs of .85 W1, .82 H1, .73 NP500 and .79 z_np
(each ±.10 as a forecast range). Expect scan count, CE coverage and adduct
to carry most acquisition separation. Incumbent confidence and catalogue
support should add separation for chemistry and routing. Predict the
covariate-only score will run high by .04–.12, and at least one exact
historical delta will miss by more than .01. Development retrieval
and supervised exposure can change outcome conditional on the features.
The exact check is one release family, with +.014 and +.012 observed.

Require a verified hidden-input artifact with an identified target cohort,
and per-query exact issued outcomes for each endpoint on the source side.
Treat post-inference features as eligible only if computed by the same
pipeline with equivalent inputs and exclusions. Use held-out group folds,
equal-prior domain probabilities, ratio caps 5/10/20 (10 primary), and
conditional 95% paired query-bootstrap intervals after freezing the
weights. Require agreement with .518 and both deltas within the intervals
and absolute point errors within .03/.01/.01. A nearest-neighbour coverage
test must use comparable input features and calibrated distances before
calling board regions unsupported. Public aggregate scores validate only.
Keep H2 sealed and V4 unexposed. A visible training-copy run can establish
artifact scope and serving parity. It cannot supply the hidden target law.

Budget for the inventory is one scan of small log, roster and receipt
metadata and a few file hashes (<15 CPU-s, <0.25 GiB peak RSS, 0 GPU-s).
If the provenance gate clears, the expected fit is <45 CPU-s, <0.7 GiB
peak RSS, 0 GPU-s. The lower bound is one scan of the source/target
projected inputs and one cross-fit of a small tabular classifier.

[Exact transfer replays](2026-11-28_ideate-chem_board-panel-transfer.md)
· [v7-fix serving receipts](2026-11-28_kaggle_active-v7-board-autopsy.md)
· [Incumbent truth locations](2026-11-29_retrieval-tail_incumbent-locations.md)

## 2026-11-29 · Artifact scope and gate result

The archived v7-fix log reports `rerun: False`, 400 molecules,
1,213 scans and 400 issued rows. Projecting only `molecule_id` from
the downloaded competition Parquet gives the same 400 IDs as
both the sample roster and v7-fix submission. The two CSV rosters
also agree in order. The raw test SHA-256 is
`2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0`.
The normalized local store has 400 queries and 1,213 scans.
The earlier input audit verified a training-scan copy for every scan and
traced the local directory named `kaggle_dry/hidden` to a synthetic
rehearsal. The 16-ID active-v7 comparison selected rows from the
same visible roster. The public score for v7-fix (58811858)
has no accessible per-query scoring-run output or stage receipt.
I found no verified scored-cohort feature tape in the local releases,
receipt inventory or notebook archives. The ID and log check took
0.51 CPU-s and 95 MiB peak process RSS. No labels, sealed panels or
GPU work were used in this audit.

[Visible v7-fix log](../../data/tmp/kaggle_v8_20261128/v7fix/casmi-arm-v7fix.log)
· [Input and copy audit](../../data/tmp/hidden_20261120/RESULT.md)
· [Scoring-run scope](2026-11-28_kaggle_active-v7-board-autopsy.md)

| Requested read | Gate status |
| --- | --- |
| Board chemistry, acquisition and incumbent output distributions against W1, H1, NP500 and z_np | Target covariates unavailable. The full scored cohort's host acquisition summary lacks public-slice proportions and the joint feature distribution. |
| Held-out two-sample AUCs, feature importance, density ratios and clipped ESS | No verified target rows. A visible-vs-panel classifier would estimate shift toward training-copy Enveda-180 queries. |
| Frozen-weight validation with CIs | W1 has the exact 2,750-query issued responses for .484 → .498 → .510 (+.014 and +.012). No complete exact .518 response tape with matched covariates was found. Its archive has W1 Stage-2 OOF scores and a W1 C3 subset, plus H1/NP500 issuance. H1's archived replay timed out in writer generation. No weighted estimates or CIs are identified. |
| Loss by class, margin, chemistry and rank, plus unsupported board mass | Unidentified. Missing target observations leave both the mass within labelled support and the mass outside it unknown. |

[Host and visible distributions](2026-11-28_kaggle_board-protocol-cell-panel.md)
· [Exact release audit](2026-11-28_ideate-chem_board-panel-transfer.md)

### Leakage review and what the score alone identifies

Independent review confirmed the roster match and the missing
scoring-run receipt. Fitting to .518, the two historical deltas, or
the .510 mask scores would import outcome information. The historical
deltas share an endpoint, a release family and the public cohort.
They are two validation contrasts with dependent errors. Class,
formula, isomer-bag and catalogue features must describe a prediction
from the same blind pipeline in each domain. Panel truth formulas,
truth membership and W1's simulated C3 masks would reveal the
outcome or encode different candidate-generation rules. Encoded IDs,
source-derived missingness, reused acquisitions across classifier folds,
and confidence from W1-trained boosters would also confound separation.
Even with good overlap, a failed back-test could indicate changed
outcomes among comparable queries, including residual supervised exposure
or different route completion. It would take a separate overlap
measurement to attribute the error to unsupported regions.

For the public .518 alone, issued MRR@25 bounds the rank-1 fraction
between .036 and .518 and the fraction outside the issued 25 between
0 and .482, treating .518 as exact. If h is the top-1 fraction and u
is the zero-credit fraction, credit is at most h + .5 × (1 − h)
and at most 1 − u. The range permits all queries to have reached the
issued 25, or all of the loss to come from zero-credit queries.
An issued miss also combines deeper ranks and unreached truths.
These are identification bounds, with no sampling CI. The W1 result
of 5/672 beyond rank 25 (0.74% [0.15%, 1.48%]) establishes a
conditional retrieval result on timsTOF catalogue-present C1/C2.
It supplies no public mass for that population. No two or three
board regret regions can be ranked from these observations.

The gate needs an organizer-authorized, label-free feature tape or
joint feature summaries for the scored cohort with a public-slice
binding. The absolute-score back-test also needs a full v7-fix replay
with exact issued responses for an eligible labelled panel. Neither
dependency is supplied by the visible commit output.

[Incumbent truth locations](2026-11-29_retrieval-tail_incumbent-locations.md)
· [Rank-moment identification](2026-11-28_ideate-system_rank-moment-identification.md)
