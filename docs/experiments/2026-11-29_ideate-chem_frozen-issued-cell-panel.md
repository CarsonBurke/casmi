---
date: 2026-11-29
line: ideate-chem
arm: frozen-issued-cell-panel
status: completed
result: "Frozen same-protocol issuance covers 153 W1 targets and .61 nominal mass. Supported projections +.02771/0 vs board +.014/+.012; both inside broad noise but .01285 MAE vs .00355 at .25× W1. Incumbent floor .59347 exceeds .518. z_np has four timsTOF owners and no exact issuance."
topics: board-probes, dev-panels, eval-protocol, instrument-shift, c3-absent-truth
---

## 2026-11-29: frozen-issued-cell-panel (ideate-chem)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

### Prediction registered before rebuilding the panel or reading board values

Reconstruct exact output ranks on full signed v7-fix W1
and H1 issued lists. W1 NP-protocol C1 and strict bench NP
C2 are the primary present cells. Keep H1 as a separate
hard-present stress, with no nominal timsTOF board mass.
Use signed z_np for the genuine-absence chemistry role.
For any cell without the exact endpoint and physical packet,
leave its delivered RR unobserved. Non-issues from a complete
signed endpoint are zero. Original acquisition instrument
sets the cell. Mixed bags and QTOF/Orbitrap are stress reads.
Join membership independently by the competition key.
Keep native/expanded catalogue membership, PubChem absence
and masked C3 distinct. No truth insertion.

Freeze .16/.45/.39 class mass and nominal .235 PubChem
absence (.20–.27 sensitivity), with equal families within a
cell and equal queries within families. Use the conservative
C3-only assignment of genuine absence and a second compatibility
scenario allowing absence in any class. Weight no H1, mixed or
non-timsTOF lane into the primary point. Where data lack
class-, instrument- and release-correct coverage, carry the
probability mass explicitly. Do not renormalize.
The published weights already exist as priors. The two
historical public deltas were known in prior work. Lock the
policy before reopening either score and make no target-driven
choices. This is retrospective validation, with two steps
from one release family.

Predict the issued W1 NP C1 and C2 positive cells are
recoverable (P=.95), H1 remains off-instrument (P=.95), and z_np
has no exact v7-fix issued counterpart or historical pair
(P=.90). Predict at least .39 of nominal board mass lacks an
exact historical comparison (P=.90). Conditional projections
may fit one or both board deltas inside sampling noise by
chance. Predict no calibrated full-coverage forecast (P=.95).
Compare both contrasts to a frozen .25× uniform W1 anchor and
test compatibility at a shared mixture. Report unsupported
ranges separately from paired family uncertainty. Use the
archived public n=133 as a proxy for paired-sampling noise
and ±.001 for rounded score differences. Same-board
covariance is descriptive, because the true public per-owner
paired deltas are unavailable.

Cost floor one projection of query identities and ordered
literal outputs, cached exact key checks for those lists and
an indexed membership join. Allow one shared catalogue pass
for uncensused z_np, about 10–100 CPU-s total, 2 CPU slots
and 3 GiB cap. No fits, GPU, H2, external spectra or new
board probes.
[Fixed policy](../../data/tmp/issued_cell_panel_20261129/weights.json) ·
[Unmasked membership audit](2026-11-28_ideate-chem_unmasked-catalogue-transfer.md) ·
[Previous exact-contrast audit](2026-11-28_ideate-chem_board-panel-transfer.md) ·
[Protocol panel](2026-11-28_kaggle_board-protocol-cell-panel.md)

## 2026-11-29 · Exact issuance and cell coverage

The seven v7-fix W1 lanes recover the actual ordered metric
lists on 2,750 owners. Every ordered acquisition list agrees
with its original historical query. Score each exact key once
in its issued order. The W1 comparator's production ensemble
uses W1 for training, so its absolute MRR is a diagnostic for
selection and optimism. The weights, score policy and 153
per-owner historical weights were sealed before the board
comparison. The policy SHA is
992ee052a9bc101e260a4e6ac2087c91805413feff2246881992a8cb91e07305
and the pre-board history seal is
90f8b28c4fd0d9f9abd55d8f7c1a4f6bf084e6ea70c367c1c08ceccb84d2b5a0.
[Source and owner seal](../../data/tmp/issued_cell_panel_20261129/frozen.json) ·
[Pre-board projections](../../data/tmp/issued_cell_panel_20261129/history-frozen.json)

| Cell | Instrument | Queries / families | Issued v7-fix MRR@25 | Nominal mass | Historical paired support |
| --- | --- | ---: | ---: | ---: | --- |
| W1 NP C1, PubChem present | timsTOF | 40 / 39 | .98718 | .160 | Both |
| Strict bench NP C2, PubChem present | timsTOF | 113 / 101 | .96782 | .450 | Both |
| H1, hard catalogue present | Orbitrap | 154 / 143 | .48523 | 0 | Stress only |
| z_np, genuine absence in the unmasked snapshot | timsTOF | 4 / 4 | — | .235 | None |
| C3, present outside the masked protocol | timsTOF | — | — | .155 | None |

All 97 W1 NP C3 owners are marked absent by the protocol and
have unmasked PubChem truth keys. Their emitted MRR is .93102
under masking. The full z_np roster has 139 QTOF, 60 Orbitrap,
four timsTOF and one scanless owner. The unmasked native
catalogue has no exact truth key for any of the 204. The
separate expanded approved catalogue recovers 24, none on
timsTOF. Missing incumbent and historical-pair RR remains null
on z_np. Membership negatives refer to the indexed snapshot.

Across H1's same 154 Orbitrap owners and 1,997 ordered physical
observations, the exact signed .510 output scores .36967 and
v7-fix .48523. The paired family delta is **+.11556
[+.07124,+.15972]**. It is a different release contrast from
the two board steps. H1 retains zero nominal timsTOF mass.
[Paired H1 stress](../../data/tmp/issued_cell_panel_20261129/h1-stress.json)

## 2026-11-29 · Historical backtest and compatible mixtures

| Delta | W1 → c2 | c2 → .510 |
| --- | ---: | ---: |
| Recorded public | +.01400 | +.01200 |
| Supported nominal contribution | +.02771 | .00000 |
| 95% family interval of supported contribution | [+.01255,+.04465] | [0,0] |
| Fixed .25× uniform W1 | +.00886 | +.01395 |
| Approximate 95% public-noise half-width, including rounding | .03043 | .03656 |
| Missing-mass average that reconciles the nominal panel | −.03515 | +.03077 |

Both supported contributions, with zero filled for missing mass
as a sensitivity, fit the broad sampling proxy on both board steps.
The .25× comparator also fits both and gives lower MAE,
**.00355 versus .01285**. The 153 primary owners have essentially
zero insertion delta. The pooled W1 timsTOF read gave +.10832
for that step. Within that instrument, 448 masked-but-PubChem-present
e180 owners contribute **98.0% of the net insertion credit**.
The 37 genuinely PubChem-absent e180 owners contribute +.24308
per owner under that chemistry and protocol. This credit is
observed outside the frozen NP target cells.
[Selection decomposition](../../data/tmp/issued_cell_panel_20261129/historical-selection.json)

For the first step, the shelf proxy gives +.00267
for W1 NP C1 and +.06023 for strict NP C2, versus exact issued
+.00267 and +.06062. Shelf-to-issued differences on those cells
are too small to explain the supported/board difference.

Approximate public noise uses the historical all-W1 paired
delta covariance divided by 133. The two contrasts share a
release and public cohort. The true public per-owner covariance
is unavailable. These are chronological contrasts evaluated
with one frozen policy and no fitted transfer parameters.

With actual absence inside C3, .39 board mass is unsupported
throughout the .20–.27 absence range. The distribution-free
MRR delta bounds are [−.36229,+.41771] and [−.39000,+.39000].
Allowing actual absence in any class raises unsupported mass
to **.39–.66** and widens the delta bounds to
[−.64866,+.68061] and [−.66000,+.66000]. Both observed board
deltas fit one mixture. The joint feasibility check constrains
the sum of the missing contributions as well as each step,
since the two steps telescope to an RR difference.

The incumbent level provides a stronger falsifier. Under the
nominal map, the two supported cells alone contribute
**.59347 [family interval .57933,.60484]** to MRR@25.
This exceeds the .518 board score even if every other board
owner scores zero. The supported conditional MRR would need
to be at most .84918, against .97290 measured. If the cell
MRRs are kept unchanged, restoring level compatibility by
prevalence alone requires moving at least **.07645 of total
board mass** from present C1/C2 to actual absence in those
classes. This is a sensitivity to the class assignment.
[Board backtest and feasible mixtures](../../data/tmp/issued_cell_panel_20261129/board-backtest.json) ·
[Incumbent-level check](../../data/tmp/issued_cell_panel_20261129/incumbent-level.json)

Keep the frozen owner and nominal-weight tapes for paired
v8 diagnostics on the two primary cells, with H1 as separate
stress. The nominal incumbent floor and missing absence
issuance rule out using agreement with the broad noise bands
as a promotion gate. A board gate needs a harder timsTOF
present holdout and matched blind issuance on an adequate
timsTOF genuine-absence cohort, or an identified bound on a
specific arm's effect in those strata.

The 3,108-owner panel freeze took 98.97 scoped CPU-s,
.36 GiB anon and 2.67 GiB with page cache. The projection
and board read each took under one second on CPU. No new
inference, training, H2 read or board submission. All five
registered binary forecasts held, with Brier .0055 for
this tightly related batch.

Failure locus: data. Same-instrument chemistry selection,
in-sample present-cell credit and missing genuine-absence
issuance prevent this panel from forecasting the board.
