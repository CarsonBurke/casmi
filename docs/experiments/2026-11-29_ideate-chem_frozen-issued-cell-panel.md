---
date: 2026-11-29
line: ideate-chem
arm: frozen-issued-cell-panel
status: planned
result: unknown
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
