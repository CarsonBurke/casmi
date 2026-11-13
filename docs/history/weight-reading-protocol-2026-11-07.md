# Weight-first checkpoint reading, 2026-11-07

Status: protocol recorded before the systematic numerical pass. Requested by the user;
this is diagnosis, with no training, weight edits, checkpoint selection or adoption.

Targets: `runs/inverse/v3_mined8x/best.pt` (research inverse),
`runs/inverse/v3_frag/best.pt` (submitted incumbent inverse),
`runs/forward/v2/best.pt` (submitted incumbent forward),
`data/models/readout_fwd_v2_g.pt` (submitted forward readout).
The first two are compared in their saved coordinate basis; independently trained
models must not be interpreted by coordinate subtraction without an alignment argument.

The user asked to minimize source-code bias. The lead has read project ontology,
selected-artifact documentation, validation rules, the complete linked weight-space blog,
checkpoint keys/shapes and selected small raw tensors. This is not a fully blind study.
No model implementation was read by the lead before this protocol. An independent
code reviewer is withholding conclusions; a separate reader sees only saved tensors.
Existing November 3 weight analyses have been located but not opened.

Pass 1: read substantial raw numeric tables and slices, inventory every tensor,
inspect finite/zero coordinates, row/column concentration, exact small-matrix singular
spectra, metadata embeddings, positional/bond tables, Q/K/V geometry, output/MLP geometry,
and same-basis checkpoint differences. Tensor names provide provisional semantics only.
Record hypotheses and alternatives before consulting implementation or old experiments.
Raw magnitude is not activation contribution. Matrix rank is not representation rank.
Attention biases may be initialized rather than learned. Include counterexamples to
each proposed bottleneck; do not identify chemical errors from unnamed coordinates.

Pass 2: independent weight-only review and adversarial mathematical controls. Verify
matrix orientation/layout only after weight-first predictions are frozen. Keep any
source-derived evidence explicitly separate. Historical behavioral measurements may
corroborate or challenge a prediction but are not new evaluation or causal evidence.

Static artifact inspection is bounded to two CPU threads, no network forward passes,
no GPU use and no training. Any subsequent resource-consuming model experiments must
use mlq and declare a separate evaluation contract. No such run is implied by this protocol.

Artifacts: `scripts/weight_reading.py`,
`data/tmp/weight_reading_20261107/`; final report and review receipts in `reports/`.
The report must state what cannot be inferred, give discriminating next tests, preserve
checkpoint hashes and distinguish observed numbers, inferred mechanisms and untested risks.

## User-requested extension after the weight-first pass

The user additionally requested overfitting evidence, recursive generalization using
`https://already-clean.goodfire.com/`, and a dark report. The lead read the complete
essay text and appendix/figure descriptions (27,084 words; downloaded source SHA256
`8052507bee6abc9625396f75dc2a19316d763430efda31b7c92e6fd39c38e7e1`).

The extension reads existing TensorBoard events for the three audited runs and compares
their best/final EMA weight endpoints, without model execution or new training.
Keep exact scalar tags, raw/EMA distinctions, update numbers, historical midrank MRR,
different candidate protocols and selection optimism explicit. Hash events/configs;
audit duplicate records. Training record counts are not validation population sizes.
Do not transfer older recipe overfitting verdicts to these checkpoints.

Recursive generalization is a temporal, semantic branching hypothesis. Inventory the
available checkpoints and distinguish reusable endpoint geometry from observed native
neuron response histories. Two endpoints or scalar curves alone cannot establish it.
Supplementary code: `scripts/weight_reading_training.py` and
`scripts/weight_reading_endpoints.py`. This amendment does not change the original
pre-unblinding predictions or retrospectively attribute telemetry findings to weights.
