# Frozen 512-draw writer yardstick

The primary panel is the 524 native C3 evaluation queries with
truth-to-nearest-library Tanimoto below .7. The 430 C3 queries in
[.7, .85) are the secondary panel. The 192 above or at .85 are
retained as a check. Keep NP, public and Enveda-180 distinct in reports.
Native-weighted public C3 below .7 is the first decision readout.
Native weights omit Enveda-180, so report uniform and native-weighted
metrics together and count E180-only lifts as zero native gain. The complete 2,750-query panel also retains C1/C2
and their independently ranked stock-only comparison.

The archive baseline is the released step-3000 c2 writer's retained
valid structures from 512 draws at its actual W1 first formula.
The archive discarded raw lexical tapes and deduplicated native IDs.
Use its observed competition-key reach as the historical baseline.
For future generators the evaluator expects an attempted-draw receipt,
including empty outcomes, and certified keys of actual emitted valid
structures. Report reach before judging.

## Drawings and judge

The host freezes the old up-to-500 W1 candidate roster and picks its
first physical representative per competition key by W1 order. The
evaluator removes every exact C3 target key from the stock background
across formulas and sources, including old successful W1-generated
truths. This isolates the writer's ability to put the target back in
the measured roster. For each writer choose the earliest emitted
physical representative for every competition key. The mixed roster
keeps the fixed stock drawing whenever both sources carry that key.

The common judge is F0 step 4737 EMA and its exact drawing/acquisition
binding. Score the emitted representatives on the same physical
acquisitions as the stock. The archive uses its pre-existing canonical
graph for F0 where the computed competition key matches the emitted
identity. This judge is independent of writer likelihood. A generator
that uses this judge or derived scores as input needs a different,
untouched verifier before its score can count as independent.

Rank by descending F0 log probability over the available full-bag
reads, breaking exact ties by competition key. A scored truth receives
a best and worst rank, with unread rivals below and above it
respectively. A reached truth with an unread score receives zero credit
and is counted separately. These bounds concern unread rivals and use
that explicit policy for missing truth scores. Report writer-only and
mixed top-25/RR plus stock-only ranks for C1/C2. Literal served-list
displacement is a separate paired read using `writer_benchmark.py` and
Astra's issuer.

## Future arm handoff

Builders and scoring adapters operate inside the trusted evaluation
harness. Keep `panel.parquet`, `stock.parquet` and every truth-derived
field on the evaluator side. `bags.parquet` carries measured spectrum
rows and the archived W1 hypothesis. Only the appropriate per-view
blind request and the corresponding already-screened hypothesis go
to a future generator. Catalogue, spectral memory and guide inputs
must be screened for exact-key aliases by the harness before
generation. The evaluator's deletion is a second boundary for ranking.
The static archive is retrospective. For prospective claims use the
existing sealed natural/catalogue-deleted gate with its own recomputed
views.

An arm directory has three Parquets plus `binding.json`.

- `draws.parquet` contains qid and draws for every query. A supported
  bag records 512 and an unsupported bag records zero. Both count in
  the benchmark denominator.
- `writes.parquet` contains qid, metric_key, drawing, smiles, formula
  and proposal_rank. The adapter certifies competition identity and
  chemical formula from the issued drawing without target access.
  Drawing is SHA256 of literal SMILES. Each physical drawing appears
  once per query and records a unique 1-based proposer rank up to 512.
- `f0.parquet` contains qid, drawing, metric_key, f0, n_views and
  n_scored. The independently run judge export certifies the exact
  physical graph, spectrum row sequence and checkpoint. Only complete
  acquisition rows contribute scores. Missing rows stay unread.
- The binding contains draw_budget, generator_checkpoint_sha256,
  exact_key_mask_applied (true), judge_used_in_generation (false),
  judge_binding_sha256, panel_sha256, stock_sha256, bags_sha256 and
  files (filename to SHA256 for the three arm tables). These receipts
  bind a trusted harness export. A manifest assertion alone cannot
  certify a writer's masking or sampling.

Run `python -m scripts.denovo.writer_yardstick --out <frozen dir> --arm <arm dir>`
to produce separate result files keyed by the arm binding hash. The
script consumes precomputed scores. The generating and F0 jobs have
individual compute predictions and lease receipts.

## Public anchors

The .484 to .474 known-first move is an interchange of present-stock
uplift and lost writer credit. The archived W0 forecast .135 versus the
observed .074 is a different policy, with measurable present-stock
credit in the legacy per-query pnov replay. At each fixed assumed
absence fraction, solve each anchor's conditional transfer using its
own present term. Record the exact fitted point replays and
cross-predictions if one transfer is imposed on both. The separate
fitted point replays do not identify hidden prevalence. Neither the
exact common-factor point solution nor its residual is a statistical
test of the two noisy probes. Report calibrated paired writer-credit
sensitivity alongside raw independent ranking. The projection omits
issuer displacement and cannot establish the new writer's actual
private gain. Apply the protected issuer on the exact .510 order for
the displacement claim.


Use the sign convention W1 minus known-first = gross C3 writing
credit minus present-truth displacement. The observed +.010 net
corresponds to about .022 gross at the .33 absence scenario with
the .484 present term. The weight-2 present term gives .023.
The calibration shows the unattenuated and W0-factor net predictions
beside the fitted replay. Published standalone and paired reports
keep C3 credit, present-truth loss and present uplift separate.
Conditional projections weight absent and present populations under
the same scenario and preserve both signs of the contrast. Use
`--recalibrate` to refresh those scalar reports from the signed ranks
and historical receipts without re-reading candidate-level scores.
