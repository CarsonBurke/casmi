# v13 selected-checkpoint full-stack baseline (2026-10-12)

User requested measured C3/ranking and score effects from the existing selected
checkpoint before another generator recipe. This protocol evaluates that checkpoint;
it does not establish convergence or a limit on generation.

## Frozen inputs and implementation

`data/tmp/v13/execution_root_v4/development_generation_best_12288/checkpoint.pt`
is the immutable selected EMA checkpoint. `scripts/v13/run_baseline.py` takes an
explicit checkpoint, generator source, successful inference certificate, corpus,
arrays, conditions and B1 benchmark. Arrays are the prepared
`data/tmp/v13/execution_root_v4/arrays`, not a default arrays directory. The
certificate checks the complete model/evaluator, chemistry and actual-checkpoint
decoder test files with
no skipped CUDA tests and a completed full-width 4096-draw/beam512 preparation
using an actual B1 spectrum and its exact permitted corpus relatives. The
preparation certifies BF16 self/cross cache storage, the loaded checkpoint and
numerical source dependencies including evaluator observers. Numerical stdout
must bind the same checkpoint digest and record all 161 decode positions with
BF16 caches for both empty and full production relative context. Generator
sampling batch is fixed in the recipe after the bounded performance comparison;
4096 draws and beam512 remain unchanged. All substantial jobs use mlq; generation
runs in resumable 25-minute sessions. No timing from compilation preparation is
claimed as profiling evidence.

W1 source is `data/organization/v13-20261011/omni/source/src`, copied into an
independent snapshot with explicit dataset links. Its selected artifact manifest
is `data/kaggle/casmi-overlay-v10-guided/casmi-overlay.json`. Relevant existing
artifacts are:

- `data/eval_v2g/pool.parquet` and `ranked_v3_frag_s2_readout_bag8.parquet`;
- inverse `runs/inverse/v3_frag/best.pt`, forward `runs/forward/v2/best.pt`;
- `data/eval_v2g/scores/inv_v3_frag.parquet`, `data/eval_v2/scores/library_k.parquet`;
- `data/eval_v2/analogs_k.parquet` and historical forward rescoring deltas.

The original `data/tmp/v12/judge.sh` points to the removed omni worktree. The new
runner invokes the archived judge directly with absolute inputs and the same 14
observed leaderboard scores. New scalar measurements live only in TensorBoard;
per-query observations and products remain Parquet, operational/provenance records
remain JSON. Each invocation queues fresh input-binding verification. Terminal
unsuccessful stages stop the pipeline; explicit `--retry-stage NAME` preserves their
old job evidence and starts a separate attempt. Scientific failures are not
silently retried.

## Arms and knowledge

All 2750 frozen queries remain in denominators. B1 contains the frozen 682 np/pub
C3 queries. C1/C2 and e180 candidate knowledge remains as in W1. For B1, remove
known candidate structures at or above their own cap and old edit/guided provenance
whose routes used unpruned seeds. Regenerate ordinary NP edits from the frozen W1
query masses at the same 10ppm window; these masses include W1's declared public
precursor-error simulation and are not replaced by exact truth masses. Regenerate
spectrum-guided edits from the initial pruned control's OOF top5 references, with
all-database seeds capped and metric-identity excluded before top20 selection.
Regenerated products and newly learned products may recover a previously removed
truth: they are proposals, never inserted answers. All new full-stack products must
pass the same measured 10ppm window. Decoder provenance remains separate from
NP-edit provenance.

Analog evidence uses the original top-reference table filtered by the query's B1
cap. References are not replenished after filtering. This is an explicit matched
sparse-reference experiment, not a new nearest-analog search over the complete
permitted universe. Preserve the filtered reference artifact and its
`.counts.parquet` sidecar with original/retained counts and cap eligibility.
Inverse scores are reused only when qid, standard identity and SMILES all match;
changed rows are independently rescored. Forward likelihood/peaks and the readout
are recomputed on each arm's own shortlist.

Three arms:

1. **Control:** the pruned and regenerated W1 pipeline.
2. **Known-formula diagnostic:** control plus the B1 generator's fixed4096-sample,
   beam512, metric-deduplicated top512 proposals conditioned on the truth formula.
   This is an oracle-formula diagnostic, not a deployment improvement estimate.
3. **Formula-driven treatment:** control plus top512 proposals for every query,
   with the formula selected from the control's own OOF stage1 ranking. No truth
   formula or structure is used in generation selection; truth keys label completed
   products only for evaluation. This arm measures candidate intrusion and C1/C2
   displacement as well as C3 rescues.

Both treatments run even if the independent B1 proposal gate is negative, as
explicit exploratory baseline measurements. Refit stage1, then its top500 shortlist,
forward-v2 peak scores, five-fold forward readout, and eight paired historical
stage2 jitter fits. Fold IDs are fixed by the full sorted query universe, including
queries with no candidates; they cannot shift between arms. The ranker adds a
separate decoder-presence flag, log probability and nearest-relative features.
Readout and stage2 use the same held-out query mapping. Guided proposal/readout
selection retains historical upstream fold dependence; this is a matched
engineering comparison, not a fully nested outer validation claim.

## Readouts and interpretation

First run full-budget measured B1 generation and independent inverse proposal gate.
Then record full-stack expected RR@25 per query, plain cell MRR, weighted headline,
paired molecule bootstrap differences/intervals, and C1/C2 displacement. Raw RR
tables include per-query deltas; TensorBoard records improved and displaced query
counts by cell. Unsupported,
empty and failed proposals contribute zero recovery. Query weights are frozen from
W1's existing popularity/coverage reference, with the same non-NP cleared-score
mixture in both arms. Raw diagnostic/deployment RR artifacts have separate folders.

The historical posterior is fitted on the original C3 reach and assigns all systems
zero to Z. Hard-C3 pruning and learned recovery change those assumptions. Its new
outputs are labelled **exploratory unrecalibrated posterior**, never observed LB
uplift. Report measured full-stack changes separately; recalibration and real test
inference/submission remain further steps. The historical public W1 result is0.484;
no new leaderboard result exists merely because this pipeline completed.

## Staged compute amendment (2026-10-12, user discretion)

After reviewing marginal utility, the user authorized changing current-run scheduling. Finish the
full frozen B1 evaluation, its fixed inverse replacement comparison, and the control versus
known-formula diagnostic full chain. The coordinator now uses `--stop-after diagnostic` and records
`held_after_diagnostic` after report/posterior artifacts finish; it does not automatically start
all-query formula-driven generation. This is a staged resource decision, not rejection of the
deployment arm or a change to checkpoints, decoding budgets, queries, numerical source or gates.

The standalone inverse comparison measures replacement superiority, not union utility. A negative
result cannot by itself terminate the known-formula augmentation comparison. Deployment remains a
separate authorized continuation, to be scheduled after examining complementary truth mass-window
survival, shortlist survival, final rescues/refit losses and actual control formula accuracy/cost.
Restarting with a broader boundary reuses certified artifacts and saved jobs. Formula-matched reuse
of B1 products in future deployment is a potential optimization requiring explicit recipe/provenance
parity, not implemented or assumed by this scheduling amendment.

## User stop supersedes staged continuation (2026-10-12)

The user subsequently instructed: "no more baseline b1s ... Go on to the next things."
The coordinator service was stopped and generation job13035 cancelled. No remaining B1,
proposal rescore, diagnostic full chain or deployment stages will be scheduled. The retained
partial products do not satisfy the frozen complete682 gate and cannot establish population
uplift. `stop_requested.json` blocks both launcher recovery and coordinator submissions;
launch/journal state is `stopped_by_user`. The earlier staged amendment above is historical,
not current authorization to continue. Subsequent work prioritizes measured-condition
alignment and comparison against cleanly retrained DiffMS and relevant newer methods.
