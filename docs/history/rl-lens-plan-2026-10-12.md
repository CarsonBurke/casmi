# Plan: scorer credit, selection and support (RL-lens review, 2026-10-12)

Source: read-only review of the retrieval → inverse → forward → ranker chain
through a reinforcement-learning lens (proposal = action, scorers = value-like
surrogates, LambdaRank ranker = decision rule, headline MRR@25 = return).
Measurements stay in [ABLATIONS.md](../../ABLATIONS.md); this file is the plan.

## Goal

Close the largest measured headline losses first, in (expected gain × cheapness)
order, without spending GPU time on questions existing artifacts already answer.

Measured loss budget (rank_comb_s2, headline 0.498; ABLATIONS 2026-10-05):
truth absent from pool 0.187, stage-1 cut at top-500 0.014, outranked within
shortlist 0.301 — of which ~0.285 is a same-formula winner, the truth's formula
ranks first in 96–99% of shortlisted queries, and winners are mostly dissimilar
to the truth (Tanimoto < 0.4: 0.136; ≥ 0.8: 0.013) and usually more popular
(removal bound +0.077).

## Success criteria

- Every Phase 0 hypothesis below is resolved with a number on existing
  artifacts, or explicitly marked unresolvable from them.
- No adoption decision uses a single stage-2 fit difference < 0.01 or a
  calibrated difference < 0.03 (existing jitter/LB-noise evidence).
- Any code change ships with the smallest focused test in `tests/` and passes
  the touched area's existing tests.
- GPU work (Phase 2+) is queued through mlq, one deterministic run per
  contrast, with mechanism, control, selection metric and adoption gate frozen
  before launch (per docs/validation.md).

## Key decisions

- **FiLM centring is closed, not a work item.** `film_centre`/`film_track` were
  run (ABLATIONS 2026-10-04): tracking fixes the gradient norm, metrics do not
  follow; reading was "keep off, treat the gradient norm as cosmetic."
- **Forward sum-vs-mean aggregation is not a work item.** Every candidate of a
  query is scored on the same spectra, so dividing `fwd_ll` by the query's
  spectrum count is a per-query constant and cannot change any within-query
  ranking the ranker or metric sees.
- **Selection-metric alignment is decided by audit, not by intuition**
  (Phase 0.1), because `val_hard` is a superset ranking (random decoys + hard
  decoys), not obviously the deployment distribution either.
- **Joint multitask training stays rejected** unless a decoupled arm first
  shows the forward ranking gain survives with the inverse frozen (gradient
  cosines −0.95…−0.996 and inverse −0.020 in joint runs are demonstrated
  negative transfer for those recipes).

## Phase 0 — CPU audits on existing artifacts (done 2026-10-12; results in ABLATIONS.md)

All three audits resolved negative or negligible: selection divergence
3/14 series, ≤ 0.0038 sacrificed (Phase 1.1 not triggered); forward nulls
0.043% with zero true/shortlisted-truth nulls (Phase 1.2 not triggered);
popularity shortcut concentrated in C3 and rank 26+ misses, not C1/C2
near-misses (informs Phase 3 controls). Phase 1.3 was already stated in
docs/validation.md. Next action is Phase 2, on `go`.

0.1 **Checkpoint-selection divergence.** For every `runs/inverse/*/evaluations.json`,
    compare argmax over evaluations of `val_mrr` vs `val_hard_mrr` (raw and EMA):
    how often they pick different steps, and the `val_hard_mrr` sacrificed at the
    `val_mrr` pick (and vice versa). Resolves whether the default
    `select="val_mrr"` in `InverseTrainConfig` is leaving anything on the table.
0.2 **Forward null bias.** Join `data/eval_v2/scores/fwd_v2*.parquet` nulls to
    `data/eval_v2/pool.parquet` and queries: null rate overall, among true rows,
    among stage-1-shortlisted truths, and by class and candidate mass. Resolves
    whether MolStore "unusable" molecules (status 2) silently demote a
    class-conditional slice in stage 2.
0.3 **Popularity-shortcut sensitivity (desk check).** From the same tables,
    quantify how the stage-2 truth rank co-moves with the winner's popularity
    gap within same-formula sets, to size Phase 3's control before designing it.
    (Removal bounds already exist; this adds the per-query dose-response.)

Gate: each audit ends in a number in ABLATIONS.md, dated, with artifact scope.

## Phase 1 — Small code changes conditional on Phase 0

1.1 If 0.1 shows systematic divergence (different argmax in a majority of runs
    with non-trivial sacrificed metric), flip the `select` default to
    `val_hard_mrr`, update the config comment, and add a focused test in
    `tests/test_inverse.py` asserting the default. Otherwise record the null
    result and change nothing.
1.2 If 0.2 shows truths or shortlisted truths null at a materially higher rate
    than other candidates, make forward scoring report null rate by truth
    status (and surface it in `casmi.submit`'s existing unscored count), with a
    focused test; the fix for the underlying unusable molecules is Phase 4
    scope, not a silent fill-in.
1.3 Add the adoption-threshold rule (Success criteria, bullet 2) to
    `docs/validation.md` if not already stated there in those terms.

## Phase 2 — Model-mined same-formula negatives (GPU, mlq)

The largest addressable loss (0.285). Prior evidence (ABLATIONS 2026-10-05):
mined decoys (48 best 10 ppm-window structures per owner by v3_frag mean
spectrum embedding; 76–90% same formula) in 8 of 15 slots gave stage 1
+0.011 (p_better 0.82) and stage 2 −0.001 for `v3_mined8`; the cross-only
variant `v3_mined8x` (mined kept out of the retrieval loss) had the best
validation of the family (`val_hard` 0.6919) but was never taken through the
chain. The mined trainer support is not in the current tree; the tables
(`data/decoys/mined.parquet`, `mined_fp`) remain.

**Step 2a (frozen 2026-10-12, queued): take `v3_mined8x` through the chain.**
No training; both checkpoints verified to load under the current tree
(0 missing/unexpected keys, CPU check). One variable against the control:
the inverse checkpoint. Both stage-1 rankers refitted with current
`casmi.rank` code, identical settings (`--hard-neg 500`, scores = inverse +
library + analogs on `data/eval_v2/pool.parquet`); stage 2 = fwd-v2
(`runs/forward/v2/best.pt`) on the union of both arms' top-500 shortlists,
scored once, then `--rerank` per arm. Outputs:
`scores/inv_v3_mined8x.parquet`, `ranked_p2_{frag,mined8x}_s1.parquet`,
`scores/fwd_p2_union.parquet`, `ranked_p2_{frag,mined8x}_s2.parquet`.
Comparison: paired headline bootstrap (both truth worlds) of arm − control
at stage 1 and stage 2, plus per-class headlines.
Prediction: if cross-only mined negatives are the active ingredient, stage 1
repeats mined8's +0.011 or better and stage 2 no longer cancels it (mined8's
stage-2 loss is attributed to retrieval-loss contamination, which 8x removes
by construction). Adoption gate: stage-2 paired 90% interval excludes 0, or
gain ≥ 0.01 with no class worse beyond its noise band; differences < 0.01 on
a single fit are ties. Falsifier: stage 2 ≤ control + 0.005 — then mined
negatives in this form are closed and Step 2b does not run.

**Step 2b (only if 2a passes):** restore mined support in the trainer and
scale the cross-head group (more mined slots, refresh from the 2a checkpoint),
v3_frag recipe otherwise, held-out competitor exclusions unchanged.

## Phase 3 — Decoupled forward discriminative fine-tune (GPU, mlq)

Forward head fine-tuned with a ranking loss on frozen stage-1 shortlists,
inverse frozen, likelihood kept as an anchor term; stage 2 retrained and paired
against the v3frag_s2 chain. Controls: spectrum-swap and structure-only
(gate) controls at chance, per the stage-3 build's precedent. Gate: forward
must beat stage 2's winner on > 50% of costly same-formula confusions
(currently 33–42%) before any headline claim.

## Phase 4 — Proposal support expansion (CPU + GPU scoring)

Guided/graph-repair generation beyond one-edit-from-NP-seeds, measured as
recall–cost with C1/C2 displacement and independent rescoring (research R3/R5).
Upper bound 0.187 headline points; adoption on full-chain MRR, never on
proposal recall alone. Includes the Phase 1.2 unusable-molecule population if
0.2 shows it matters.

## Risks / open questions

- Phase 2 mining can leak held-out truths through the miner's own ranking;
  the existing competitor-exclusion machinery must cover mined sets, audited
  before training.
- Eval v1/v2 numbers are not comparable; every contrast binds to one version
  and exact artifacts.
- `NON_NP_SHARE` is weakly identified ([0, 0.43]); no phase may hinge an
  adoption decision on NP-membership features alone.
- Ranker fold leakage across deposited series is untested; if Phase 2/3 gains
  appear only in ranker OOF and not in the paired headline, run the
  series-grouped fold check before believing them.

## Validation plan

- Phase 0: the audit script's printed tables, reproduced headline via
  `casmi.eval.report.report` where a ranked table is touched.
- Phase 1: focused `tests/test_inverse.py` (or nearest sibling) test plus the
  touched module's existing test file, run with CUDA hidden where the test
  allows.
- Phase 2/3: frozen protocol in ABLATIONS.md before launch; paired bootstrap
  (`casmi.eval.report.bootstrap`) and stage-2 jitter means
  (`casmi.studies.s2_sensitivity`) for any stage-2 claim.
- Phase 4: `casmi.studies.loss_budget stages` before/after on the same pool
  version.
