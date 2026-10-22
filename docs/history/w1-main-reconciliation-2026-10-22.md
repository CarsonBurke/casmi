# W1 → main source reconciliation map, 2026-10-22

Read-only audit for [P0 of the integrated plan](integrated-plan-2026-10-22.md). Nothing was merged.
**V** = read or run; **I** = inferred.

## Which tree is W1

- Common ancestor: `omni` HEAD `7aa6664` (also the merge-base with main). The archive
  `data/organization/v13-20261011/omni/source` is that commit plus `unstaged.patch` and untracked files.
  It is byte-identical to `data/tmp/fcp_transfer_v4/w1_source` (V). Experiments labelled "W1" since
  Oct 11 (FCP, env prior bags, the posterior judge) ran on this archive.
- The submitted overlay `data/kaggle/casmi-overlay-v10-guided/src` (Oct 9) differs from the archive in
  12 files and lacks `denovo/`, `studies/`, `envprior`, `novelty`, `transductive`, `forward/simulate`,
  `generate/{repair,editprior,isomers}` (V). Production-relevant archive changes are off by default or
  feature-neutral on W1's inputs, except `metric_key` (below).
- Merge **from the archive**; use the overlay's saved outputs as parity references.
- `kaggle/kernel/casmi_submit.py` on main is byte-identical to the submitted kernel; `kaggle/build_assets.py`
  needs the archive's version (stages the readout and guided ranker) (V).

## Direction of risk

Main → W1 numbers: none. Every main addition (`fragment_alternatives=0`, `fragment_query_pooling`,
capture/context paths) defaults off, and the v3_frag config and forward-v2 checkpoint set none (V).

W1 → main research: real.
- W1's inverse `CrossHead` runs the last layer with `queries=1` and caches cross keys; a similar change
  moved BF16 logits by up to 0.0069 (ABLATIONS ~4611). Shifts denovo embed/prepare/measured,
  acquisition and action-evidence inputs (I).
- W1's composed first-layer forward weights change `fragment_states` used by `action_evidence/export.py`.
- W1 removes gradient clipping in `forward/graph.py`, `inverse/train.py`, `inverse/pretrain.py`.
- W1's checkpointer saves on a background thread; main's `publish_run_state` can publish before
  `last.pt` exists.
- Breaks on take-theirs: `studies/combiner.py` (`feature_blocks`), `studies/fwd_isomer.py`
  (`forward_scores`; archive has the fix), `scripts/fcp/prepare.py` (`candidate_store`),
  `scripts/inverse_architecture/{prepare,capacity}.py` (`_record_fragments` tuple),
  `inverse/ranking.ShortlistEval` (no `super().__init__`), `forward/ranking.py` replay layout (I),
  main-only symbols in `tests/test_inverse*`, `test_forward_sessions`. `scripts/fcp` hash freezes fail
  by design.

**Open decision, `metric_key`:** ABLATIONS says the official metric strips stereo; the local
`docs/history/casmi-mean-reciprocal-rank.ipynb` does not. Effect 9/2,749 eval queries (11 slots). Keep
both keys behind a parameter until resolved.

## Per-file map (30 shared modules)

19 changed only in W1, 2 only in main, 9 on both sides (V).

| File | W1 change | Main change | Conflict | Parity check |
|---|---|---|---|---|
| analogs | index position returned | – | no | stage 1 |
| cache | general CSR cache, madvise | – | no | tests |
| checkpoint | async save | – | semantic (forward/train) | `test_forward_sessions` |
| chem | forkserver workers | stereo-free `metric_key` | decision | dedupe diff |
| cuda_graph | docstrings | stream fix, `capture_ready` | no; take main | `test_cuda_graph` |
| data/test_set | drop unreadable spectra | – | no | kernel |
| eval/candidates | – | `metric_keys_nostereo` | no | with chem |
| eval/pool | `merge_guided` | – | no | pool rebuild |
| eval/shortlist | formula column | – | no | stage 1 |
| forward/bench | `--eval` | – | no | – |
| forward/data | `peak_desc` layout, `fp_dim` | – | breaks forward/ranking | GPU |
| forward/graph | clipping removed | – | changes main training | config option |
| forward/model | centring, lib dropout, fragset, composed weights | query pooling | yes | GPU v2 |
| forward/score | `ItemScorer`, peaks, signatures | – | breaks fcp/prepare, fwd_isomer | GPU |
| forward/train | boost, condition mean, Replay | sessions, run_state | yes | tests |
| generate/pipeline | seed threads | – | no | `test_generate` |
| inverse/annotate | `annotate_slots` | – | no | GPU |
| inverse/bench | no `pin_memory` | – | no | – |
| inverse/data | numba gather, `cross_only` | `x_alt` fields | yes | GPU |
| inverse/fragments | `_record_fragments` tuple | alternatives | breaks scripts | CPU fragment equality |
| inverse/model | `queries=1`, key cache, attribution | alternatives, `return_state` | yes | GPU v3_frag |
| inverse/pretrain | SPD pairs, no clipping | – | no | `test_pretrain` |
| inverse/score | joint ckpt, peaks, cache bytes | ScoringContext, capture | yes | GPU |
| inverse/train | mined/generated, Replay | exclusions, sessions | yes | tests |
| metric | – | doc path | no | – |
| molstore | shared CSR mol cache | – | no | record equality |
| rank | guided features, numpy blocks, deterministic | – | breaks combiner | exact boosters |
| submit | guided rerun, readout | – | no | kernel CSV |
| training | `grad_norm`, `Waited`, LR scale | – | no | tests |
| transformer | `queries=` | – | no | via GPU |

W1-only modules to add: `combined`, `critic/`, `data/{generated,mined}`, `evalcache`, `eval/extend`,
`forward/{fragset,readout,simulate}`, `generate/{guided,repair,editprior,isomers}`, `joint/`, `omni/`,
`peaks`, `envprior`, `novelty`, `transductive`, archive `studies/*` (including `arm_rr`).

## Tests

Archive `tests/`: 372 pass, 51 skip against the archive source on CPU (two failures were artifacts of a
/tmp copy). Against the overlay only 174 pass. Bring `test_submit`, `test_readout`, `test_rank_speed`,
`test_molstore`, `test_peaks`, `test_evalcache`, `test_fragset`, `test_speed`, `test_editprior`,
`test_envprior` and the critic/joint/omni/combined tests with their modules. `test_inverse`,
`test_forward`, `test_generate`, `test_analogs`, `test_checkpoint`, `conftest` need three-way merges.

## Phases and parity checks

1. **CPU (2–3 days, 1–2 CPU-h via mlq):** rank, eval/{pool,shortlist,extend}, evalcache, analogs,
   cache, molstore, generate/*, data/{generated,test_set}, envprior, peaks, training, checkpoint,
   transformer, studies; fix combiner and fwd_isomer. Checks: (a) stage-2 boosters exact, following
   `data/tmp/v10_edit/paired.py::reuse_baseline_zero` + `aggregate` (141 features,
   `data/models/ranker_v3frag_g_s2/fold*.txt`, `data/tmp/v10_edit/cache/base.parquet`, against
   `data/eval_v2g/ranked_v3frag_g_s2.parquet`; previously max error 0); (b) rerun `data/tmp/v10_g/fit.sh`,
   expect headline 0.5415 and identical booster files; (c) `studies/s2_sensitivity --fits 8` →
   `ranked_v3_frag_s2_readout_bag8.parquet`, `arm_rr` → `g_bag8` in `data/tmp/v10_redteam/probe_rr.parquet`;
   (d) stage-1 rebuild per `data/tmp/guided/chain.sh` (ran from rankfold, so judge inexact refits against
   an overlay run).
2. **GPU (3–5 days, ~1 GPU-h):** keep W1's numeric paths and port main's additions onto them
   (alternatives/`return_state`, `JointScoringContext`, sessions, `capture_ready`, clipping as a config
   defaulting to each run's original behaviour). One mlq job, overlay vs merged code, same GPU/dtype,
   bitwise: v3_frag on a fixed subset of `eval_v2g/new_rows.parquet` vs `scores/new_inv_v3_frag.parquet`;
   forward v2 `--peaks` on a shortlist subset vs `scores/fwd_v2_pk.parquet` and `peaks/fwd_v2/*.npy`;
   readout inference vs `scores/fwd_v2_readout.parquet`; main-vs-merged on denovo embed and
   action-evidence export fixtures. Run W1 twice for the GPU noise floor.
3. **Kernel (0.5 day + ~1 GPU-h):** `submit.py`, `kaggle/build_assets.py`; `data/tmp/kaggle_dry/run.sh`
   (T4 fp16, 58 min) on `hidden/` vs `submission_hidden_v10g.csv` (398 rows).
