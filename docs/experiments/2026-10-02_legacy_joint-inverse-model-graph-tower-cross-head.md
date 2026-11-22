---
date: 2026-10-02
line: legacy
arm: joint-inverse-model-graph-tower-cross-head
status: completed
result: joint inverse graph tower + cross head: isomer MRR +0.010 (.7029 -> .7132, corrected); fragment evidence adopted (v3_frag sum .7605 vs v3_base .7428); foreign decoys rejected (-0.012); joint ranker headline .449, LB 0.380 (pred .368)
topics: inverse, architecture, ranker-gbdt
moved_from: ABLATIONS.md line 2217 at b2b89c7b
---
### Joint inverse model: graph tower + cross head (2026-10-02)

One learned model replaces the coded fingerprint-only scorer: the spectrum encoder, a graph tower
(forward-model graph transformer seeded by the fingerprint MLP), and a cross head whose queries (the
condition token and the 64 strongest peaks, each annotated against the candidate's formula) attend
to the candidate's atom states and give one logit per pair. Losses: retrieval CE over all slots plus
the cross CE over the spectrum's own slots (weight 1).

Same protocol (validation spectra ≤ 4 per structure, held-out isomers included as decoys, molecules
without decoys skipped; `evaluate=` re-scores old checkpoints):

| model | val_isomer_mrr | val_cross_mrr | val_sum_mrr |
|---|---|---|---|
| `v2_e7fix` (fingerprint tower) | 0.7029 | n/a | n/a |
| `v2_joint_x2` (graph tower, 2 cross layers) | 0.7132 | 0.7393 | 0.7365 |

The isomer gain is +0.010 (0.7029 → 0.7132). (Correction, October 24: this line said +0.035, which is the cross head's own MRR, 0.7393, minus the fingerprint tower's isomer MRR, two different readouts.) The earlier 0.6053 figure used another protocol and isn't
comparable. Bench (RTX 5090): 37.8M params, 6.3 steps/s, 22 GB peak.

**Bottlenecks** (ranked), and what this round does about them:
1. No per-isomer chemistry: formula annotations are identical for isomers. Fix: fragment evidence (below).
2. Same-formula negatives only, so cross-formula scores are uncalibrated. Fix: near-mass "foreign"
   decoys of other formulas (`casmi.data.foreign`: 16 per structure, uniform over the 10 ppm window,
   4.3M rows), validated by `val_mixed_*` (ranking among isomers and foreign decoys).
3. Precursor annotation was a constant. It's now a real annotation (mass error, kind) per slot formula.
4. Ranker negatives were random. Added `--hard-neg K --hard-by <score>` (top-K by a model score, plus random).

**Fragment evidence** (`casmi.inverse.fragments`, `model.fragment_cuts`). Each candidate's bond-cut
fragments (≤ 2 cuts, from the graph records via `casmi.fragments.enumerate_fragments`) are matched to
each query m/z within the annotation tolerance with ±2 H shifts, best by cuts + |shift| then by error.
The query embeds:
- the match code (cuts × shift × ion delta);
- log1p(matches), the matched atoms' share of the molecule, and error/tolerance;
- mean tower states of the matched fragment's atoms (the union over tied best matches) and of the rest
  (the neutral loss).

Measured before training (review subagent, real corpus spectra):
- Owners explain 37.6% of their top-64 peaks, same-formula decoys 19.6%, random m/z 1.2%.
- Count-only MRR among the owner and about 10 decoys is 0.70 at 2 cuts (0.76 if weighted by
  1/(1+cuts)), so the signal is strong.
- No source shortcut: corpus decoys explain 0.189 and db decoys 0.199.
- 3 cuts is mostly noise (decoys get more matches than owners) and 10× the CPU, hence 2.

Cost:
- Collation: 912 ms/batch/worker (12 workers, about 13 batches/s).
- Step: 5.8 steps/s vs 6.3 without (−8%), 22.7 GiB peak.
- Tests: graph-record fragments equal the RDKit enumeration; matcher equals brute force; the captured
  step is bitwise equal to eager; scoring equals the training forward with evidence on.

Ablations (2×2, 7 epochs, x2 recipe): `v3_base` (foreign 0, new precursor annotation), `v3_frag`
(+fragments), `v3_f4` (foreign 4, decoys 11, same C = 16), `v3_frag_f4`. Best EMA validation
(isomer / cross / sum / mixed sum MRR):

| run | isomer | cross | sum | mixed sum |
|---|---|---|---|---|
| `v2_joint_x2` (old precursor annotation) | 0.7132 | 0.7393 | 0.7365 | n/a |
| `v3_base` | 0.7259 | 0.7460 | 0.7428 | 0.7406 |
| `v3_f4` (4 foreign + 11 same-formula decoys) | 0.7066 | 0.7382 | 0.7309 | 0.7305 |
| `v3_frag` (fragment evidence, 2 cuts), best (step 5130) | 0.6960 | 0.7676 | **0.7605** | **0.7597** |
| `v3_frag`, final (step 7182) | 0.7132 | 0.7656 | 0.7582 | 0.7573 |

**Fragment evidence: adopted.** Fragments add +0.018 sum MRR and +0.019 mixed over `v3_base`, through
the cross head (+0.022 cross MRR). The lead is largest early, at step 1026: sum 0.689 vs 0.510. The
cross head now overfits late. Train cross accuracy reaches 0.95, validation cross MRR peaks at step 6156,
and sum MRR peaks at 5130. Retrieval (isomer MRR) is 0.013 lower at the end: the shared tower serves the
cross head first. Next levers: regularise the cross head (dropout, fewer epochs) and weight the sum.
Training ran at 3.9 steps/s against 5.7 for `v3_base`, which the 5.3 steps/s GPU-only bench doesn't
explain; the loader is to be measured. Eval-pool scoring and the ranker (11312–11314, against
`ranked_joint_x2_hn`) are queued after `v3_base`'s (11308–11310).

**Foreign decoys: rejected.** They cost 0.012 sum MRR and don't even help the mixed-formula metric.
`v3_base` already ranks nearly as well among isomers plus 16 near-mass decoys of other formulas
(0.7406) as among isomers alone (0.7428): other formulas are easy, and cross-formula calibration was
not a bottleneck. Trading same-formula decoys for them weakens the isomer signal. `v3_frag_f4` was
cancelled.

Caveat, found in the pretraining review: near-mass decoys were never kept from the held-out structures.
`foreign.parquet` had no metric key and the database writes SMILES differently from the corpus, so 221
rows (180 held-out structures, ~5% of them) were trained as wrong answers in `v3_f4`, depressing its
validation. The effect is too small to reverse a 0.012 loss that the mixed metric agrees with, so the
verdict stands. Fixed: `casmi.data.foreign` now stores metric keys (rows without one are dropped) and
`MoleculeData.foreign_ok` excludes held-out keys, like `decoy_ok`.

`v3_frag`'s first attempt hit a CUDA OOM at its first validation: unpacking atom masks on the GPU
held about 0.8 GB of int64 intermediates in both captured graphs. Masks are now unpacked to bools in
collation (`x_fatoms`), and the run was re-queued. Early training signal before the crash, at
step 1000: cross loss 0.43 vs 1.05 for `v3_base`, cross accuracy 0.85 vs 0.63.

The retry OOM-ed in the train step itself, and so did `v3_base`'s configuration: the desktop browser's
GPU process grew from 2.5 to 7–8 GB, which left about 23 GB for a step reserving 23.9 GB. Fixed
without changing the maths (bench `memory`/`step` modes, half batch, fragments on):
- Eager saved-for-backward breakdown: the cross head is about 6.5 GB of 16. Attention is about 0.9 GB
  per layer, from fp32 rms_norm and cast copies over 129 padded tower tokens. The FFN is about 0.8 GB
  per layer. The graph tower is about 4 GB. Parameters plus optimiser state are 0.35 GB.
- `activation_memory_budget` 0.9 (new config key, now the default) has the partitioner recompute the
  cheapest activations. Peak: 11.90 → 6.93 GiB. Step time is unchanged in two interleaved A/B pairs:
  159 vs 160 ms and 150 vs 140 ms. Run-to-run drift is larger, 96–159 ms at the same setting. 0.8 and
  0.7 produce the same plan. 0.5 reaches 7.09 GiB at +43% time. 0.3 fails to compile: it recomputes
  the attention bias non-contiguously.
- The evaluation forward's eager warm-up added a transient 1.35 GiB, in the regular pool next to the
  step's graph pool. That was the original crash. It now runs before the train step's warm-up,
  followed by `empty_cache`, so its blocks are gone before the step's pool exists. Its capture already
  fit inside the shared pool. Peak reserved: 13.74 → 7.83 GiB.

The ranker OOM-ed at 37.7M candidates × ~100 features. `fit_oof` now builds features in blocks of
queries (training rows kept, all rows scored block by block); the OOF scores are bitwise equal to
before on a 9.6M-row subset.

**Ranker on `v2_joint_x2` scores** (with library and analogs, `np=1 pub=1`, non-NP share 0.22), paired
against `ranked_k_np22` (LB 0.346). Internal headline, and the public LB predicted under the
LB-calibrated composition (`casmi.studies.lb_calibration` with all seven LB scores):

| ranker | headline (diff, 90% CI) | predicted LB (5–95%) | diff to e7 (5–95%) |
|---|---|---|---|
| `ranked_joint_x2` | 0.445 (+0.023, 0.002–0.044) | 0.361 (0.298–0.427) | +0.016 (−0.008–+0.040) |
| `ranked_joint_x2_hn` (+500 hard negatives by `joint_mean`) | 0.449 (+0.027, 0.008–0.048) | 0.368 (0.304–0.435) | +0.022 (−0.002–+0.053) |

`k_np22` itself is predicted at +0.000 against e7. The joint ranker is the first predicted
improvement over the best LB score, and hard negatives add a little. Submission: overlay
`casmi-overlay-joint-x2-hn`, rehearsed (T4 settings) as 11307. **LB 0.380**, the best so far (predicted 0.368).

