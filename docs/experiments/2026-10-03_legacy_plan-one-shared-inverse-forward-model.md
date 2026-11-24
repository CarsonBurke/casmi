---
date: 2026-10-03
line: legacy
arm: plan-one-shared-inverse-forward-model
status: completed
result: forward signal adds +0.045 headline in stage 2 (CI +.025..+.065, mostly C3); shared joint models trail standalone fwd-v2 pipeline (stage 2 .494-.498 vs .516); v6 critic np MRR@25 .347 vs readout2 .269
topics: omni, forward-model, ranker-gbdt
moved_from: ABLATIONS.md line 2902 at b2b89c7b
---
### Plan: one shared inverse–forward model (2026-10-03)

**Why.** The inverse model has already grown into the forward model's territory. Its cross head reads
the candidate's atom graph and explains peaks with bond-cut fragments (`casmi.inverse.fragments`: a
learned MetFrag). Meanwhile two molecule encoders are trained apart:
- `GraphTower.graph` is the forward model's `MoleculeEncoder` class with identical shape (d 256,
  6 layers, 8 heads, same atom vocabulary and pair codes). The only difference is the global token: the
  fingerprint MLP's output in the inverse model, a learned vector in the forward model.
- The forward model's objective is dense: log-likelihood of every peak of every training spectrum.
  The inverse objective picks one structure out of ~16 slots. The dense signal should teach the
  encoder the bond and fragment chemistry the cross head needs, and it is the forward model's route to
  generalising to unseen (C3) structures.
- Both read `data/splits` (`train_excluded_mols.npy`), so a forward-trained encoder has never seen
  the inverse validation or eval-query structures. Transfer is leak-free; assert key disjointness at
  load anyway.
- For context: no public notebook trained its own forward model. Their forward gains (ICEBERG/GLACIER,
  about +0.006 to +0.013 LB) come from MassSpecGym checkpoints we cannot use. Their biggest gain is
  fusing two independent engines (+0.015 to +0.023). That is the bar a merged model has to clear: it
  must beat the ensemble of the separate models, not just each one alone.

**What stays outside the network.** A thin LightGBM layer keeps the priors (PubChem/COCONUT/LOTUS
counts, NP membership, generated flags), library and analog features, and query-relative features. It
is fitted OOF on the eval pool and weighted by the LB calibration. Reasons:
- every leak so far was a prior or source feature (the `pc_sids` C3 patch, spectral-library
  depositors); in the GBM they are visible and auditable, inside a network a leak looks like skill;
- the right prior weight depends on the test's class mix, which only the calibration sets.

The test-time cascade also stays: cheap retrieval over every isomer (median ~5,000), then the
expensive joint score on the top 500 (`casmi.rank.shortlist`).

**Stage 0: is the forward signal worth sharing?** No new training.
- 0a. Stage-2 ranker (`ranked_v3_frag_*_s2`) against its stage 1, paired headline and per-class
  change, C3 in particular.
- 0b. Forward model alone on the inverse validation protocol: each held-out spectrum's owner against
  its same-formula and hard decoys, ranked by `spec_ll`. Reports `fwd_isomer_mrr` and `fwd_hard_mrr`,
  directly comparable to `val_isomer_mrr` 0.70 and `val_hard` 0.67. Needs a small scorer over
  `IsomerEval`'s pairs with the forward collator.
- 0c. Complementarity on the same pairs, against `v3_frag`'s cross score: Spearman correlation of
  per-spectrum reciprocal ranks, MRR of each alone, MRR of a rank average, and the oracle max.
- Gate: if forward adds under +0.005 headline in 0a and 0c's rank average is no better than the
  inverse model alone, stages 2–3 are deprioritised. Stage 1 still runs, because a better encoder can
  help even when the forward score adds nothing as a feature.

**Stage 1: forward-trained encoder as the inverse tower's start.** The cheapest test of a shared
representation.
- `v3_frag_fwdinit`: the `v3_frag` recipe and steps, with `GraphTower.graph` initialised from fwd-v2's
  `mol` (EMA weights). The fingerprint MLP, `out` and the heads start fresh, and the learned global
  token is dropped.
- Compared three ways at equal steps: random init (`v3_frag`), LeJEPA masked-atom init (`v3_frag_jepa`,
  11323), forward init. Metric: val sum and `val_hard` at their best EMA, then the eval headline.
- If it leads early and fades (forgetting), one variant at 0.3× tower learning rate. No other sweep.

**Stage 2: multitask training on the shared trunk.** The main experiment.
- Model: one spectrum encoder, one `GraphTower`, three heads:
  - retrieval (contrastive embeddings), as now;
  - cross head, as now;
  - forward head, which is `ForwardModel` without its encoder: fragment pooling, cut and formula
    features, condition encoder, FiLM item head, noise mixture, measurement model.
- Loss: `L_retrieval + L_cross + λ·L_fwd`, where `L_fwd` is the negative per-peak `spec_ll` over owner
  spectra (decoys have none). Set λ once, so the two objectives' gradient norms at the tower match at
  step 1k (measured, logged); a second value at 0.3λ only if the first hurts the inverse metrics.
- Steps: one inverse batch and one forward batch per optimiser step. Two captured graphs share the
  parameters and accumulate gradients, then one Muon/AdamW step.
  - Memory: the inverse step reserves ~7.8 GiB, and a forward batch 3.4 GiB at 400k pairs or 14 GiB at
    1.9M. The browser takes 7–8 GB of the 32, so start at 400k pairs; bench before queuing.
  - The batch ratio is the second knob after λ.
- Starting point: the whole of fwd-v2 (encoder and forward head). The forward model wants ~30 epochs,
  the inverse heads 7, so training the generative head from scratch inside a 7-epoch run would starve it.
- Runs:
  - `joint_mt`: init from fwd-v2 plus `L_fwd` kept on;
  - against `v3_frag_fwdinit`, the same init without `L_fwd`. This isolates whether keeping the
    generative objective matters beyond the initialisation.
- Metrics:
  - inverse validation (val sum, `val_hard`);
  - forward `val_ll` (the head must not degrade below fwd-v2's best);
  - headline, with the forward head's `spec_ll` used as the stage-2 feature in place of fwd-v2's.

**Stage 3: one score inside the model.** Only if stage 2 wins.
- The cross head reads the forward head's per-peak explanation: for each query peak, log P(peak |
  candidate) and the state of its best-explaining fragment. This replaces or augments the hand
  fragment matcher, making the learned MetFrag generative and condition-aware.
- Output: the cross logit plus a learned weight times the length-normalised `spec_ll`, trained
  listwise over the slots with hard decoys. Keep `L_fwd` as an anchor, so discriminative gradients
  cannot destroy the head's calibration.
- Cost risk: the forward head then runs on every (spectrum, slot) pair, 16× the forward work of
  stage 2. Bench first. If it is too slow, run it on the K hardest slots by retrieval score.
- Test time: retrieval over every isomer, then the joint score on the top 500.

**Stage 4 (later, optional): candidate-set head.** A small transformer over a query's top ~50
candidates (joint states and spectral scores, no priors), so it can contrast near-identical isomers
directly. Trained on training spectra with their hard-decoy sets, never on eval-pool queries, which
are the GBM's OOF data. Compared against the GBM's query-relative features.

**Revision (2026-10-03, late): what the first results change.**

What we now know:
- **The forward signal is worth the most of anything tried.** Stage 0a passed far beyond its gate: stage 2
  gains +0.045 headline (90 % interval +0.025 to +0.065), all of it the forward model's (the same stage 2
  without it loses 0.008), and it gains most on C3 (+0.04 in both pools), where retrieval is weakest.
  The ranker uses it query-relatively (`fwd_ll_pct`, `fwd_ll_gap`): what matters is how well the forward
  likelihood orders a query's own isomers.
- **The forward-trained encoder is the best start seen so far.** `v3_frag_fwdinit` at its first
  evaluation (step 1026, EMA): val sum 0.7073 against 0.6887 random and 0.6766 LeJEPA; hard sum 0.6082
  against 0.5639 LeJEPA. Its final value is pending (11388); if the lead fades, the 0.3× tower learning
  rate variant applies, as planned.
- **LeJEPA v1 helped late and a little** (+0.0056 val sum, +0.028 hard isomer) from a pretext that was
  nearly solved (see the diagnosis). v2 (11390–11391) tests the fixed pretext. It is the only signal the
  encoder gets from the 9.1M structures that have no spectra: decoys, near-mass and hard isomers, the
  test candidates' distribution.
- **Forward training is cheap.** fwd-v2 ran 21 epochs (1.9M pairs a step) in 23 minutes, and explained
  intensity plateaus by about epoch 5. A forward retrain from a new encoder init costs under half an hour.
- **Inverse-checkpoint ensembles add nothing in the ranker** (ens2 0.4623, ens3 0.4697 against 0.4705).
  The "beat the ensemble" bar therefore applies to separate forward plus inverse scores, not to inverse
  ensembles.
- **Missing scores must be null**, never NaN (the stage-2 NaN bug cost 0.0011 and could have cost more).
  Any new score, the forward head's included, follows `forward_scores`.

Revised order:
1. **Stage 1 finishes and picks an init** (no new code). Candidates: `v3_frag_fwdinit` (11388) and
   `v3_frag_jepa2` (11391), against `v3_frag` and `v3_frag_jepa`, at equal steps, on val sum and val
   hard at the best EMA. The winner goes through the eval chain (stage 1 and stage 2, paired against
   `ranked_v3_frag_s2`, 0.5164). `v3_hard8_jepa` (11387, held) is pointed at the winner.
2. **Stack the pretraining** (about 1 h of GPU), if `jepa2` beats `jepa` at fine-tuning:
   - `fwd-v3`: fwd-v2's recipe with its encoder initialised from `jepa2`. Gate: `ema_val_ll` better than
     −1.374, or equal sooner;
   - `v3_frag_fwd3init`: the inverse model from fwd-v3's encoder, against `v3_frag_fwdinit`.
   So the encoder learns structure from the unlabelled database, then fragmentation from spectra, then
   discrimination: each stage covers data the next lacks.
3. **Stage 0b, built as a validation metric** (small code; it is needed to monitor stage 2's forward head):
   the forward model scores `IsomerEval`'s pairs (each held-out spectrum against its owner, same-formula
   and hard decoys) by `spec_ll`, reported as `fwd_isomer_mrr` / `fwd_hard_mrr` next to the inverse
   model's. Stage 0c (complementarity) falls out of the same pass: Spearman of per-spectrum reciprocal
   ranks, and the MRR of a rank average.
4. **Stage 2, multitask `joint_mt`** (the main experiment), with these changes to the plan above:
   - Init: the stage-1 winner's forward model whole (encoder and head), inverse heads fresh.
   - One encoder input: forward batches also start the global token from the fingerprint MLP, so the
     shared encoder sees one input distribution (fwd-v2 used a learned vector; fwdinit shows the encoder
     adapts to the change within one epoch).
   - Batches: one inverse batch (256 spectra) and one forward batch of 400k pairs per step, two captured
     graphs accumulating into one optimiser step. Bench step time and memory first: the inverse run
     alone already uses about 16 GB of the 32 (24 GB with the browser).
   - λ: matched gradient norms at the encoder after 1k steps, logged; one second value only if the
     inverse metrics suffer.
   - Runs: `joint_mt` against the same init without `L_fwd` (stage 1's winner).
   - Metrics: inverse val sum and hard; forward `ema_val_ll` (not below its init's); `fwd_hard_mrr`
     (from item 3); then the headline with the joint head's `fwd_ll` as the stage-2 feature, alone and
     next to fwd-v2's.
   - An optional third arm adds μ·L_jepa (v2 pretext) on the structures without spectra, only if
     item 2 shows that JEPA adds on top of forward training.
5. **Stage 3 becomes discriminative forward training** (the step with the most expected leverage,
   since stage 2's gain is the forward score ordering a query's isomers). Besides the per-peak
   likelihood, a listwise loss over `spec_ll` of the owner against its same-formula and hard decoys,
   length-normalised, with `L_fwd` kept as the anchor so the likelihood stays calibrated. It trains
   exactly the quantity the ranker reads (`fwd_ll_pct`, `fwd_ll_gap`). Cost: the forward head on 16
   slots per spectrum, about 16× a forward batch; bench, and if needed train on the K hardest slots
   by retrieval score. Measured by `fwd_hard_mrr`, then the stage-2 headline. The in-model fused score
   (cross logit plus weighted `spec_ll`) follows only if this wins.
6. **Test-time budget.** One shared checkpoint replaces two. Stage 2 already runs the forward head on
   500 candidates per query (86 s on the T4 in rehearsal, 25 min end to end). A discriminatively
   trained head costs the same at test time; the fused score of stage 3 would too, as it runs on the
   same shortlist.

Kill rules: a stage-2 or stage-3 run stops at the first evaluation where both inverse val sum and
`fwd_hard_mrr` are below its no-`L_fwd` control by more than 0.01 (an autocull hook on the EMA metrics).

**Adoption rule for every stage.**
- Paired eval headline with a 90 % CI excluding 0, and no class losing more than its noise band.
- Then the LB calibration's predicted difference.
- A merged model replaces separate ones only if it beats their ensemble in the ranker
  (`ranked_*_s2` with both score sets). If the ensemble of merged and separate models is better still,
  keep both, as the public lineage's engine fusion suggests.

**Stage 2 build (2026-10-04): `joint_mt`, code in `.worktrees/combined`** (`casmi.joint`; design note
`docs/joint_mt_design.md`).
- Model: `JointModel` = the inverse model (`control_inverse()`: graph tower, cross head with fragment
  evidence, as `v3_frag_fwdinit`) plus a `ForwardModel` whose `mol` *is* the inverse `GraphTower` (one
  module). Forward batches carry dense uint8 fingerprints (`BatchShape.fp_dim`), so the forward head's
  global tokens start from the same fingerprint MLP as the inverse task's.
- Init (exact): tower graph and forward head from fwd-v2 (EMA, same splits, architecture asserted); the
  fingerprint MLP's output layer is zeroed with its bias set to fwd-v2's learned global token, so at step 0
  the forward head computes exactly fwd-v2 and the fingerprint's contribution grows from zero.
- Step: one CUDA graph over a composite static buffer (`JointShape`): inverse forward/backward, then
  forward head (`fwd_weight` × summed NLL / mean spectra per batch), then optionally JEPA, then clip,
  NorMuon + AdamW, EMA, teacher update. Between the backward passes the tower gradient is snapshotted,
  so each task's contribution (norm) and the cosines between tasks are logged (`grad/tower_*`,
  `grad/cos_*`). Forward head learning rate × 0.3 (it starts converged). Forward batches 400k pairs.
- JEPA arm (`model.jepa=true`), redesigned after a red team of the first draft: a fixed target (EMA
  teacher of the tower, momentum horizon 0.25 epoch, eval mode, sees the fingerprint), student on the v2
  context view with a learned global input `no_fp` (the fingerprint would reveal hidden atoms, and the
  fingerprint MLP then gets no gradient from the view), targets the teacher's last 3 residual streams
  standardised per dimension and averaged (data2vec 2), on 1024 structures per step from the pretraining
  pool minus every decoy owned by a held-out structure (`jepa_pool`). This replaces LeJEPA's trained,
  shared target, whose diagnosis was that the encoder makes the prediction trivial.
- Evaluation every epoch (raw and EMA): inverse `IsomerEval`; forward `val_ll`; the forward head on
  IsomerEval's own candidates (`fwd_<set>_mrr`) and the rank average of the two scores (`rankavg_<set>_mrr`,
  as stage 2 reads them). Per-spectrum reciprocal ranks of every score are saved per evaluation
  (`val_rr/`) for paired comparisons. `best.pt` by `val_mrr` (the control's selection), `best_joint.pt` by
  `rankavg_val_hard_mrr`. Joint checkpoints load in `casmi.forward.score` and `casmi.inverse.score`.
- Runs (planned): the matched control `fwd_weight=0` (forward head frozen, same init, same code path:
  isolates the forward objective from the initialisation; its forward metrics show how far the inverse
  task alone drags the shared encoder from fwd-v2), `joint_mt`, and `joint_mt_jepa`. λ from the bench's
  tower-gradient norms. Each then through the eval chain (stage 1 and stage 2 with the joint model's own
  `fwd_ll`) against `ranked_v3_frag_s2` (0.5164) and against stage 2 on fwdinit + fwd-v2.
- Review fixes before any run: the teacher had been deep-copied in training mode (dropout 0.1 in every
  target); the JEPA pool now drops held-out-owned decoys by key (44,922 had survived under another
  table's row); host-built index tensors in `context_view`/`embed_sum` broke capture; inductor laid the
  teacher's no-grad attention bias out heads-last, which SDPA rejects (the bias is now a heads-first
  batched matmul, same values, shared with the forward and inverse models).
- Tests: 74/74 GPU tests (11431) including the captured joint step equal to eager, bitwise, with and
  without JEPA.
- Bench (11429, 11432; JEPA on):
  - init: forward `val_ll` −1.37274 against fwd-v2's −1.37259 on the same batches (bf16), so the head
    starts as fwd-v2; `fwd_val_mrr` 0.735, `fwd_val_hard_mrr` 0.652. One full evaluation: 59 s.
  - training: 4.02 steps/s (the inverse step alone: 5.3), loader wait 0 %, peak
    13.5 GiB. 7 epochs ≈ 30 min plus 16 evaluations ≈ 16 min.
  - tower gradient per task at step 1k (fwd_weight 1): inverse 4.47, forward 0.395, JEPA 1.72 (1.94 at
    1.5k); cosines −0.1 to 0.03 throughout (nearly orthogonal: little conflict). The global norm (7–27)
    is always above the clip of 1.0; NorMuon/AdamW are nearly invariant to that uniform rescale.
  - forward training NLL drifts up at fwd_weight 1 (0.804 at step 100, 0.849 at 1.5k): the inverse
    task pulls the shared tower from the forward head's optimum. Hence the plan's matched norms:
    λ = 4.47 / 0.395 ≈ 11, run at **fwd_weight 10**; JEPA kept at μ = 1 (about half the inverse norm).
- Throughput fix (2026-10-04, after 11433 started): the joint loop kept its 14 training workers alive
  through each evaluation, which forks three more 14-worker pools (inverse validation, forward
  validation, forward isomer scoring) twice (raw, EMA). The job's cgroup peaked at 52 GB (15 GB shared
  memory), the machine swapped (`vm.swappiness` 150), and after each evaluation the workers paged back
  in: 5.28 → 2.18 steps/s with the GPU idle in stretches. The loop now uses one loader per evaluation
  period (as `casmi.inverse.train`), so training workers exit before evaluating. The control (11433)
  ran on the old loop: slower, same results.
- Runs queued: 11433 control (`fwd_weight=0`, no JEPA), 11434 `joint_mt` (λ 10), 11435 `joint_mt_jepa`
  (λ 10, μ 1), `runs/joint/{control,mt,mt_jepa}`. Second λ (3) only if `joint_mt`'s inverse metrics
  fall below the control's.
- Evaluation cost (2026-10-04, from 11433/11448's logs): each evaluation boundary takes about 150 s
  against about 205 s of training per period. Raw and EMA are evaluated at 59 s each, plus the
  checkpoints and the loader respawn. In all nine inverse and joint runs with both (v3_*, control),
  EMA led raw at every evaluation by 0.01-0.03 `val_sum_mrr`, except the last, where the annealed raw
  weights were within ±0.004. No raw checkpoint was ever selected by a meaningful margin. The loop now
  evaluates EMA every period and raw only after the last step. The autocull hook reads the `ema_*`
  metrics. This saves about 6 min per 7-epoch run. It applies from 11434 on; the control ran with
  both.
- Control (11433 → 11448, done): best `val_mrr` 0.7762 (EMA, step 5130), the same as v3_frag_fwdinit's
  run. With the forward head frozen, the inverse task drags the shared tower away from fwd-v2: the head's
  `fwd_val_hard_mrr` falls from 0.652 at init to 0.233 at step 2052 and 0.168 at the end
  (`rankavg_val_hard_mrr` 0.537 → 0.354).
- `joint_mt` (11434, λ 10), EMA at steps 1026 / 2052, with the control's in brackets: `val_mrr` 0.708 /
  0.744 (0.710 / 0.743), `val_hard_sum_mrr` 0.603 / 0.649 (0.609 / 0.647); `fwd_val_hard_mrr` 0.653 /
  0.651 (fwd-v2 at init 0.652); `rankavg_val_hard_mrr` 0.650 / 0.677 (0.537 / 0.403). The forward
  objective costs the inverse task nothing and holds the head at fwd-v2's level, but has not improved
  it yet. 4.4 steps/s.
- Machine memory (2026-10-04): with 9-20 GB free, kswapd scanned 30k-250k pages/s and swapped up to
  280 MB/s to zram. Memory PSI was "full" about 21 % of the time, the training cgroup took 8k major
  faults/s, and THP faults fell back 70-650/s (once about 1,100/s). There are no free order-9/10
  blocks, and 80-90 % of compaction attempts fail; the trainer's own cgroup did direct reclaim, i.e. it
  requested higher-order pages itself. Our share: the trainer held 154 shared `/dev/zero` mappings of
  64/128 MB (10.6 GB mapped, 4 GB resident, none swapped). These are the caching host allocator's
  pinned blocks: every `pin_memory=True` loader pins up to workers x prefetch batches (training 28,
  forward isomer scoring 56, plus the validation loaders), never released and not shared across
  sizes. Pinned pages cannot be migrated, so compaction fails around them and the kernel reclaims
  everything else. Fix (ours, not a system setting): no loader pins. `StaticBatch.load` copies
  pageable shared memory through the driver's own bounce buffers on its copy stream, still
  overlapping the previous step. Applied from 11434 on (GPU tests 11455). Verify with its steps/s and
  the counter log `/var/tmp/casmi_mm/log.txt` (sampled every 10 s from 12:08; the control ran with
  pinning).
  Result: in the gap between the control and joint-mt (no trainer running), kswapd, direct reclaim and
  swap-out were exactly 0, so the reclaim was ours. joint-mt (unpinned) holds 7 pinned mappings
  (20 MB) where the control held 154 (10.6 GB). In steady training kswapd fell from 30k-250k to about
  1k pages/s, swap-out from 9k-70k pages/s to about 0, THP fallbacks to 0 (THP faults now succeed),
  and memory PSI "full" from about 21 % to about 1 %. Bursts remain at evaluations, when the
  evaluation loaders fork (free memory dips to about 9 GB). One evaluation (EMA) now takes 33 s:
  inverse 9.3 s, forward validation 1.7 s, forward isomer scoring 22.1 s (5.4 s of it waiting on
  its loader). joint-mt trains at 4.45 steps/s.
- `joint_mt` final (11434, 7182 steps): <a id="record-shared-mt"></a>
  - Best `val_mrr` 0.7830 (EMA, step 5130) against the control's 0.7762.
  - At the end (EMA): `val_hard_sum_mrr` 0.695 and `fwd_val_hard_mrr` 0.657 (fwd-v2 0.652);
    `rankavg_val_hard_mrr` 0.704, against the separate pair's 0.699; `ema_fwd_val_ll` −1.368
    (fwd-v2 −1.374).
  - Train/validation gap (corrected after a CPU audit): training NLL 0.69 against 1.37 on validation is
    not memorisation. fwd-v2 alone had 0.557 against 1.38. On one training batch in eval mode, the
    joint final weights score 0.664 against the init's 0.572, so joint training fits the training data
    less, not more. The logged training NLL is also inflated by the tower's dropout 0.1, which the
    forward path inherits from the inverse config (fwd-v2 trained with none). Train-mode NLL at step
    100 is 0.796, eval mode 0.56–0.57.
  - Modest on validation. The eval chain (11449–11454) decides.
  - The forward task does help retrieval (paired bootstrap per spectrum on `val_rr`, joint_mt minus
    the control, EMA, 90 % intervals). From step 5130 on, joint_mt is ahead on every inverse set:
    `val` +0.007 [+0.001, +0.013] / +0.011 [+0.005, +0.017] / +0.005 [−0.001, +0.011] at steps 5130 /
    6156 / 7182; `val_hard` +0.007 / +0.008 / +0.008 (lower ends 0.000 to +0.001); `val_mixed`
    +0.007 / +0.012 / +0.006. So keep `L_fwd`. The open problem is that the forward head itself does
    not improve.
  - Stage 1 (11465): headline 0.4673 (90 % CI 0.441–0.497); 0.5187 / 0.5702 at obscurity 0.5 / 0.
    The matching `v3_frag` stage 1 (`ranked_v3_frag_hn_nosid`) is 0.4705, so −0.003. Stage 2 (11466–11469) decides
    against v3frag_s2's 0.5164.
  - Stage 2 (11468): headline 0.4937 (90 % CI 0.466–0.522), against v3frag_s2's 0.5164: −0.023. Stage 2
    adds +0.026 over its stage 1, against +0.046 for v3_frag with fwd-v2. So the joint forward head (from
    `best_joint.pt`) is a weaker stage-2 feature than the standalone fwd-v2. Not submitted. Paired against
    v3frag_s2 (11469): −0.023 [−0.039, −0.008], and still −0.013 [−0.028, +0.001] with C3 truths capped at
    a nearest-relative similarity of 0.6.
  - Process note: the first noclip eval chain (11485–11490) and the first fwd-v2-on-joint-shortlist chain
    (11491–11493) were submitted without `--env PYTHONPATH=<tree>/src`, so they imported the main
    checkout's code (inverse scoring failed on the joint checkpoint). Resubmitted as 11496–11504.
  - Why stage 2 gains less (2026-10-04, offline, shortlist rows of queries whose truth is shortlisted;
    unweighted MRR within the shortlist; joint = `inv_joint_mt` + `fwd_joint_mt`, split = `inv_v3_frag`
    + `fwd_v2`; shortlists differ, so indicative only):

    | | inverse | forward | best z-blend | oracle max | Spearman inv–fwd | P(fwd top 1 \| inverse misses) |
    |---|---|---|---|---|---|---|
    | joint | 0.382 | 0.384 | 0.450 | 0.481 | 0.610 | 0.132 |
    | split | 0.357 | 0.396 | 0.459 | 0.487 | 0.567 | 0.170 |

    The joint inverse is better (+0.025) but the joint forward head is worse (−0.012), and the heads agree
    more, so forward rescues fewer of inverse's misses. The blend's gain over the best single head is
    similar (+0.068 against +0.063). So the deficit is the forward head plus a modest rise in correlated
    errors, not correlation alone. 11491–11493 (fwd-v2 on the joint shortlist) separates the two.
    - Data defect found on the way: `fwd_v2.parquet` has 380 NaN `fwd_ll`, `fwd_joint_mt` 336 nulls.
      LightGBM treats both as missing, but per-query statistics computed with NaN break (a NaN makes the
      query's mean and std NaN).
- `joint_mt_jepa` final (11435, λ 10, μ 1): best `val_mrr` 0.7747 (joint_mt 0.7830). At the end:
  `val_hard_sum_mrr` 0.695 (0.695), `fwd_val_hard_mrr` 0.656 (0.657), `rankavg_val_hard_mrr` 0.695
  (0.704). The best-`val_mrr` gap is mostly selection: joint_mt peaked at 5130 and fell back.
- JEPA diagnosis (2026-10-04, paired bootstrap over the 2981 validation spectra in `val_rr/`, JEPA minus
  joint_mt, EMA):

  | step | inverse hard | forward hard | rank average hard |
  |---|---|---|---|
  | 3078 | +0.0056 ± 0.0036 (p_better 0.94) | −0.0003 | −0.0050 (0.06) |
  | 5130 | −0.0098 ± 0.0040 (0.00) | +0.0005 | −0.0088 (0.01) |
  | 7182 | −0.0002 ± 0.0040 (0.49) | −0.0017 ± 0.0029 (0.29) | −0.0090 ± 0.0034 (0.00) |

  - At the end each head is tied with joint_mt. The loss is only in their rank average. That happens
    even though the per-spectrum correlation of the heads' reciprocal ranks is lower with JEPA (0.53
    against 0.55). Unverified hypothesis: the two heads confuse the same decoys more often (candidate-level
    agreement). Testing it needs per-candidate scores, which `val_rr` does not keep.
  - Stage 2 reads the heads as separate LightGBM features, not as their rank average. So the rank
    average is not the arbiter, and the cancelled chain is requeued (11457–11462, plus 11463 against
    `ranked_joint_mt_s2`).
  - Not the cause: clipping. `train/grad_norm` is about 23 on every step in both runs (fwd_head about 23),
    so the 1.0 clip is a constant rescale. That is harmless under the normalised optimisers, but it also
    means the clip never acts as outlier protection, in any joint run. JEPA adds under 1 to that norm.
  - Likely causes:
    1. The pretext saturates by step 4000. `jepa_loss` falls from 0.59 to 0.40 and then rises slightly
       (`jepa_mols` 0.316 to 0.350). Meanwhile the tower gradient from JEPA falls from about 1.0 to 0.27.
    2. The teacher is an EMA of a tower that inverse and forward keep reshaping, so the targets drift.
    3. JEPA's tower gradient is orthogonal to both tasks (cosines −0.01 to +0.02). Under a normalised
       update it takes a share of each step without helping either task.
    4. The tower starts from fwd-v2's encoder, which as an init already beat masked-atom pretraining by
       a wide margin, so the local chemistry this pretext teaches is largely there already.
    5. The early lead at 3078 fits JEPA helping while the tower is still adapting, then interfering.
  - Root cause (found after the list above; it subsumes 1, 2 and 4): **the masked view hid labels, not
    structure.**
    - Pair codes are hop distance × 6 + bond type, and `context_view` only zeroed the bond-type part.
      So the context saw every hop distance, the masked atoms' included: the region's exact topology,
      ring sizes and degrees. The pretraining docstring even says so ("the masked atoms' positions
      among them").
    - The "40 % masked" task was therefore labelling a known graph, which is local valence chemistry.
    - This also explains LeJEPA v1/v2's prediction error of 0.0006. The diagnosis then blamed the
      shared, trained target and added an EMA teacher; that addressed the wrong cause and moved away
      from LeJEPA.
  - Redesign (worktree, 2026-10-04): masked-region LeJEPA (`JointModel.jepa_loss`; in
    `casmi.inverse.pretrain`: `substituent_regions`, `context_pairs`, `region_pairs`). Revised after a
    red team of the first draft.
    - The first draft predicted the whole molecule's region-mean and global-token projections from a
      30 % connected region. The red team found three problems:
      1. That target can be fit from the scaffold alone while SIGReg is met by the scaffolds' spread
         (the visible context was unique for 3,999 of 3,999 molecules), so it pushes region identity
         out of the target.
      2. Predicting the fingerprint-fed global token from a partial view pulls the retrieval embedding
         towards invariance to the region.
      3. Ring features (ring count and size) on the visible atoms leak the masked arc when a region
         cuts a ring, which 73 % of regions did.
    - No teacher and gradients through both views. SIGReg (λ 0.02, N ≈ 1024) is the only guard against
      collapse. The tower runs these views without dropout, and neither view reads the fingerprint.
    - Region: one substituent per molecule, the smaller side of a bond in no ring, of 3 atoms
      (`region_min_atoms`) to 40 % of the atoms (`region_max_frac`). It cuts no ring, so no ring
      feature reveals it, and it is the scale at which close relatives differ.
    - Region sizes, fixed after review: a bond drawn uniformly made 52 % of regions a single atom (OH,
      CH3, =O; 63 % had 3 or fewer, mean 3.6). Such a target is fixed by its own atom features, so it
      is one of about ten classes that SIGReg cannot spread. The size is now drawn uniformly among the
      sizes the molecule offers, then a bond of that size. On 5,000 cached structures: 94 % get a
      region (99.9 % before), mean 6.7 atoms (median 6), none of 1 atom, 18 % of 3, about 25 % of the
      molecule. A test checks the drawn sizes against a brute-force enumeration of bridges.
    - Context view: region features, bond types and shape hidden, and the attachment atom's
      bond-revealing features too. A region atom is bonded (type hidden) to the attachment and
      unreachable from everything else. Distances between the other atoms come from the graph without
      the region, which for a pendant substituent equals the full graph. Tests check this against a BFS.
    - Region view: the region alone, with its own subgraph's distances and bonds; every other atom is
      kept out of attention. Its global token is the target.
    - Loss: a predictor maps the context's mean over the region's tokens to the projection of the
      region's global token. SIGReg acts on those projections, so their spread can only come from the
      regions' content.
    - Diagnostics: `jepa_r2`, `jepa_region_share` (molecules with a region) and `jepa_region_atoms`.
    - The standalone pretraining (`casmi.inverse.pretrain.TowerJEPA`) still has the old view, with
      every hop distance visible. It is retired from the plan, not fixed.
  - Status: the old arm underperformed as configured; its stage 2 (11457–11462, 11470) still decides
    whether the rank-average loss matters. The redesign with the size fix passed the GPU tests
    (11473), and `joint_lejepa2` (11476) runs after the bench (11474), next to `joint_mt_noclip` (11475).
  - `joint_lejepa2` early diagnostics (11476, to step 1600):
    - The task is learnable and not given away: `jepa_r2` is 0.06 / 0.27 / 0.40 / 0.50 at steps 300 / 700 /
      1100 / 1600, still rising (the leaky view reached a prediction error of 0.0006).
    - `jepa_sig` falls from 398 (collapsed projector at init) to 10.4 by step 700, then rises to 11.7 while
      `jepa_r2` rises. Prediction is gaining partly by making the targets less isotropic. One suspect: the
      context knows the region's size and attachment atom, so a size-driven direction in the target is
      cheap to predict. Untested: regress the targets on size and attachment features.
    - On the tower at step 1000, JEPA's gradient norm is 12.7 against 3.6 (inverse) and 3.4 (forward),
      with cosines −0.001 and 0.000. Train `inv_loss` is 0.3–0.6 % above noclip at matched steps. Eval at
      1026 ties noclip (`val_mrr` 0.7089 vs 0.7086; hard 0.6021 vs 0.6039).
    - Cost: 3.7 against 4.5 steps/s (−18 %), so the equal-step comparison is generous to JEPA.
    - Cancelled at step ~3100 (user call: falling behind). EMA eval against `joint_mt_noclip` at matched steps:
      `val_mrr` 0.7477 / 0.7601 vs 0.7484 / 0.7659 at 2052 / 3078; `val_hard_mrr` 0.6460 / 0.6605 vs
      0.6479 / 0.6728 (−0.012 at 3078); `fwd_val_hard_mrr` 0.6474 vs 0.6467; `combgrid_val_hard_mrr` 0.7101
      vs 0.7177. The inverse head pays, the forward head is untouched, and the gap widens.
    - JEPA's tower gradient fell from 12.7 (step 1000) to 2.0 / 2.3 (2000 / 3000), level with the inverse
      head's (2.9 / 2.0), so the harm is not early gradient dominance alone. `jepa_r2` reached 0.64 and
      `jepa_sig` stayed at 12 (above its 10.4 low): the target keeps trading isotropy for predictability.
    - Decision: masked-region LeJEPA at weight 1 is rejected as configured. Remaining JEPA directions,
      untested: lower weight (about 0.25), a linear predictor, regressing size out of the target, and a
      non-masking, edit-conditioned (LeWM-style) objective.

**Gradient clipping removed; the joint gradient norm explained (2026-10-04, CPU audit of 11433–11435).**
- `train/grad_norm` is about 23 on every step of joint_mt and mt_jepa, against the clip of 1.0. The
  control's norm falls from 20.7 to 2.0 by epoch and stays above the clip too. So the clip was a
  constant rescale, never outlier protection.
- NorMuon (every hidden Linear) and AdamW are both invariant to a global rescale, so it did nothing
  except reweight steps by about ±15 %.
- modded-nanogpt (`train_gpt.py`, `train_gpt_medium.py`, `track_1_short`) does not clip either.
  Removed from all four trainers (inverse, LeJEPA pretraining, forward, joint); the norm is still
  logged (`casmi.training.grad_norm`). Later joint runs therefore compare against `joint_mt_noclip`,
  not joint_mt.
- `joint_mt_noclip` final (11475): best `val_mrr` 0.7865 (EMA, step 5130 of 7182; joint_mt 0.7830 at the
  same step). `best_joint` (`rankavg_val_hard_mrr`) 0.7055 at 7182, raw weights (joint_mt 0.7038). The
  inverse peaks two epochs before the end of the anneal, as in joint_mt, while the forward head
  (`fwd_val_hard_mrr` 0.645 at 5130, 0.657 at the end) is still improving. Unpaired, single seed: the
  gains are within noise until stage 2. Eval chain 11485–11490 (stage 2 against `ranked_joint_mt_s2`).
- Not a bug: the normalisation is right (`fwd_weight` × summed peak-weighted NLL / 650.8 spectra) and
  the soft cap is far from saturation (`logit_absmax` 18.5–20.4 of 30).
- Most of the norm is the forward head's `film.weight`: 62–75 % of the squared norm, rank 1 (93 % in
  the top singular value) and coherent across batches. Next is `item_hidden.1.weight` at 16–30 %.
- Mechanism: 89 % of the condition vectors' energy is a shared mean of norm 17.2, and
  ‖grad film.W‖ ≈ ‖grad film.b‖ × 17. fwd-v2 alone showed the same.
  - Correction (CPU check on 20k real spectra, fwd-v2): the mean is not the LayerNorm's bias, whose
    norm is 0.65. `ConditionEncoder.out` ends in a LayerNorm (output norm about √256 = 16), and most
    spectra share their conditions, so the encoder maps nearly every spectrum to the same vector
    (output norm 17.6, its mean 16.3). Dropping the bias would change nothing.
  - Consequence: under NorMuon the updates to `film.W` along that direction act as bias updates at the
    matrix scale. FiLM's scale term is saturated: the pre-tanh gamma has RMS 1.70, 67 % of entries
    have |gamma| > 1.5 (tanh slope about 0.1), and gamma varies across spectra by only about 0.24. The
    condition, collision energy included, acts almost only through the additive beta (spread 0.80).
  - Fix, implemented and untested (worktree `speed`): `ForwardConfig.film_centre`. FiLM and the
    noise gate read the condition less its mean over the training spectra, and their biases absorb
    the shift (`ForwardModel.centre_condition`; a test checks that the function is unchanged). It is
    an arm against `joint_mt_noclip`, not part of the baseline, since the head starts saturated from
    fwd-v2 and only its later updates change.
- The forward training NLL "wave" is the LR schedule: 0.747 + 0.080 lr_scale − 0.062 t/T explains
  R² 0.89. The rest is batch noise (per-batch sd about 0.13). There is no epoch or data-order
  period, and mt and mt_jepa match to ±0.001.

**Stage 3 build (2026-10-04): the listwise ranking task, `joint_rank`** (`casmi.joint.rank`, worktree).
- Why: joint_mt's forward head stays at fwd-v2's level (`fwd_val_hard_mrr` 0.651-0.653 through step
  6156) and `ema_fwd_val_ll` does not improve either. The joint run gives the head no new information:
  the same spectra as fwd-v2, the same maximum-likelihood objective on true pairs only, and an encoder
  init that already transferred fwd-v2's benefit. Its loss never sees a wrong structure, and the two
  heads meet only post hoc (rank average, LightGBM). The tower gradient cosine is 0.01-0.05 (unrelated
  tasks). The loss budget above puts 0.28 of the headline in the order within the shortlist (truth at
  ranks 2-25: 0.196), which is what a discriminative objective trains.
- Task: per step, 48 training structures (shuffled per epoch; those with a training spectrum in both
  tasks), each with one sampled spectrum, its truth and 11 of its 16 fixed hard isomers (sampled per
  step), scored by both heads. The decoys exclude held-out keys (`MoleculeData.hard_rows`) and every
  held-out structure's competitors (`competitor_keys`, the `jepa_pool` rule). A review found that
  without this rule, 44 % of the validation hard candidates would also be training negatives. The head
  could then score well on `val_hard` by learning "only ever seen as wrong", which does not transfer.
  - `L_rank_fwd`: cross-entropy of the truth under tau * `spec_ll`. The forward head is trained on
    exactly the quantity stage 2 reads (how its likelihood orders a query's isomers). `L_fwd` stays as
    the anchor that keeps it a calibrated likelihood.
  - `L_rank_comb`: cross-entropy under a * s_inv + b * `spec_ll`, where s_inv is retrieval plus the
    cross head (as `val_sum_mrr`). It is one score over both heads, so each head's gradient is shaped by
    the other's remaining errors. The combined score has its own temperature a, so the loss cannot
    sharpen by inflating the inverse model's scale.
  - tau, a and b are learned (log scale, init 1, 10x learning rate, clamped at 100 like the inverse
    scale). Weights 1 and 1 to start; the bench sets them by tower gradient norms, as λ was.
  - Truths and decoys are featurised together in one forward store (`data/molstore/rank_hard16`), so the
    loss cannot key on store differences. On the inverse side, truths and decoys come from different
    fingerprint tables, as in inverse training.
- Validation:
  - `comb_val_*_mrr`: inverse + (b/a) * `fwd_ll` on IsomerEval's candidates, at the learned weight.
  - `combgrid_val_*_mrr`: the best weight on a grid, chosen on validation itself, so slightly
    optimistic. The learned weight is fitted on training pairs that the forward head has memorised:
    joint_mt's training NLL is 0.69 per spectrum against 1.37 on validation.
  - Both sit next to `fwd_val_*` and `rankavg_val_*`.
  - Then the eval chain, with the joint head's `fwd_ll` as the stage-2 feature.
- Confound: the combined loss also trains the inverse model on hard negatives, which `v3_hard8` alone
  moved +0.012 on the headline (p 0.87). If `joint_rank` wins, an arm with only `L_rank_fwd` separates
  the two.
- Against: `joint_mt` (same init, λ 10, same steps). Success: `fwd_val_hard_mrr` clearly above 0.653
  (fwd-v2), the inverse metrics not below joint_mt's by more than noise, then the stage-2 headline paired
  against joint_mt's chain.
- Known limit: the hard table's isomers are weak competitors (median Tanimoto 0.288 against 0.39/0.49
  for eval confusers; `--scan 1024`). If the task works, the next step is model-mined negatives: the
  database isomers the current inverse model ranks above each training truth, which is the stage-1
  shortlist's distribution.


**Stage 3 revision (2026-10-04): `joint-rank-comb`, the built-in combined scorer** (worktree `rankfold`,
design `docs/combined_scorer.md` there). mlq 11514 (featurise decoys, CPU: 262,628 structures, 21.7 decoys
each, 27 % of other formulas, 4.23M molecules) → 11516 (GPU tests) → 11517.
- A subagent red team of the stage 3 build, verified on CPU:
  - The "memorisation" argument (train-group `rank_fwd_mrr` 0.918 against `fwd_val_hard_mrr` 0.652)
    compared protocols. Under the rank protocol (truth plus 16/24/32 hard isomers only), validation
    forward MRR is 0.782/0.816/0.840 at step 1026, and inverse 0.843-0.896 at step 7182. The real gap
    is about 0.05-0.13. A held-out "rank fold" plus a forward retrain was designed, then dropped for
    this reason.
  - Rank groups were single-formula, while eval candidate sets span a median of 30 formulas.
  - 65 % of groups were enveda-180-only structures, the easiest ones.
  - The forward noise gate reads the candidate's global state only: a structure-only path into any
    readout of the odds against noise.
  - No stereo or featurisation leak; mol_id ↔ key is 1:1.
- Changes:
  - Each owner's fixed decoys are up to 16 hard isomers plus up to 6 near-mass structures of other
    formulas (`rank_foreign_per_mol`). The held-out competitor rule applies to both.
  - Enveda-180-only owners enter at `rank_e180_share` 0.3 of the rate.
  - A discriminative forward readout, `disc` (`ForwardConfig.disc`): a per-peak MLP over the item
    density against uniform (gate-free) and candidate-free peak descriptors (m/z over precursor,
    neutral loss, relative intensity, 13C-isotope flag). Its output layer is zero-initialised, so the
    score starts as `spec_ll`. The rank losses use `spec_score` = `spec_ll` + `disc`.
  - Stage 2 gets a `fwd_score` feature beside `fwd_ll`.
  - New controls: `rank_shuf_mrr`, `rank_gate_mrr` (chance about 0.26 for both), `rank_ll_sd`,
    `rank_disc_sd`, and the validation set `val_rank` (truth plus hard and near-mass decoys: the rank
    protocol).
  - The rank store is gone: the shared `mol_cache` holds truths and decoys.
- Second review (subagent, before the run), acted on:
  - The rank losses could still train the structure-only gate through `spec_ll`. `spec_score` now has
    `spec_ll` + `disc`'s value with the gate's shares as constants; the readout's density is computed
    before the gate is applied, so its gradient into the gate is exactly 0 (it was ~1e-8 from rounding).
  - The control has no `comb_*`, and `fwd_*`/`rankavg_*`/`combgrid_*` read `spec_ll` in both runs. Added
    `combgridscore_<set>_*` (grid blend over `spec_score`) as the counterpart of `combgrid_*`.
  - `val_rank` is not the training protocol: about 40 candidates per spectrum against 12, and 9.8 % of
    structures have near-mass decoys only. Read it as a trend.
  - Not closed: the item softmax can sink mass onto items that match no peak, a structure-only lever on
    the density. Check offline with the forward score against another group's spectrum.
  - Clean: leakage (competitor rule on both sources), FOREIGN vs HARD featurisation (0 of 800
    fingerprint mismatches; stereo ignored by features), -inf gradients.
  - Process: the featurise job (CPU) held the GPU lease for about 10 minutes, and swapped 13 GB while
    loading. CPU-only preparation should run outside the GPU queue in future.
- Recipe: noclip's (`fwd_weight` 10, no JEPA, fwd-v2 init) plus rank weights 1/1 and `disc`, with
  `best_joint` on `comb_val_hard_mrr`. Library dropout is off, so the rank task is the only change.
- Against `joint_mt_noclip` (11475; EMA `val_mrr` 0.7086/0.7484/0.7659/0.7798/0.7865 at steps
  1026-5130, `fwd_val_hard_mrr` 0.645-0.655, `combgrid_val_hard_mrr` 0.690/0.705/0.718/0.731/0.735). Kill at the first evaluation after step 2052 where
  `fwd_val_hard_mrr` < 0.64, or where `val_mrr` trails noclip at the matched step by more than 0.01.
- Interim (11517, EMA, against noclip at the matched step):

  | step | `val_mrr` | `fwd_val_hard_mrr` | `combgrid_val_hard_mrr` | `comb_val_hard_mrr` (learned w) | `rankavg_val_hard_mrr` |
  |---|---|---|---|---|---|
  | 1026 | 0.7026 (0.7086) | 0.6536 (0.6496) | 0.6989 (0.6896) | 0.6843 | 0.6559 (0.6502) |
  | 2052 | 0.7423 (0.7484) | 0.6600 (0.6502) | 0.7093 (0.7047) | 0.7094 | 0.6762 (0.6723) |

  - The forward head's validation MRR rises (+0.010 at 2052; noclip and joint_mt stayed at 0.645-0.655).
    Whether that is spectrum evidence is open (see the analysis below).
    The inverse trails by 0.006, inside the kill margin. `fwd_val_ll` is worse (-1.429 against -1.408):
    the ranking trades likelihood for order, as expected.
  - The readout adds nothing yet (`fwdscore` ≈ `fwd`, `combgridscore` ≈ `combgrid`; `rank_disc_sd` 0.15
    against `rank_ll_sd` 1.63). The learned blend weight b/a ≈ 6.5 matches the grid's 8.
  - Controls at chance: `rank_shuf_mrr` 0.258, `rank_gate_mrr` 0.238. Train `rank_fwd_mrr` 0.90 against
    `fwd_val_rank_mrr` 0.744 (not the same candidate sets; see above). 3.1 steps/s.
- Later evaluations (EMA; noclip in brackets):

  | step | `val_mrr` | `fwd_val_hard_mrr` | `fwdscore_val_hard_mrr` | `combgrid_val_hard_mrr` | `combgridscore_val_hard_mrr` | `comb_val_hard_mrr` | `rankavg_val_hard_mrr` |
  |---|---|---|---|---|---|---|---|
  | 3078 | 0.7616 (0.7659) | 0.6649 (0.6467) | 0.6772 | 0.7252 (0.7177) | 0.7319 | 0.7259 | 0.6911 (0.6821) |
  | 4104 | 0.7655 (0.7798) | 0.6749 (0.6533) | 0.6893 | 0.7328 (0.7314) | 0.7390 | 0.7375 | 0.7002 (0.6960) |

  - The readout now carries signal: `rank_disc_sd` 0.68 against `rank_ll_sd` 1.68, and the forward
    score alone is +0.036 over noclip's likelihood on hard isomers. Controls stay at chance (shuf 0.267,
    gate 0.255).
  - The inverse trails by 0.014 at 4104 (train `inv_loss` 0.704 against 0.655 at step 4000): the kill
    rule's second condition fired. Overridden: every blended metric is ahead and about 20 minutes remain, so
    stage 2 decides the trade-off. A decoupled arm isolates the forward head: rank_comb's forward on
    noclip's shortlist with noclip's inverse, stage 2 paired against noclip's chain (11536-11538).
- Final (11517, 7182 steps, about 50 min):

  | step | `val_mrr` | `fwd_val_hard_mrr` | `fwdscore_val_hard_mrr` | `combgrid_val_hard_mrr` | `combgridscore_val_hard_mrr` | `comb_val_hard_mrr` | `rankavg_val_hard_mrr` |
  |---|---|---|---|---|---|---|---|
  | 5130 | 0.7662 (0.7865) | 0.6865 (0.6449) | 0.7028 | 0.7403 (0.7348) | 0.7491 | 0.7450 | 0.7120 (0.6981) |
  | 6156 | 0.7667 (0.7841) | 0.6938 (0.6521) | 0.7059 | 0.7414 (0.7371) | 0.7473 | 0.7422 | 0.7138 (0.6998) |
  | 7182 | 0.7632 (0.7815) | 0.6941 (0.6553) | 0.7066 | 0.7410 (0.7418) | 0.7465 | 0.7392 | 0.7125 (0.7014) |

  - Best `val_mrr` 0.7667 against 0.7865 (−0.020): the rank task costs the inverse. The forward head
    gains +0.039 (likelihood) and +0.051 (with the readout) on hard isomers, the first real movement of
    the forward head in any joint run. The best blend, `combgridscore_val_hard_mrr` 0.7491, against noclip's
    best `combgrid` 0.7418 (+0.007). `best_joint` at 5130 (`comb_val_hard_mrr` 0.7450).
  - The learned blend weight trails the grid's late (0.739 against 0.747 at the end).
  - Next if stage 2 confirms the forward gain but not the full chain: keep the inverse out of the rank
    losses' gradient (or a lower `rank_comb_weight`), since the inverse loss is the cost.
- Stage 1 (11530, inverse from `best.pt`): headline at obscurity 1 0.4564 against noclip's 0.4752 (11500),
  −0.019 (unpaired read of the two logs; the paired test comes with stage 2). The inverse cost carries
  through to retrieval. Stage 2 and the decoupled arm decide whether the forward gain pays for it.
- Decoupled arm (11536-11538): noclip's shortlist and inverse, rank_comb's forward head (`fwd_ll` and
  `fwd_score`), stage 2 paired against noclip's own chain (`ranked_mt_noclip_s2`, 0.4910):
  - headline 0.4961, +0.005 (90 % CI −0.014..+0.024, p_better 0.68). Within noise.
  - Stage 2 leans on the new features (`fwd_score_pct` and `fwd_score_gap` top the gain table), yet the
    headline barely moves. Validation's +0.04 forward MRR on hard isomers mostly does not reach the
    headline. Candidate reasons, not separated:
    - the shortlist mixes formulas and stage 2 already has features that order isomers;
    - the forward gain churns (it loses where noclip ranked first);
    - the headline's errors are mostly C3 (recall-limited, truths absent or far from training).
  - Both arms are below `v3frag_s2` (0.5164, unpaired), so noclip's chain is the weaker reference.
- Full chain (11529-11535; rank_comb's own inverse, shortlist and forward), stage 2 headline 0.4982:
  - against noclip's chain (0.4910): +0.007 (90 % CI −0.016..+0.030, p_better 0.71). Within noise;
    stage 2 recovers stage 1's −0.019 inverse cost.
  - against the `v3frag_s2` rerun (0.5164): −0.018 (CI −0.035..−0.002, p_better 0.03). Behind.
  - Reading: the rank task neither clearly helps nor clearly hurts the headline relative to its control.
    Its forward gain on hard isomers is real (far control) but barely reaches stage 2, and the joint
    chains as a family trail the v3frag pipeline. The decision on the rank task waits on why
    hard-isomer gains do not transfer (see the decoupled arm); the gradient instrumentation is
    proposed for the next rank run.
- Headline loss budget (2026-10-05, CPU, `casmi.studies.loss_budget errors`; log
  `data/tmp/loss_budget_errors.log`). Reproduces every headline exactly. Units are headline points
  (query weight × world share × (1 − RR)). rank_comb_s2 loses 0.502 [noclip_s2, v3frag_s2 rerun]:

  | cause | loss |
  |---|---|
  | truth absent from the pool (shared by all systems; mostly C3) | 0.187 |
  | cut at the stage-1 top 500 | 0.014 [0.012, 0.013] |
  | outranked, rank 2 | 0.049 [0.038, 0.039] |
  | outranked, ranks 3-5 | 0.072 [0.088, 0.064] |
  | outranked, ranks 6-20 | 0.065 [0.085, 0.070] |
  | outranked, rank > 20 | 0.114 [0.100, 0.111] |

  - Stage 2 is in effect an isomer ranker:
    - the median query has 420-460 same-formula candidates in its top 500;
    - the truth's formula ranks first among the shortlist's formulas in 96-99 % of queries;
    - about 95 % of the outranked loss is a same-formula winner (0.285 of 0.301). Removing every
      different-formula competitor above the truth is worth at most +0.006 (noclip +0.014).
  - Same-formula winners are mostly not near-duplicates of the truth. Loss by the winner's Tanimoto to
    the truth: < 0.4 0.136, 0.4-0.6 0.070, 0.6-0.8 0.061, ≥ 0.8 0.013. Removing every competitor at
    ≥ 0.7 is worth at most +0.033.
  - The winner is more popular than the truth in 891 of 1,447 same-formula cases (removal bound +0.077,
    much of it C3, whose generated truths have no popularity by construction).
  - rank_comb − noclip (+0.007, CI −0.016..+0.030):
    - First places churn: 157 query-worlds gained (+0.036), 151 lost (−0.032).
    - By class: C3 +0.0072 (+0.003..+0.012), C2 +0.0004 (wide), C1 −0.0004.
    - The forward-only swap shows the same pattern (122 first places gained, 119 lost; C3 +0.004).
  - The forward gain does transfer to the eval's isomer sets (truth plus the shortlist's same-formula
    candidates; NP world; 1,491 queries, n_eff 249):
    - isomer MRR: noclip `fwd_ll` 0.275, rank_comb `fwd_ll` 0.305 (+0.030, CI +0.011..+0.048),
      rank_comb `fwd_score` 0.319 (+0.044);
    - but the full stage-2 score's isomer MRR is 0.645, so the forward is a weak feature;
    - on noclip's costly confusions, the forward ranks the truth above stage 2's winner 33 %
      (noclip) against 42 % (rank_comb `fwd_score`) of the time: still about a coin flip on the pairs
      that cost headline.
  - v3frag_s2 − rank_comb +0.018 (CI +0.002..+0.035):
    - mostly C2 (+0.017), and on low-similarity same-formula winners;
    - C2 isomer MRR: v3frag 0.741, rank_comb 0.692, noclip 0.708. This fits rank_comb's inverse
      regression on same-formula decoys (`inv_val` −0.020);
    - C3 isomer MRR: rank_comb leads (0.328 against 0.311 and 0.287).
  - Implications (tentative; the C2 cells are wide and the removal bounds are upper bounds):
    - the rank task trains the wrong distribution: 16 fixed hard isomers plus 27 % other-formula decoys,
      against the eval's ~430 same-formula candidates, mostly dissimilar to the truth, chosen by the
      model's own scores. Groups should be large same-formula sets mined from what the model ranks
      highly, refreshed;
    - the inverse must not regress on same-formula decoys: keep it out of the rank gradient, or put
      same-formula decoys in the groups;
    - C3 absence (0.187) and deep misses (> 20, about 0.11) are retrieval and evidence problems that no
      ordering objective reaches.
- Analysis (2026-10-04). These are observations with candidate explanations, not conclusions:
  - Code tree (11539): noclip's recipe in `rankfold` for 500 steps (`stop_step`, schedule unchanged)
    tracks noclip's own log. Train `inv_loss` is within 0.006 at every 100 steps, cross loss and forward
    NLL within about 0.01. The rank run separates from step 300. So the early inverse lag goes with the
    rank task, not the code, for early training dynamics only. Not covered: the evaluation path, late
    training, and an unexplained difference in the step-100 tower gradient norm (28 against 47) while
    the losses match.
  - Paired per spectrum (2,981 validation spectra, step 5130; 90 % bootstrap CI over spectra):
    - `inv_val` −0.020 [−0.026, −0.014]; `inv_val_hard` −0.005 [−0.011, +0.002]. The inverse loses on
      same-formula decoys (absent from the rank groups), mostly in the retrieval head (`inv_isomer`
      −0.015; `inv_cross` −0.019 on `val`, but ±0.005 on `val_hard`).
    - `fwd_val_hard` +0.042 [+0.036, +0.048]; the readout adds +0.016 more.
    - The forward gain is a re-ranking with churn: −0.059 on spectra that noclip ranked first, +0.15 to
      +0.19 at noclip ranks 2-20. By library it is +0.006 on enveda-180 (downsampled in the rank task)
      and +0.06 to +0.08 on riken, gnps, mona and spectraverse.
  - After 5130, the train rank losses keep falling (inverse CE 0.33 → 0.18) while validation is flat. A
    plausible reading is memorisation of the fixed sets of 22 decoys.
  - The forward head's own fit degrades under the rank task (TB medians per window, against noclip):
    - held-out `fwd_fit/ll` per peak: −1.394 → −1.474 by the end (raw −1.489), while noclip improves
      −1.385 → −1.366;
    - train NLL per spectrum about 0.02 worse throughout;
    - meanwhile `rank_tau` rises to 7.3 and `rank_b` to 4.5, scaling up the rank gradient on the head.
    The rank loss reshapes the likelihood head toward discrimination. The gradient diagnostics cannot see
    this: per-task gradients and cosines are measured on the tower only, not on `fwd_head`.
  - Per-task gradient statistics (2026-10-05, `casmi.joint.gradstat`, bench 11576: rank_comb's recipe,
    steps 1-800, still in lr warm-up). EMA (β 0.99) of each task's gradient contribution per unit;
    cosines between the averages, coherence ||E g||² / E||g||² (noise floor 0.005), and the cosine of
    the averaged update with each task's descent direction (`align`). At step 800:

    | pair, where | cos of averaged gradients |
    |---|---|
    | fwd vs rank, forward head: cond / item / frag | −0.996 / −0.98 / −0.95 |
    | inv vs fwd, tower: fp MLP / L0 / L5 / whole | −0.81 / −0.77 / −0.63 / −0.70 |
    | fwd vs rank, tower: L0 → L5 / whole | −0.39 → −0.73 / −0.40 |
    | inv vs rank, inverse heads: cross / spec | −0.88 / −0.34 |

    - The tasks do conflict, strongly. The old instantaneous cosines (about 0) were noise: tower
      coherences are only 2-4× the floor, so single-batch cosines cannot show it.
    - Forward head: a stalemate. Rank's averaged gradient on cond and item is highly coherent (0.43-0.50),
      the likelihood's opposes it with similar averaged size, and each task's alignment with the head's
      update is about 0-0.02. Leading hypothesis: rank CE can always gain by spreading candidates'
      scores (sharpening the item distributions, here through the conditioning's FiLM), which the
      likelihood resists as miscalibration. It fits the steady `fwd_fit/ll` decline and `rank_tau`
      rising to 7.3. Untested.
    - Inverse vs forward on the tower is plausibly in part a restoring force: the tower starts at
      fwd-v2's optimum, so whatever the inverse changes, the forward gradient pulls back. Whether it
      persists after warm-up is unknown (no late-training reading yet).
    - Cost. The first version (exact, model-sized EMAs) cost 11 % (2.00 against 2.24 steps/s). Now
      every vector is a per-unit count-sketch (8192 buckets): 10 ms a step in isolation (13.4 against
      3.1 ms at the real layout), and in the bench (11592 on, 11595 off, back to back) about 3 %:
      2.04 against 2.11 steps/s averaged over steps 200-800. The 2.24 baseline did not reproduce, so
      run-to-run drift is as large as the overhead. The sketched statistics match the exact
      version's at step 800 (cosines within about 0.01, 0.03 at worst where near 0).
    - A bug, now fixed: the first sketch's hash used `%` on an index product that the compiled
      kernel computed in int32, where it wrapped negative, so half of each unit's elements fell into
      its neighbour. CPU tests passed; the joint GPU test caught it. Tests now check int32/int64
      agreement and unit isolation under compile.
  - Gradient diagnostics are thin evidence of "no conflict":
    - one minibatch gradient every 100 steps (71 samples);
    - noise-dominated gradients pull cosines toward 0 whatever the expected gradients do, and no noise
      floor (same task, two batches) is measured;
    - one flattened cosine over the whole tower can hide per-layer conflict.
    Late rank_comb tower spikes (`tower_rank` up to 10.7 in 6000-7000; `tower_fwd` median 5.2 over the
    last 300 steps, against 1.8 in noclip) rest on 2-5 samples per window.
  - Candidate mechanisms for the inverse cost, not yet separated:
    - dilution: NorMuon and AdamW fix the update size, and the rank tower gradient is as large as the
      inverse's at near-zero cosine;
    - the combined loss shifting the inverse heads toward hard and near-mass negatives.
  - Open: whether the forward gain is spectrum evidence or a structure-only prior. The rank groups take
    every positive from the corpus and every negative from the database tables, and InfoNCE's optimum
    absorbs −log q(c|s) of the negative sampler. Validation has the same source split, so it cannot show
    this. The mismatched-spectrum check (`casmi.studies.fwd_prior`) tests it.
  - Mismatched-spectrum check (11543; both `best_joint.pt`). Each validation candidate set is scored
    against the nearest-precursor-m/z validation spectrum of another structure.
    - Harness check: the matched numbers reproduce training (rank_comb inverse `val_mrr` 0.7662;
      noclip `fwd_val_hard` 0.656).
    - MRR (chance: val 0.087, val_hard 0.070, val_rank 0.113):

      | score | rank_comb matched | rank_comb near | noclip matched | noclip near |
      |---|---|---|---|---|
      | inv sum, val | 0.766 | 0.194 | 0.781 | 0.201 |
      | inv sum, val_hard | 0.694 | 0.155 | 0.695 | 0.155 |
      | inv sum, val_rank | 0.817 | 0.267 | 0.804 | 0.247 |
      | fwd ll, val_hard | 0.687 | 0.088 | 0.656 | 0.083 |
      | fwd score, val_hard | 0.703 | 0.094 | — | — |
      | fwd ll, val_rank | 0.775 | 0.151 | 0.740 | 0.137 |

    - Reading:
      - The inverse ranks truths at about 2.2× chance under the wrong spectrum, in both runs alike. The
        forward ranks them at about 1.2-1.3×, with rank_comb slightly above noclip (score +0.011 on
        val_hard, +0.02 on val_rank).
      - Confounded: the nearest spectrum is often an isomer or a close relative, sharing real
        fragments with the truth. Above chance here mixes a structure-only preference with shared
        spectral evidence, which weighs more on the inverse (fingerprint bits generalise across
        relatives).
      - Far control (11544): a random validation spectrum of another formula (median |Δ precursor m/z|
        106, no shared formula). MRR, rank_comb / noclip:

        | score | chance | val | val_hard | val_rank |
        |---|---|---|---|---|
        | chance | — | 0.087 | 0.070 | 0.113 |
        | inv retrieval | | 0.121 / 0.123 | 0.096 / 0.096 | 0.156 / 0.148 |
        | inv cross | | 0.184 / 0.183 | 0.148 / 0.144 | 0.250 / 0.227 |
        | inv sum | | 0.151 / 0.150 | 0.122 / 0.119 | 0.202 / 0.182 |
        | fwd ll | | 0.103 / 0.104 | 0.079 / 0.078 | 0.126 / 0.121 |
        | fwd score (rank_comb) | | 0.104 | 0.079 | 0.126 |

        - Forward: about 1.1× chance in both runs, and the readout adds nothing over the likelihood.
          So rank_comb's forward gain reads as spectrum evidence, and most of the near excess was
          shared fragments.
        - The cross head ranks same-formula truths at about 2× chance under an unrelated spectrum, in
          both runs alike (the rank task did not cause it). The retrieval head is at about 1.35×. The
          val sets are same-formula, so formula cannot explain it. Either a structure-only preference
          (a "measured compound" prior from corpus positives against database negatives), or generic
          fragments (water loss and the like) that hint at functional groups whatever the compound.
          The check cannot split those two.
        - Only rank_comb's val_rank (near-mass negatives, which the rank task trains on) sits above
          noclip (+0.02 cross).
        - Open: whether this prior helps or hurts on test. Test truths are measured compounds, so some
          of it should transfer. Next measurement: the same check on the stage-2 eval shortlists (real
          candidate distribution), or a linear probe for source on tower embeddings.
      - Even a real "corpus-ness" prior is not simply a bug. Test truths are measured compounds and
        test candidates are database structures, so some of that prior transfers. It hurts where the
        test candidates or truths differ from training's sources.
- Eval chain queued (11529-11535): inverse from `best.pt`, forward (`fwd_ll`, `fwd_score`) from
  `best_joint.pt`, stage 2 paired against noclip's chain (11534) and `v3frag_s2` rerun (11535).
- Result: see the full chain and decoupled arm above (after the stage-1 result).

**Next shared-model arms (2026-10-05, queued; worktree `rankfold`).**
- `joint_rank_noinv` (11632): rank_comb's recipe with `rank_inv_grad=false`. The combined loss takes the
  inverse score as a constant, so the inverse heads see no rank gradient; the tower still gets the forward
  rank gradient. It separates the two candidate mechanisms for rank_comb's inverse cost (`val_mrr` −0.020):
  the rank losses pulling the inverse heads, or the rank gradient through the forward head on the shared
  tower. EMA, against noclip / rank_comb at the matched step:

  | step | `val_mrr` | `fwd_val_hard_mrr` | `combgridscore_val_hard_mrr` |
  |---|---|---|---|
  | 1026 | 0.7086 (0.7086 / 0.7026) | 0.6560 (0.6496 / 0.6536) | 0.6901 (— / —) |
  | 2052 | 0.7431 (0.7484 / 0.7423) | 0.6586 (0.6502 / 0.6600) | 0.7075 (— / —) |
  | 3078 | 0.7578 (0.7659 / 0.7616) | 0.6674 (0.6467 / 0.6649) | 0.7260 (— / 0.7319) |

  - Detaching the inverse side does not remove the inverse cost: by 2052 the lag matches rank_comb's, and
    at 3078 it is larger (−0.008 against noclip). The forward gain is the same as rank_comb's. So the
    cost comes through the tower, from the forward head's rank gradient (consistent with the gradient
    statistics: fwd vs rank on the tower −0.40, fwd vs inv −0.70). Being inside the inverse's loss was
    not the problem.
  - Cancelled at step ~3100: the question was answered, and the rest would repeat rank_comb.
- `joint_rank_head` (11641, after GPU tests 11640): the same with `rank_tower_grad=false` as well. The rank
  losses' forward pass reads the tower's states detached (`ForwardModel.forward(detach_mol=True)`, its own
  compiled function), so ranking trains the forward head's own parts, the readout and the blend only. The
  tower and inverse heads then train exactly as in noclip. The question: how much of rank_comb's forward
  gain (+0.039 likelihood, +0.051 with the readout, on hard isomers) the head alone can carry, at no
  inverse cost. Success: `val_mrr` tracks noclip within noise and `fwd_val_hard_mrr` keeps most of the
  gain; then the eval chain, paired against noclip's.
- Forward-head swap on noclip's shortlist (11633 GPU scoring, then stage 2 on the CPU outside the queue,
  `data/tmp/omni/swap_s2.sh`; all three arms rerun on the current ranker code, so they pair cleanly):
  noclip's inverse with fwd-v2, noclip's own forward head, or rank_comb's forward head. On joint_mt's
  shortlist, swapping in fwd-v2 gained +0.015 (11498: 0.5090 against 0.4937, CI +0.005..+0.026), so the
  joint forward head, not the inverse, is the family's stage-2 deficit. This asks whether rank_comb's
  forward head (+0.005 over noclip's, 11538) closes that gap.
  - Result (stage 2 on the CPU, current ranker code; noclip's inverse and shortlist in every arm): <a id="record-forward-head-swap"></a>

    | forward head in stage 2 | headline | paired |
    |---|---|---|
    | noclip's own | 0.4910 | — |
    | rank_comb's (`fwd_ll`, `fwd_score`) | 0.4961 | +0.005 vs own (CI −0.014..+0.024, p 0.68) |
    | fwd-v2 | 0.5099 | +0.019 vs own (+0.007..+0.033, p 0.998); +0.014 vs rank_comb's (+0.000..+0.030, p 0.96) |

    The standalone forward model is the better stage-2 feature, on two shortlists now (joint_mt's +0.015
    as well). By cell, against rank_comb's head: np C1 0.894 vs 0.854, pub C2 weighted MRR 0.689 vs 0.659,
    np C2 0.907 vs 0.895; pub C3 0.118 vs 0.126 (rank_comb ahead).
  - Complementarity, on the same shortlist (the truth's same-formula candidates; ranks within the query;
    inverse = noclip's `joint_mean`):

    | world | head | P(fwd top 1) | P(fwd top 1 \| inverse misses) | rank correlation with inverse |
    |---|---|---|---|---|
    | np (335) | fwd-v2 | 0.093 | 0.083 | 0.56 |
    | | noclip | 0.060 | 0.048 | 0.56 |
    | | rank_comb `fwd_score` | 0.072 | 0.061 | 0.66 |
    | pub (1476) | fwd-v2 | 0.170 | 0.125 | 0.50 |
    | | noclip | 0.153 | 0.103 | 0.55 |
    | | rank_comb `fwd_score` | 0.199 | 0.121 | 0.64 |
    | e180 (518) | fwd-v2 | 0.813 | 0.561 | 0.65 |
    | | rank_comb `fwd_score` | 0.867 | 0.636 | 0.71 |

    - The rank task makes the forward head agree with the inverse (correlation +0.09 to +0.14). Its gain
      in P(top 1) lands mostly where the inverse is already right; on the inverse's misses it rescues no
      more than fwd-v2 does (pub, np). That fits stage 2 gaining little from it: stage 2 needs evidence the
      inverse lacks.
    - A plausible reading for the omni model: what makes the forward head valuable is independence from
      the inverse, and both the shared tower and a standalone discriminative loss erode it. Not tested:
      whether the tower or the loss does more (rank_head separates part of it).
  - Next arm: `joint_rank_resid` (11651): the combined loss only (`rank_fwd_weight=0`), the inverse score
    a constant offset (`rank_inv_grad=false`), no rank gradient in the tower (`rank_tower_grad=false`). The
    forward head is trained on the inverse's residual errors (boosting-style), not to be a ranker on
    its own. Read: complementarity (P(fwd top 1 | inverse misses), correlation) and the decoupled stage
    2 on noclip's shortlist, against fwd-v2 (0.5099).
  - Result, in training (11651, EMA, final step 7182; noclip / rank_comb in brackets):
    - `val_mrr`: 0.7784, best 0.7799 (0.7815, best 0.7865 / 0.7632). The inverse is kept: only the forward
      NLL's gradient reaches the tower, as in noclip, so the gap to noclip is close to run-to-run variation.
    - `fwd_val_hard_mrr`: 0.6625 (0.6553 / 0.6941). `fwdscore_val_hard_mrr`: 0.6808 (— / 0.7066).
    - `combgridscore_val_hard_mrr`: 0.7489 (noclip `combgrid` 0.7418 / 0.7465). So it matches rank_comb's
      blend without rank_comb's inverse cost.
    - The decoupled stage 2 is pending. Its first watcher died on `mlq follow`'s default 55-minute
      timeout; the scripts now pass `--timeout 24h`.
  - `rank_tower_grad=false` is implemented as the ranking losses' backward with `inputs=` every trained
    parameter except the tower's: the same compiled graph as rank_comb's. A first version detached the
    tower's states in a separately compiled forward. Inductor then compiled the tower forward-only and
    laid out the attention bias heads-last, which the attention kernel rejects (11644 crashed at the
    first step; the same failure the tower's `attention_bias` comment records under `no_grad`).
  - Forward-only isomer MRR on noclip's shortlist (truth among its same-formula shortlist candidates, by
    the forward score alone; queries with the truth shortlisted), by world:

    | world (n) | fwd-v2 `fwd_ll` | noclip `fwd_ll` | rank_comb `fwd_ll` | rank_comb `fwd_score` |
    |---|---|---|---|---|
    | np (235) | 0.235 | 0.182 | 0.213 | 0.236 |
    | pub + e180 (1777) | 0.475 | 0.471 | 0.500 | 0.518 |

    On joint_mt's shortlist the same split holds (np: fwd-v2 0.24-0.29 by class against joint 0.15-0.20;
    pub C2 and e180 tied). So the joint forward heads lose specifically on the NP world, and the rank task
    recovers it (`fwd_score`) while gaining on pub.
  - Every NP-world query spectrum is from `enveda-np-examples`, the test's library, which has no training
    spectra: the forward head conditions it on a never-trained library embedding (random init), passed
    through a condition encoder that joint training keeps changing. Validation cannot see this (no
    validation spectra from that library; NP-like validation structures do not degrade: noclip
    `fwd_val_hard` on COCONUT/LOTUS structures 0.512 → 0.522 over training).
    - Remapping it to enveda-180 at scoring (the libfix tables) recovers part of it: joint_mt NP isomer
      MRR 0.180 → 0.196, fwd-v2 0.241 → 0.248. pub and e180 are unchanged. The rest of the gap (about
      0.045, n 236, about 2 standard errors) is unexplained.
    - Conditions otherwise match enveda-180 (timsTOF, the same adducts), apart from extra collision
      energies (15/35/50/80 as well as 20/40/60).
    - Since the test is all `enveda-np-examples`, this world is the most test-like part of the eval. A
      forward head trained with `lib_dropout` (scored as `unknown`) is the principled fix; not yet run.
- `joint_film_centre` (11638): noclip's recipe with `ForwardConfig.film_centre` (see the gradient-norm
  entry above), against `joint_mt_noclip` on `fwd_val_*` and `fwd_val_ll`. The run is 11645 (11638
  crashed in `init_from_forward` on the new `cond_mean` key).
  - Partial, EMA (noclip in brackets):

    | step | `val_mrr` | `fwd_val_hard_mrr` | `fwd_val_ll` | `combgrid_val_hard_mrr` |
    |---|---|---|---|---|
    | 1026 | 0.7147 (0.7086) | 0.6527 (0.6496) | — | — |
    | 2052 | 0.7502 (0.7484) | 0.6512 (0.6502) | −1.4266 (−1.4075) | 0.7114 (0.7047) |
    | 3078 | 0.7624 (0.7659) | 0.6503 (0.6467) | — | 0.7195 (0.7177) |
    | 4104 | 0.7757 (0.7798) | 0.6486 (0.6533) | −1.3975 | 0.7242 (0.7314) |

  - The early lead fades by step 4104, as the drift below predicts. Cancelled at step 4104 to free the GPU
    for the tracked arm. Its decoupled evaluation was not run.

  - Gradient norm, total, over the three logging windows: 19.1 / 14.5 / 19.9 (noclip 23.6 / 22.7 / 24.1).
    The forward head's part: 11.7 / 12.6 / 19.6 (noclip 19.6 / 21 / 23.9).
  - Within the head, the condition encoder's gradient doubles (`gnorm_fwd_fwd/cond` 6.9, then 7.2, then
    14.8). Item (7.8-9.2), fragment (~6) and gate (~1.1) stay flat; the tower's falls.
  - Diagnosis: the centre is static and goes stale.
    - At step 3078, `|cond_mean|` is 16.3 and the encoder's current mean over 200k training spectra is
      16.7, but the two are 11.1 apart.
    - So the condition is largely uncentred again after a few thousand steps, and the static centring
      helps only early on.
  - Fix, `ForwardConfig.film_centre_decay` (default 0.99):
    - The forward pass reports each training batch's summed uncentred condition (`cond_sum`).
    - After each optimiser step, `ForwardModel.track_centre` moves the centre toward that batch's mean,
      at rate 1 − decay. The FiLM and noise-gate biases absorb the shift, so the function is unchanged.
      This runs inside the captured step.
    - The weight EMA also averages `cond_mean`, so the EMA model reads its averaged biases against the
      averaged centre.
    - The standalone forward trainer now centres at init too. Before this, `film_centre` was a no-op there.
    - The initial centre (`condition_mean`) now goes through the model's own conditioning: the library
      map, the seen libraries and `lib_dropout`. The static arm's centre skipped the library map, so its
      initial centring may also have been slightly off.
    - `init_from_forward` folds a centred forward checkpoint's centre back into its biases, so either
      head config can start from either checkpoint.
  - Arm `joint_film_track` (11653, after test job 11648): the same as 11645 with tracking. Its
    decoupled evaluation is queued as well (`decoupled_film_track.log`).
  - Result (11653, complete, EMA; noclip in brackets):

    | step | `val_mrr` | `fwd_val_hard_mrr` | `fwd_val_ll` | `combgrid_val_hard_mrr` |
    |---|---|---|---|---|
    | 1026 | 0.7141 (0.7086) | 0.6516 (0.6496) | −1.3872 (−1.3849) | 0.6942 (0.6896) |
    | 2052 | 0.7478 (0.7484) | 0.6467 (0.6502) | −1.4145 (−1.4075) | 0.7046 (0.7047) |
    | 3078 | 0.7658 (0.7659) | 0.6449 (0.6467) | −1.4164 (−1.4095) | 0.7125 (0.7177) |
    | 4104 | 0.7748 (0.7798) | 0.6398 (0.6533) | −1.4602 (−1.4020) | 0.7196 (0.7314) |
    | 5130 | 0.7798 (0.7865) | 0.6524 (0.6449) | −1.3984 (−1.3945) | 0.7303 (0.7348) |
    | 6156 | 0.7782 (0.7841) | 0.6551 (0.6521) | −1.3779 (−1.3732) | 0.7368 (0.7371) |
    | 7182 | 0.7760 (0.7815) | 0.6579 (0.6553) | −1.3669 (−1.3660) | 0.7384 (0.7418) |

  - Tracking fixes the gradient: the forward head's gradient norm stays flat, at 12.7 / 13.0 / 11.9 over
    steps 0-2.4k / 2.4-4.8k / 4.8-7.2k. Static centring gave 13.5 / 18.5 and noclip 21.0 / 21.9 / 22.5.
    The condition encoder's part is 7.5 / 7.8 / 7.3 (static: 8.5 / 14.9). Item, fragment and gate are
    unchanged, as are the tower and the inverse heads.
  - The metrics don't follow. The final forward likelihood is the same as noclip's (−1.3669 against
    −1.3660), with a dip at 4104. The other metrics differ from noclip by 0.003-0.006, about the gap
    between noclip and rank_resid, whose tower trains the same way.
  - Reading: the large condition gradient was mostly the reparameterisable bias direction, which the
    scale-invariant optimisers normalise away. Removing it changes the diagnostics, not the learning. The
    decoupled stage 2 (11672) will show whether the head's complementarity changed. Barring that, keep
    `film_centre` off and treat the gradient norm as cosmetic.

**Forward library remap at scoring (2026-10-04, "libfix").** The forward head conditions on the spectrum's
library, and the test library `enveda-np-examples` has no training spectra. Rescoring the stage-2 shortlist
with `--lib-as enveda-np-examples=enveda-180` (same pipeline), stage 2 retrained, paired on the headline:
- fwd-v2 on the v3_frag shortlist (11506-11509): 0.5113 against the rerun baseline 0.5164, −0.0051
  (90 % CI −0.0157..+0.0033, p_better 0.21).
- joint_mt (11510-11512): 0.4996 against 0.4937, +0.0058 (CI −0.0007..+0.0143, p_better 0.92).
- Decision: no consistent effect (opposite signs, both within noise); scoring keeps the default mapping.
  The trained alternative is `ForwardConfig.lib_dropout` (an `unknown` slot), not yet run for the forward
  head.

**Ranker speedups (2026-10-04, worktree `speed`, `src/casmi/rank.py`; uncommitted).**
- Changes:
  - polars and LightGBM share one thread count, with `deterministic` and `force_col_wise` set. The 5
    folds train concurrently, each with an equal share of the threads.
  - `clear_np` recomputes only the 19 NP-database features.
  - Score files are attached without a join when their keys align.
  - Features are built in blocks of about 131k rows.
  - Truth ranks look only at the rows that can outrank the truth.
  - Stage 2 reads only the shortlist rows.
- Exact: at the old per-fold thread count, stage 1's output and every tree are bitwise identical to the
  old code (11494 against 11482). At the default split, outputs differ by at most 1.8e-15 (LightGBM
  leaf values depend on the thread count in their last bits).
- Speed: stage 1 856 s against 1395 s (peak 19.0 against 23.0 GB). Stage 2 210 s against 364 s (12.1
  against 26.3 GB; those runs were not concurrent, so this comparison is less controlled).
- Old outputs came from non-deterministic LightGBM settings, so they differ from new runs by up to 0.005
  in score. Paired comparisons must therefore run both arms on the same code. The chains in flight
  (noclip, rank_comb) use the old code; port to `rankfold` after they finish.

**V6 one-model run integrity (2026-10-06; `omni`, job 11894, `runs/critic/v6_f01`).**
- Completed all 3,600 planned steps (two epochs); mlq recorded success, exit 0. Both `last.pt`
  (step 3,600) and `best.pt` (EMA, step 3,150) load, contain finite model tensors, and the best
  checkpoint loads strictly through the scoring loader. No restart is needed.
- Development validation holds out NP folds 0 and 1 (102 queries). Best EMA strict NP MRR is
  0.3497 against the initial forward checkpoint's 0.1838 on the same lists; ordinary MRR is
  0.3861 against 0.2150. Isomer MRR is 0.6899 against 0.6649. These are this run's development
  metrics, not the class/pool-weighted headline or leaderboard evidence.
- The factorised retrieval view remains weak at the selected checkpoint (NP MRR 0.0594,
  isomer MRR 0.2055). The likelihood training NLL ends around 0.574 versus 0.563 at step 100;
  the rank/likelihood gradient opposition persists in shared layers. Operational completion
  therefore does not establish an effective standalone retrieval pipeline or resolve the
  multi-objective learning question. Record the result; no model adoption is concluded here.

**V6 versus stored scorers on matching candidates (2026-10-06).**
- GPU scoring job 11910 succeeded: v6 `best.pt`, the production `v3_frag` top-500 shortlist restricted
  to the 102 held-out NP queries of folds 0-1. Scoring excluded 32 unusable candidates; the common
  feasible universe retains truths for 95/102 queries. Labels come from the stored canonical
  competition truth flags, not equality of standard InChIKeys (tautomer equivalents count).
- Unweighted strict MRR@25, missing truths zero; same candidate keys and queries for every row:

  | score | MRR@25 |
  |---|---|
  | forward v2 likelihood | 0.2095 |
  | forward readout2 | 0.2685 |
  | omni v1 | 0.2235 |
  | omni v2 | 0.2173 |
  | omni v3 | 0.2371 |
  | v6 critic | **0.3471** |
  | v6 retrieval | 0.0372 |
  | v6 likelihood | 0.2126 |
  | combined pipeline, forward v2 | 0.6520 |
  | combined pipeline, readout2 | 0.6676 |

- Against readout2 as a standalone score, v6 gains +0.0786 (paired query-bootstrap 90% CI
  +0.0198..+0.1382); against omni v3, +0.1100 (+0.0515..+0.1692). These intervals do not account
  for checkpoint/recipe selection on these development queries, and v6 trains on released NP
  structures whereas those earlier scorers have different training protocols. This is a descriptive
  comparison, not an isolated architecture ablation or independent confirmation.
- Scoring reproduces training's selected strict uncapped MRR: 0.3501 versus logged 0.3497, consistent
  with small batching/numerical differences. The combined pipeline is much stronger overall; v6's
  incremental value as another stage-2 feature is unmeasured. No Kaggle submission from this task.
  Next: matched OOF pipeline evidence before submission, and the independently reviewed
  [v7 plan](docs/history/v7-plan.md). Artifacts: `data/tmp/v4/compare_runs.py`, `comparison.json`,
  `compare_v6_f01_scores.parquet`.


