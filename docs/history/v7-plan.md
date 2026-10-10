# V7 plan

> Dated execution plan. Preserve its original predictions and gates; results/status are recorded
> in [ABLATIONS.md](../../ABLATIONS.md). Current research hypotheses live in [research.md](../research.md).
> Amend an affected execution protocol explicitly before running it.

Planned on 2026-10-06 by three independent reviews: architecture/objective design, retrieval/compute,
and validation/comparisons. This is a development plan; no v7 training or Kaggle submission has been
launched by this task. Follow the validation protocol in [ABLATIONS.md](../../ABLATIONS.md).

## What v6 established

`runs/critic/v6_f01`, mlq 11894, completed 3,600 steps. Best EMA weights were selected at step 3,150
on folds 0 and 1: strict NP MRR 0.3497 versus its starting forward checkpoint's 0.1838, on 102
queries. Ordinary MRR, which inserts missing truths, is 0.3861. Isomer MRR is 0.6899 versus 0.6649.
These are development metrics, not the weighted pipeline headline or leaderboard scores.

The fold-0/1 shortlists and the production `v3_frag` shortlist contain exactly the same 50,934
candidate keys, finding 95 of the 102 truths. A scoring comparison on those actual lists is recorded
in `data/tmp/v4/comparison.json`. Missing truths must count zero. Evaluate whether the critic adds
information to the established pipeline separately from whether it can replace that pipeline.

On the common featurisable candidates, strict unweighted MRR@25 is 0.3471 for v6, 0.2685 for
readout2 and 0.2371 for omni v3; the combined readout2 pipeline is 0.6676. V6 beats readout2 as
a standalone score by 0.0786 (paired query-bootstrap 90% CI 0.0198-0.1382). Different training
protocols and selection on these same development queries prevent treating that as independent
architecture evidence. Its marginal stage-2 gain is still unmeasured, so no submission is justified yet.

V5's ordinary NP MRR 0.3661 was measured on fold 0 alone, with different training, augmentation,
schedule and accounting. It is not a controlled v5/v6 comparison. Likewise, v6's selected strict NP
MRR cannot be compared numerically with `v3frag_s2`'s weighted headline 0.5164 or its 0.466 LB.

V6's remaining concerns:

- Retrieval NP MRR at the selected checkpoint is 0.0594. Retrieval only sees the list owners
  (39,511 structures), while another 223,748 structures supply likelihood supervision. Retrieval
  pooling/projection reads detached critic context tokens, so it cannot update that context for
  retrieval. Whether these tokens contain sufficient information is unproven.
- Batch contrastive CE uses one designated positive slot without identity-aware masking. A repeated
  true identity elsewhere in the batch would become a false negative; measure its frequency.
- Split ion heads coincide with much less likelihood deterioration than v5 (final training NLL
  about 0.574 versus about 0.75), but these are different recipes. Gradient opposition remains in
  fragment states (rank/lik cosine about -0.24 at step 3,500) and the encoder (about -0.11).
- Zeroing peak-context inputs improves selected ordinary NP MRR from 0.3861 to 0.4044 and final
  MRR from 0.3796 to 0.4161. This control retains condition states driving spectrum weighting/noise;
  it does not remove all context. Training without that input is an untested hypothesis.
- Gains are uneven: selected ordinary C1 MRR falls from 0.3541 to 0.2741. C2/C3 improve, but injected
  truths make ordinary class metrics optimistic for the production candidate pipeline.
- The initializer audit reports 24 list owners fitted by the forward checkpoint. Resolve their
  exact identities and exclusions before claiming fully disjoint likelihood/list evidence.

## First arm: repair retrieval supervision

Keep v6's critic, split heads and likelihood recipe as the initial baseline. Do not simultaneously
redesign the critic and move the shared-layer boundary in this arm.

1. First implement the fragment-free scorer, full-window recall evaluation and identity-aware positive
   masks. Then give retrieval a dedicated spectrum encoder from raw peaks and conditions, preserving
   the critic's context from retrieval gradients. A token adapter over detached shared states is a
   cheaper alternative hypothesis, but statistical diagnostics cannot prove those tokens sufficient;
   reject that alternative if it fails to improve full-window recall. Warm-start
   from the existing inverse spectrum encoder where architectures permit a strict, meaningful transfer.
2. Add contrastive retrieval on the eligible corpus structures, with grouped spectra and strict metric-key
   exclusions. All training structures can supply this loss; competitor lists are unnecessary. Reuse
   molecule states from the likelihood batch where possible and encode additional molecules without
   fragment enumeration. No CPU model execution, precision fallback or eager fallback.
3. Make positives identity-aware using the competition's canonical connectivity key. Deduplicate
   equivalent structures or use multi-positive contrastive likelihood. Do not label another spectrum
   of the same molecule as a negative.
4. Mix broad negatives with plausible candidates from the same mass/formula windows. Mine the current
   retriever's errors. Preserve the blind offset's separation from spectral evidence and measure whether
   it teaches a shortlist distribution transferable at inference. Teacher distillation targets stay
   detached; distillation cannot substitute for direct true-identity supervision.
5. Implement a fragment-free retrieval scorer before judging a standalone cascade. Confirm molecule
   embeddings equal those produced in list scoring within the expected bf16 numerical tolerance.

Predictions: full-window recall increases, retrieval's training/development gap narrows when measured
on matching candidate-list constructions, and the critic retains its gain. The additional retrieval
loss also trains the shared molecule encoder: measure retrieval/likelihood interference and balance
sampling by owner. A lower contrastive loss without higher mass-window recall rejects the intended
mechanism. First audit embedding variance/effective rank, pooling entropy, retrieval temperature,
duplicate-positive frequency, candidate exclusions and easy/hard negative distributions to rule out
implementation failures.

## Secondary arms, ordered by evidence and cost

- Train a local peak-match correction without contextual peak inputs, retaining spectrum/acquisition
  weights, ion-match features and split heads. Compare against the repaired-retrieval baseline on fixed
  candidates. The inference ablation motivates this arm but does not establish its training outcome.
- If held-out likelihood still loses while critic quality improves, branch before the fragment
  transformation: shared lower molecular features, objective-specific fragment adapters and ion heads.
  Track per-layer norms, cosine and update alignment on remaining shared weights. Accept only if
  likelihood improves without sacrificing critic ranking or retrieval recall; a negative cosine alone
  is insufficient reason to duplicate more layers.

Use complete deterministic training for each justified arm, one run per recipe. Do not run short probes
as quality evidence, multiple seeds, or a large factorial sweep. Preserve compiled static shapes and CUDA
graphs; use `mlq` for all resource-intensive jobs. V6 provides a compute reference of about 2.05 steps/s,
23.3 GiB and 89 seconds per evaluation. Record actual costs of retrieval supervision rather than assuming
the extra encoder is free. Cancel an uninformative arm only on the prespecified learning/recall evidence.

## Validation and submission gates

Freeze candidate lists, spectrum selection, query weights, metrics and comparisons before training.
Develop on folds 0 and 1 with a prespecified step budget and checkpoint criterion. An outer confirmation
run uses eligible corpus data with released NP supervision restricted to folds 0-1, excluding folds
2-4 identities and canonical equivalents from every supervised role and the initializer, and evaluates
folds 2-4 once at the selected duration. These folds are untouched by v7 recipe selection, rather than
globally pristine; fewer released NP training structures makes this a transfer confirmation, not a
matched v6 comparison. V6 trained on folds 2-4, so its checkpoint cannot provide that confirmation.
Repeated use of
all folds for recipe selection should be disclosed as development rather than independent confirmation.

At each meaningful evaluation report:

- Full mass-window recall@100/500/1000, both unconditional and conditional on candidate-pool truth recall,
  against `v3_frag`. Do not use injected truths to measure recall.
- Critic strict MRR@25 on the fixed 500-candidate lists, conditional ranking MRR, and per-class results.
- Held-out likelihood and isomer metrics; shared-layer gradient/update diagnostics.
- Added value on inverse misses and correlation with existing forward/inverse scores, rather than
  assuming better standalone MRR means useful stage-2 evidence.

For adoption, build scores covering every evaluation query without training on that query's withheld
structures. Train matched OOF rankers with the same current code and compare v6/v7 plus the established
pipeline on the class/pool-weighted headline. Use paired query uncertainty and, for stage-2 changes under
about 0.01, the protocol's jittered ranker fits. Preserve competition class semantics and exclude
canonical equivalents, mirrors and generated truth-derived records wherever the protocol requires.

The first submission candidate should retain the established inverse retrieval and add the best critic
as a stage-2 feature. This isolates its marginal utility. A v7-only cascade needs strong full-window
recall first. After adoption evidence, train the all-data test model at the selected duration, integrate
critic assets/scoring into the Kaggle pipeline, rehearse the complete placeholder kernel under Kaggle's
runtime/memory/precision constraints, then submit. The current asset builder/submission path does not
stage a critic checkpoint, so swapping it into a forward-model slot is invalid.
