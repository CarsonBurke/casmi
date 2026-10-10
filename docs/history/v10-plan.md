# v10 plan (2026-10-08)

> Dated execution plan. Preserve its original predictions and gates; results/status are recorded
> in [ABLATIONS.md](../../ABLATIONS.md). Current research hypotheses live in [research.md](../research.md).
> Amend an affected execution protocol explicitly before running it.

Built on four analyses (scripts and logs in `data/tmp/v10_{loss,arch,eval}/` and `data/tmp/v10_diag/`) and the
v9 results (ABLATIONS.md, "v9_d: realism v4 through the critic").

## Continuation status (2026-10-08 handoff)

- Reconciled the existing dirty checkouts and artifacts; implementation continues in `.worktrees/omni`.
  Held mlq jobs, including CASMI `11343`, remain held. Local resource-consuming ML now goes through mlq at
  normal priority, including CPU preprocessing and evaluation.
- Updated run constraint: every new or continuing owned run is capped at 29 minutes, following the user's
  under-30-minute requirement. Cache common preparation and retain completed fit predictions. Screen on four
  full-data matched pairs; spend the remaining four fits per arm only if the screen warrants adoption testing.
- W1 `56972319` and W0 `56972386` were already submitted. The existing `v10-watch` service remains the
  single watcher; do not repeat these submissions. W1 scored 0.484 (2026-10-09 01:23:43 UTC), and
  the API listed it first at 01:34 UTC, ahead of 0.481. W0 completed with 0.074: just above the preregistered lower threshold
  0.07 and far below the 0.20 generation-priority trigger. Neither trigger fires; no costly learned
  generator run is justified by this probe alone. Keep the candidate-prior
  experiment's frozen calibration independent of this new W1 observation.
- W2 completed with a calibrated gain around +0.002 and a failed information control; no adoption.
- W3's environment prior measured +0.0065 calibrated, below the +0.013 bar. Its fragment and aggregation
  diagnostics test the implemented representations; they do not establish an information-theoretic limit
  of the raw spectra. A learned intensity or rearrangement model could still add evidence.
- W8's reach audit rejects more one/two-edit expansion at current ranking quality. On the guided eval pool,
  77% of weighted C3 truths are present, with conditional RR 0.367. Prioritize ranking those candidates.
  W0 provides little positive evidence for a learned generator; any further work needs an efficient
  evidence probe and allowed-data provenance.
- W6 remains experimental. Its audit passed 25 tests and reproduced all six saved fixed-mixture RR outputs
  exactly. Incremental gains over constant-prior nest normalization are about +0.003 to +0.008, below the
  adoption bar. First-level out-of-fold stage-2 scores do not make a second
  cross-fitted classifier independent of its outer test labels; positive stacking claims need nested fits.
  Keep np test-only for new selection. No standalone W6 deployment is justified by its saved AUCs so far.
- Complete candidate-level edit/site plausibility with metric-key-wide eval leave-out, validated route
  identities, and a full prior build. Compare exact matched stage-2 fits before any integration.
  The 30,000-seed build completed in 1,290 s under the 29-minute cap: 7,039,360 generated products,
  62,869 products recorded in the allowed natural-product databases, and 1,422,365 context cells.
  Database membership is a surrogate prior, not evidence of biological validity. Scoring completed in
  460 s for all 1,371,319 shortlist rows; the four-pair screen is complete. Frozen posterior mean individual-fit gain is +0.002974,
  below the +0.008 extension threshold; known-class harm and low-C3 stress also argue against adoption.
  C3 in-pool RR improves 0.36688 to 0.41480, but the cached-prediction novel-slot control retains only 0.36688 to 0.37904
  (+0.002715 calibrated mean gain; 1.7 s, no fits). Most C3 gain disappears with incumbent score slots fixed; group-score shifts and ties need care.
  The original arm is rejected; no additional training pairs or submission.
  Reuse W1's saved five fold models for the unjittered baseline's OOF predictions, after source/input
  provenance review; only the three jittered baselines require fresh training in this screen.
- Continuation probes rejected the fixed JS/CE spectral scores on PUB concordance controls, and the
  seed/edit/formula chemistry oracle's +0.01463 headroom was below its +0.025 gate. No chemistry background
  expansion or ranking fits follow those arms. A separate small frozen-density residual now compares
  spectrum attention with an additive control on complete PUB lists and fixed W1 anchors. This is a
  conditional screen, with nested upstream validation still required before adoption. Full 20-epoch
  paired training uses mlq job 12259 capped at 29 minutes. A pre-outcome bf16 order-check failure led to
  eager float32 evaluation and explicit checkpoint reuse; training parameters and quality gates stay fixed.
  The full pair completed in 58 seconds after recovery: attention -0.01136 versus W1, additive -0.00821,
  attention-control -0.00315. C1/C2 harm outweighs a small C3 gain. Both extension conditions fail;
  stop remaining paired fits and retain W1. No NP/e180 selection or new submission followed.
  All seven fresh fits completed in 3.1–3.6 minutes each. After the initial timings, remaining fits
  used tighter 10-minute limits; aggregation and reports use five-minute limits. Full baseline parity is exact in both score worlds. Reports separate mean individual-fit gain,
  query uncertainty and the approximately zero bag-of-four gain; see ABLATIONS.md.

The reduced-data power-law extrapolation of +0.012 is a model-dependent estimate for the present features
and weighting, not a proven ceiling on additional or better training data. Likewise, AUC 0.85 is the
pre-registered screening threshold for W6, not a general theorem about a gate's possible ranking gain.

## Where we are

- **Hidden-test model.** The calibrated hidden MRR of v3_frag_s2 is 0.451 (5-95 %: 0.389-0.514); its public LB
  0.466 was probably a lucky draw. Public LB sd is 0.040 per submission and 0.011-0.015 for a paired difference
  between similar pipelines, so the last four LB scores (0.466, 0.458, 0.450, 0.442) are noise around their
  calibrated predictions. A refit without npv predicted it at 0.444 against an LB of 0.442.
- **Loss budget (hidden, v3_frag_s2, 1 - 0.451 = 0.549).**
  - Truth absent from the pool: 0.328. Only C3 + Z (0.47 of the test, 5-95 %: 0.35-0.60) is identified; the
    point split Z 0.213 / C3 0.111 is not (posterior corr(C3, Z) = -0.91).
  - Ranks 2-25: 0.153, almost all same-formula isomers.
  - Rank above 25: 0.058.
  - Shortlist cut: 0.010.
  - Formula, adduct and database coverage: about 0.
  - In-pool MRR: C1 0.85, C2 0.75, C2n 0.58, C3 0.29.
- **Ceilings.**
  - Perfect ordering of the current pool: 0.66 (0.71 on the guided pool).
  - Plus perfect recall of eval-like C3: 0.79.
  - Above 0.8 needs the novel slice (C3 + Z, about 0.47 of the hidden test) to be generatable.
- **Why the learned stages are stuck.**
  - Every model after stage 1 trains on the same 1,750 real lists, of effective size about 314. The lists
    that carry a ranking signal (truth present, not at rank 1) have an effective size of about 130.
  - Stage 2 loses 0.020 at half its lists and 0.07 at a quarter, but the loss per doubling shrinks by about
    0.38x. Extrapolating this pattern suggests about +0.012 from more similar lists for the present model and
    features. Fixed rounds and unrenormalised weights confound the small-data fits; this forecast does not
    bound other rankers or list factories. The losses concentrate in the obscure cells. The critics have
    large train/eval gaps on their real lists (0.3-0.44).
  - So the in-pool loss (0.15 at ranks 2-25, mostly same-formula isomers) has to be recovered with new evidence,
    not with better combining or more lists of the same evidence.
  - Simulated lists carry no pipeline score. So the critic relearns stage 2: within-list correlation 0.41,
    73 % of v9_d's standalone gain on lists stage 2 already solves, and a 52-56 % win rate on the decisive
    pair (stage 2's wrong top-1 against the truth).
- **Novelty decision.**
  - Per-class (a, b) fusion is an oracle worth +0.06-0.07.
  - A query-level gate on current evidence reaches AUC 0.76-0.78 and gains nothing cross-fitted. It needs
    about 0.85.

## Decision protocol (applies to everything below)

- **Primary metric:** the paired difference to the incumbent in the calibrated score (the posterior-averaged
  composition), on clean out-of-fold queries. Average at least 4 jittered stage-2 fits; 8 for adoption.
  - Noise: sd about 0.005-0.006.
  - Minimum detectable effect: about 0.013.
  - Adopt at +0.013 or more, replicated over 8 fits, with no gate failing. Calibrated differences under 0.03
    are ties for LB purposes.
- **Gates:**
  - Not significantly negative on np (timsTOF) or on pub.
  - The difference holds at a C3 share of 0.1 and of 0.55.
  - Report C3 truths below Tanimoto 0.6 to any database structure separately.
- **np power.**
  - Score all 250 np queries out of fold (`data/splits_npf0..4`).
  - Freeze np as test-only: no selection on it.
  - Add a timsTOF cell of e180 C2 queries.
- **The LB is not a decision metric.** It is used for three things:
  - gross failures: more than 0.06 below the prediction;
  - composition probes;
  - refitting the calibration.
  - Before every submission, record its calibrated prediction and interval in ABLATIONS.md.

## Workstreams, in order

Revised after a red team (`data/tmp/v10_redteam/`). Each submission's calibrated prediction goes into
ABLATIONS.md before it is submitted.

### W1. Ship guided generation (built)

- `casmi.generate.guided` (rankfold worktree) seeds, for each query, the database structures (any source,
  PubChem included) most similar to the top stage-1 candidates in each edit's mass window, and adds their
  one-edit products to the pool.
- g_bag8 is predicted at 0.467 hidden against 0.458 for s2_bag8 (+0.009); C3 absence drops from 0.473 to 0.266
  of C3, at -0.008 on C2. Kernel time about 175 min of 9 h.
- Ship it ungated and rehearse it on a hidden-like tree. Gating products so C2 does not pay is a novelty
  decision, which waits for W6.
- More seeds per edit, ranked better: 1-step-reachable truths whose seed was not selected are 0.020 of the
  hidden loss.

### W0. Composition probe: database-free products first (one submission)

- **Submission:** products in no database (no PubChem, COCONUT or LOTUS record under any ik14) first, ordered
  by stage 2, then the rest. "Generated first" does not work: 91-99 % of C1/C2 truths are themselves guided
  products, so that order predicts 0.379 and tests nothing.
- **Prediction:** 0.135 (5-95 %: 0.03-0.26). Offline: np C3 0.72, pub C3 0.51, np C1 0.19, np C2 0.13, pub C2
  0.02, e180 0.004. The kernel must use exactly this definition of "in no database".
- **Decision, fixed beforehand:**
  - below about 0.07: the novel slice is mostly unreachable by one-edit generation (or the pipeline fails on it,
    see W7); ordering and evidence first, W4 deferred;
  - above about 0.2: reachable C3 is large; generation (W1 seeds, W4) first.
  - It reads "eval-like reachable C3 share" against the rest; it does not separate an unreachable Z from a
    pipeline failure.

### W2. Transductive series prior

- Enveda's molecules come in series: np truths are each other's best analogs for 21-23 % of np C2/C3 queries.
- Features: a candidate's maximum Tanimoto to the other test queries' stage-1 top-k, weighted by those queries'
  posteriors (and its rank-weighted mean).
- Guided seeds taken from the other queries' top candidates.
- Validated on np (the same source as the hidden test), which is otherwise frozen; the offline pools are
  mixed-source, so pub and e180 queries only see their own pool. Then one submission.

### W3. New evidence for same-formula isomers

- The 0.15 in-pool loss needs evidence the pipeline does not have:
  - fragmentation-tree / subformula consistency per candidate (which peaks have an explaining subformula that
    is a substructure of the candidate);
  - one likelihood over all of a molecule's spectra jointly (adducts and collision energies);
  - per-pair diagnostics: what separates the truth from stage 2's wrong top-1 on the decisive pairs.
- Each feature enters stage 2 and is judged by the protocol.

### W4. List factory (pilot only, under strict leave-out)

- About 20-22k COCONUT/LOTUS structures with spectra that are not eval queries, made into test-like queries.
- Required against library-coverage bias (LB gap #1):
  - structure folds by Tanimoto/scaffold cluster for the inverse and forward fold models;
  - per query, mask every structure above 0.7 Tanimoto to the truth from library and analog features;
  - for C3, drop database relatives until the nearest-relative Tanimoto matches the reference (median 0.52);
  - exclude eval truths' clusters; assign C2 by popularity cell;
  - pilot gate: coverage and popularity histograms against the reference, Tanimoto TV of 0.1 or less, and a
    stage-2 gain in the obscure cells.
- Cost: about 6 GPU-h of fold models, about 14 h of inverse scoring for 20k queries, about 10 CPU-h of guided
  generation.

### W5. One listwise ranker

- A set transformer over each query's top 150, as a residual over out-of-fold stage 2; candidate tokens carry
  the stage-2 features and a pool over fwd-v2's per-peak block; candidate-candidate attention biased by
  Tanimoto, formula, nest and peak agreement; a nest head.
- Its value has to come from the new evidence (per-peak, cross-candidate), not from list count.
- Adoption is gated on real out-of-fold eval lists, never on factory lists.

### W6. Novelty model

- Trained on factory lists; adoption at held-out AUC 0.85 or more, then +0.013 gated over constant. It gates
  W1's products and feeds W5's nest head.

### W7. Pipeline-failure audit on the hidden test

- The kernel logs counts of what it drops or skips: precursors outside the adduct vocabulary, in-source
  fragments, salts and charged forms, empty pools. Some of Z may be failure, not chemistry.

### W8. Generation beyond one edit (only if W0 is high)

- A formula- and fingerprint-conditioned SAFE generator pretrained by us on PubChem + COCONUT + LOTUS (no
  third-party checkpoints: DiffMS's used HMDB; FRIGID's corpus is unclear); fwd-v2-guided refinement.
- Literature figures (25-30 % top-1 on NPLIB1) come from unverified 2026 preprints.

### W9. Inverse training on simulated spectra (last)

- Makes the inverse model agree with fwd-v2, which removes the independent evidence stage 2 uses. No support
  yet for a gain.

## Expected outcome

- W1 +0.009 (measured); W2 and W3 unknown, each a few hundredths at best; W4-W6 about +0.01-0.02 if the
  leave-out holds; W8 depends on W0.
- Total: about 0.48-0.52 calibrated hidden against 0.451 today, unless W0 or the series prior surprises.
  Getting near 1 needs the novel half of the test to be generatable, which W0 measures.

## What stops

- Critic standalone MRR as a target: it does not predict the fused score.
- Separate critics fused after stage 2: their role moves into W3 as inputs.
- LB-driven choices between similar variants.
