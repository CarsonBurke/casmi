# Compute-efficient redesign: review, program and execution log

Started 2026-11-05. Entries are chronological; later entries revise earlier ones rather than editing them.
Measurements land in [ABLATIONS](../../ABLATIONS.md) as usual; this page holds the reasoning chain and links.

## 2026-11-05 — Whole-system review (read-only)

Five independent read-only reviews (inverse, forward, candidate support, ranker/eval, research trajectory),
key claims re-verified by the lead. Scope: main at `0e19373` plus the frozen W1/A3 trees under `data/tmp/`.

### State

- LB: 0.119 prior → 0.325 → 0.380 → 0.466 (forward stage-2 rerank, +0.086, the largest step) → 0.484 (W1,
  2026-10-09). No submission since; A3 (judge +0.0134, P .991) was built and never submitted.
- Offline loss split (W1): about 23 % truth absent, 73 % within-formula ordering; the truth's formula is the
  shortlist's top formula for 98–100 % of shortlisted truths; about 450 same-formula rivals per shortlist.
- LB posterior: Z (no tested system scores the truth) about .30; Z conflates absent and deep-ranked truths.
- Since 2026-10-15 roughly 55–60 % of effort went to qualification/parity/receipt infrastructure; every
  standalone component gain since 2026-10-09 vanished at the LightGBM stage 2.

### Verified defects

| # | Defect | Evidence |
|---|---|---|
| D1 | Oct 28 forward v3-vs-v2 assay population is conditioned on fwd-v2's errors (pairs A3 lost; A3 stage 2 consumes fwd-v2), so v2's .37 pair-win is selected-low and v3's gain partly regression to the mean | [result](forward-primary-result-2026-10-28.json); control: an independent v2-family checkpoint on the same rows |
| D2 | `chem.metric_key` removes stereo before tautomer canonicalisation; the official scorer does not (same RDKit 2026.03.3) | `src/casmi/chem.py:183`, [scorer](casmi-mean-reciprocal-rank.ipynb) |
| D3 | A3's mined-negative inverse trainer exists only in `data/tmp/novelty_inverse_20261025/tree/`; main cannot parse `runs/inverse/v3_mined8x/config.json` | `src/casmi/inverse/train.py` has no mined source |
| D4 | Main's `submit.py` has no guided pass (W1 overlay has); a main-built kernel loses guided C3 support (about −.018) | `src/casmi/submit.py` |
| D5 | Inverse fingerprint table (14.7M params, largest block) gets no weight decay and no input dropout | `src/casmi/training.py:79`, `src/casmi/inverse/model.py:223` |
| D6 | `tie_counts` counts negative rows, not metric keys (offline slightly pessimistic; duplicate negatives get double ranker gradient) | `src/casmi/eval/report.py:140` |

### Mechanistic reading (hypotheses)

- H-fuse: the fusion layer is the information bottleneck. It learns trust between evidence sources from about
  2,750 simulated queries (250 on the test instrument) with 141 features and single-fit SD .003–.01, while the
  neural models are trained on proxy objectives. Competing explanation: new evidence is redundant with existing
  features. Both predict "standalone gain, no stage-2 gain".
- H-proxy: inverse and forward objectives misalign with the decision (ranking the truth among about 450 real
  same-formula rivals, 71–72 % of them generated near-isomers). Forward likelihood is mass-covering; inverse
  negatives are mostly easy in-batch structures plus one-shot mined decoys.
- H-memo: inverse prefers structures near training (within-query Spearman +.25 vs forward +.05) and halves its
  same-formula RR on novel truths; the undecayed fingerprint table (D5) is a plausible mechanism.
- Spectrum-set fusion headroom (oracle +0.11 np) is real, but the Oct 14 stacker found no gain from acquisition
  summaries or a neural set readout beyond W1; only model-level set encoding is untested.

## 2026-11-05 — Program: same or better score with much less compute

User direction: do not scale training compute; find structurally better solutions that need less.
Organising facts: (1) formula is solved, (2) the decision is within-formula isomer ordering, (3) the structure
database is fixed and query-independent. Current models recompute spectrum work per candidate and candidate
work per query as if none of these held.

| ID | Change | Compute effect | Targets | Cheapest decisive test |
|---|---|---|---|---|
| P1 | Formula-factored late interaction: peak subformula tokens per (spectrum, formula), cached per-structure fragment tokens, max-sim scoring; replaces per-pair cross head | inference O(pairs×fragments×attention) → sparse gather + dot | 15.5 min Kaggle inverse stage | head on frozen spectrum states vs `xe` same-formula RR on cached A3 shortlists |
| P2 | Frozen/fixed candidate encoder; train spectrum tower only | training about half or less; candidates become a lookup | H-memo | one run, novelty-binned RR + tilt Spearman |
| P3 | Substructure-bit likelihood (CSI:FingerID-style) from spectrum embedding | no candidate network at inference | novel skeletons, low correlation with forward | probe on frozen embeddings |
| P4 | Forward from local bond lability (hashed bond-environment cleavage logits, fragment logit = sum of cut-bond logits, existing item/noise likelihood) | about 1e5 params; score full pools, drop the cascade | forward compute, cascade cut (.015) | same-formula RR vs fwd-v2 on identical buffers |
| P5 | List-conditional explained-away forward evidence (per-peak LLR against the list mixture) | zero training | mass-covering hedging | replacement score inside P6 |
| P6 | Low-capacity product-of-experts combiner (about 10–30 params) replacing the 141-feature bags | fits in seconds, near-zero fit variance | H-fuse; research-loop noise floor | cross-fitted headline vs A3 bag on its own shortlist |
| P7 | Spectrum-consistent edit admission (edits must map to observed peak subformula deltas) | far fewer generated rows | repair displacement (−.0133 vs +.0102) | saved Stage-A lists |
| P8 | Training-data curation toward test-like acquisitions/chemistry | equal or fewer steps | e180 mismatch | lowest confidence |

Order: P6 first (it is the instrument that makes other readouts legible), then P5/P3/P1-probe on cached
artifacts, then P4 and P2 as the first new models. Judge on within-shortlist expected-tie RR with the
headline weights; adoption still needs a full-chain comparison.

## Execution log

Entries below are appended as work proceeds.

### 2026-11-05 — A3 release dropped

Per the user, A3 (forecast as weak) will not be ported or submitted. Its cached shortlist
(`data/tmp/repair_top_20261025/gate/a3_short.parquet`, 2,749 queries, 1.37M rows) and OOF bag scores
stay as the frozen comparison substrate for P6/P5/P1. The remaining A3 release-gate work in
`docs/research.md` (Nov 1) is closed unrun.

### 2026-11-05 — P6 implemented: convex spline PoE on A3's shortlist

`src/casmi/studies/poe.py`. It deviates from the plan's 10–30 parameters: each of the 81 continuous
evidence transforms gets a 17-knot hat-basis (piecewise-linear) score. The transforms are within-query z,
gap to the formula max, rank fraction, and missing, plus counts, ppm and priors. Add 33 flag/kind
one-hots, for 1410 parameters in total.
- Model: the score is linear in the parameters. The loss is the listwise softmax NLL of the truth,
  convex, weighted by `wh`, with 0.78 on the as-is list and 0.22 on the `as_non_np`-cleared list.
- Regularisers: second-difference smoothness plus ridge.
- Fitting (v1; the reported v2 uses trust-region Newton, see ABLATIONS): numba kernels and L-BFGS-B, converging in about 100–500 s per fold on CPU under load,
  against 8-fit LightGBM bags × 2 stages.
- Folds: A3's 5 fold map, so the readout is cross-fitted. It is expected-tie RR with the class-mix
  headline and a paired, cell-stratified bootstrap against A3's OOF `rank_score`.
- 2026-11-12: the fit is now deterministic and independent of the thread count. Losses are summed outside the numba kernels, and gradients over fixed `GRAD_BLOCK` blocks. Earlier recorded PoE numbers therefore differ from a refit in the last bits.
Results below.

### 2026-11-05 — P4 implemented: local bond-lability forward model

`src/casmi/forward/local.py` (`LocalForwardModel`, 55.6k params), selected with
`architecture=local` (`train.build_model`). The molecule side is replaced; the fragment set, the 42
items and `mixture_likelihood` are unchanged. The tail was factored out of `ForwardModel` and checked
by its existing tests.
- Atom states: atom-feature embeddings plus 2 rounds of bond message passing, width 64.
- Cut term: Σ over cut bonds of GELU(W_in·h_in + W_out·h_out + W_b·bond).
- Fragment vector: the cut term plus formula, size and cut-count terms, width 32.
- Pair head: FiLM by the condition, then 32→32→42.
- Noise gate: from the condition only.
- Collator: `Collator(pair_codes=False)` skips shortest paths and pair codes.
- Tests: `tests/test_forward_local.py` covers normalisation, trainability, and inertness to padding,
  placement and pair codes.
- Comparator: `runs/forward/fcp_ctl` (fwd-v2 recipe, same manifest `data/tmp/fcp/protocol.json`). Its
  best EMA `ranking_macro_mrr25` was .2438 at step 3552; it was culled at 4736/8910, about 2.7 s/step.
  The panel's SD is about .022 (415 queries), so only a large gap is readable here. Per-step time is
  the compute half of the claim.

### 2026-11-06 — P4 v1 negative; previous session lost to an OOM kill

- P4 v1 (`runs/forward/local_v1`) was culled at step 2960. EMA val_ll was −1.81 against −1.40 for fcp_ctl
  at the same step, and ranking macro .131 against .238. Details are in [ABLATIONS](../../ABLATIONS.md).
  Per step it costs at least about 5× less, but not at matched quality. A bigger local model would give
  back the compute argument, so P4 is parked rather than scaled.
- At 11:39 on 2026-11-06, systemd-oomd killed the agent's whole tmux scope. RAM was at 58/64 GB with
  swap full. The kill took the six P6 feature-group ablations with it (about 4.8 GB RSS each plus other
  load); 3 of 6 had finished fold 0. They were resubmitted through mlq at max-parallel 2 (18078–18083).
- `abl_gen` decides the most: P6's np/C3 gain runs mostly through generation-route and environment
  terms, and ABLATIONS' leakage audit #1 flags C3 route features as a known simulation optimism
  (residual route-only C3 MRR .11 on np after v2's seed exclusions).

### 2026-11-06 — P6 gain traced to route features; P5 built

- Feature-group drops ([ABLATIONS](../../ABLATIONS.md)): P6's +.030 over A3 is entirely np/C3 (plus pub/C3)
  through the generation-route group. That group is the one leakage audit #1 calls optimistic. Off C3, P6 is
  about parity to slightly behind A3 (−.006 mass-weighted). P6 stays useful as a cheap, deterministic
  instrument, but its headline gain shouldn't be taken as a test gain. (−.006 is the off-C3 cells' contribution
  to the headline; averaged over their 0.61 of mass it is −.009.)
- P5 as planned, an additive per-peak LLR against the inclusive list mixture, is rank-invariant within a
  group: the subtracted term is the same for every candidate. A leave-one-out mixture (rivals only) is not;
  `resp_u` is a bounded transform of that ratio. `src/casmi/studies/p5.py` builds non-additive
  versions within each (query, formula) group from the cached fwd-v2 per-peak densities
  (`data/tmp/w2_p1_20261022/peaks/fwd_v2_union`, 99.95 % of A3 rows), with one global noise share.
  The P6 arms use eps .5, picked by within-query correlation with `fwd_ll` (.96). Picked within
  (query, formula) groups instead, the right level, it is .3 (correlation .749 against .744 at .5;
  `data/tmp/p5_20261106/p5_v2.log`). **Within formula groups a global gate tracks `fwd_ll` at only .75:**
  fwd-v2's per-candidate, per-spectrum noise gate carries much of the same-formula ordering, and the cached
  densities omit it. An exact P5 needs the gate dumped (an approximately 10-min GPU rescore). The versions are responsibility share under
  uniform and forward-posterior priors, and per-peak Borda rank. CPU, 14 s. Standalone same-formula
  expected-tie RR@25 (unweighted; 2,210 queries whose truth group has rivals; `p5_v2.log`): `resp_f` .401,
  `fwd_ll` .398, `fwd_readout` .462, `borda` .314, `resp_u` .246, A3 `rank_score` .717. Inside P6: arms
  `p5_add` (18087) and `p5_swap` (18088, replaces `fwd_*`; pair with `abl_fwd`). The first submissions
  (18084/18085) segfaulted: a query with all-equal values has sd 0 but differs from its mean by rounding,
  so z was ±inf. `poe.features` now maps non-finite z/fgap to null, like the 0/0 NaN; the existing
  features' designs are unchanged.
- P3/P1: no cached v3_mined8x embeddings exist for A3's queries or rows. A GPU dump is about 2–3 min
  (spectrum embeddings for 2,749 queries; molecule embeddings for 1.37M rows at about 20k rows/s). The
  P3 probe also needs training-set embeddings from the same checkpoint, which are not cached.

### 2026-11-06 — P5 result and state of the program

- P5 inside P6: `p5_add` +.0006 [−.003, +.005]; `p5_swap` recovers .069 of the .077 that `fwd_*` give.
  Same information as the forward features, no new channel ([ABLATIONS](../../ABLATIONS.md)).
- Program status:
  - **P6:** a cheap and deterministic instrument, about A3 quality off C3. Its headline gain rides on the
    route features flagged as simulation optimism.
  - **P4 v1:** negative.
  - **P5:** redundant with the forward features.
  - **P3/P1:** each needs a GPU embedding dump of 2–3 min, plus (P3) training-set embeddings from the same
    checkpoint.
  - **P2, P7, P8:** not started.
- Every result so far points the same way: within-formula ordering is limited by the evidence models
  (forward densities, inverse scores), not by how the evidence is combined or pooled. The remaining
  compute-efficient levers that act on evidence quality are P3/P1 (a new inverse readout) and P2 (frozen
  candidate encoder, aimed at H-memo).
- A fair test of P6 against A3 needs both without the route group, or a C3 slice whose truths have no
  known derivatives.

### 2026-11-06 — P3 (frozen and fine-tuned): no increment; the ranking-side program is exhausted at probe level

- P3 frozen: same-formula RR .095, in P6 −.003. P3 with the spectrum tower fine-tuned (12.5 min, the P2
  idea with a fixed fingerprint as the candidate encoder): .196 standalone (80 % of `inv_mean`), nearly
  uncorrelated with `inv`/`xe`/`fwd` within formula, in P6 −.001 [−.005, +.003]
  ([ABLATIONS](../../ABLATIONS.md)).
- Across P3, P4, P5 and P6, every new or re-aggregated evidence channel built from the same spectra and
  training data adds nothing at the combiner. The combiner itself gains only through the route features.
  Combining is not the bottleneck, and neither is evidence redundancy that cheap readouts can break.
- Not tested and, on this evidence, unlikely to change the picture: P1 (a late-interaction replacement for
  the cross head, mainly a compute saving: `xe` already gives the cross interaction) and a P2 contrastive run
  with a frozen candidate encoder (P3-ft is its likelihood form).
- What remains outside ranking: truth absent from the shortlist (about 23 % of the offline loss), the
  candidate-support side (P7), and the train/test regime (P8).

### 2026-11-06 — P7 null; status of the program

- P7 (neutral-loss admission of lossy-group attaches, CPU, on A3's frozen lists) gives −.00003 with pair losses
  and −.0018 with precursor-only losses. An oracle that removes every lossy-attach-only rival gains only +.0016:
  just 90 truth rows depend on such routes ([ABLATIONS](../../ABLATIONS.md)). The repair displacement came from
  formula-preserving moves, which a loss rule can't see.
- Tally: P4 negative. P6's gain is from route features. P5 and P3 (frozen and fine-tuned) add nothing. P7's
  ceiling is too small to matter. P1 and P2 were not run; P3-ft covers P2's likelihood form.
- P8 (training-data curation) is the remaining proposal. It means inverse/forward retraining, the GPU cost this
  program set out to avoid, and it had the lowest confidence. It is left as a decision rather than started.
- The largest offline loss outside ranking is still truth absent from the shortlist (about 23 %). That is a
  retrieval/generation question. None of P1–P8 addresses it directly.

### 2026-11-06 — Second ideation round (three independent lenses) and first tests

User direction: new, high-entropy ideas that refactor the model and improve both compute and accuracy. Three
independent agents (fragmentation physics; objectives/amortisation; support/regime/literature), with CPU checks
(scripts under `/tmp/ideation_{A,B,C}/`, not kept).

New facts:
- **Identifiability (B).** Same-formula isomers in the corpus that have real spectra in the same cell
  (library, adduct, CE) are separated by plain cosine, query against each isomer's own spectra:
  - enveda-180: 2,495 queries, median 28 rivals, MRR .95; .87 after removing near-duplicate replicates;
  - pluskal: MRR .99.
  Optimistic: replicates share a session, and this is an easier population. It argues that forward fidelity,
  not spectral information, limits within-formula ordering.
- **Generation under the LB mix (C).** Generated-only rows are worth +.085 headline but +.022 under the LB mix
  (ABLATIONS "LB-mix readout"). They cost pub/C2 .049.
- **Weighted loss decomposition (C):**
  - truth absent: 29 %;
  - truth and its beating rival both near a spectral analog (Tanimoto ≥ .5): 15.5 %;
  - truth far from every analog and outranked: 54 %.
- **Analog scaffolds (C).** For absent pub C3 truths, the exact Murcko scaffold is among the top-20 candidates
  in 33 % of queries.
- **Recent NPs (C).** LOTUS 2020+: 27 % have a known scaffold but no neighbour ≥ .7, which one-edit generation
  misses.
- **Who beats the truth (A).** In 463 of 888 lost pairs, truth and rival come from different seeds. Seed
  families within a formula group have median size 1, so seed-level forward amortisation saves little.
  Mechanism-restricted fragment reach does not separate isomers.
- **Reference coverage (`/tmp/ragcov.py`, 300 queries, top 50 + truths, Morgan r2 vs 270k eval-library
  structures, own structure excluded for C2/C3).** Nearest reference with Tanimoto ≥ .6:
  - truths: 69 % (DB) and 58 % (generated);
  - rivals: 52 % and 42 %.

Tested the same day:
- **P9 site-aware analog transfer (A and C's top idea, zero-training form): no increment**, −.004 [−.008, +.000].
  Ties in 76 % of truth/rival groups. ABLATIONS "P9".
- **Retire the inverse within-formula (B's idea 2):** the cross head is worth .009 at stage 2 under either mix,
  and the whole inverse .021. ABLATIONS "what the inverse model is worth inside P6".
- **Discriminative forward fine-tuning on generator-made rivals (A's idea 4, scoped by a planning agent): not
  run.** The history already covers it:
  - `joint_rank` (Oct 4) trained the forward model listwise against DB isomers: hard-isomer MRR +.04, headline
    +.005.
  - `joint-rank-mined` tied fwd-v2.
  - Critic v9_d trained on realism-v4 lists (generated templates and far samples): standalone +.045, fused
    +.007.
  A head-only variant is predicted to repeat that pattern. Its plan is kept in the agent's report: rivals from
  `data/decoys/generated_far.parquet` (91.7k owners, filtered to same formula), a `TrainStep` subclass, and a
  25–40 GPU-minute bound.

Reading (revisable): across P3, P5, P9, critic v9, `joint_rank` and FCP, every readout built from the
same training spectra adds about nothing once fused. The one source of *measured* intensity at test time
that the models do not condition on is the reference spectrum of a near neighbour. P9 used it without learning
and was too sparse. Remaining candidates:
1. **Learned retrieval-augmented forward (MARASON-style, docs/papers/marason.md).** The candidate's nearest
   reference structure and spectrum become forward inputs, with fragment alignment. MARASON reports NIST top-1
   .19 → .28. Naive spectrum concatenation hurts there, so the alignment matters. Coverage above bounds its
   reach to about 60 % of truths. The compute claim is weak: training is of fwd-v2's order, though a smaller
   trunk may suffice when reference intensities carry most of the signal. A multi-day build.
2. **Scaffold-site recombination generator (C's idea 1)** for truth absence. Cheapest test: a CPU reach test
   on B1 and the 156 absent pub C3 truths at equal product count against the edit generator. Kill it if it adds
   fewer than 5 % of absent truths at reach@500.
3. **Cross-head retirement** as a priced trade: −.009 for the 15.5 min Kaggle stage.

### 2026-11-06 — Full-shortlist architectural program started

Reopen the evidence mechanisms with explicit route-free controls: a multi-gate forward profile,
spectral hubness correction, full-shortlist v3_set, continuous fragment-aligned analog transfer,
and mass-indexed existing-site chimera reach. Stage-1 no-cross-head recall is a separate audit;
Stage-2 feature drops cannot answer it. Frozen protocol and pre-fit predictions are in the
[ABLATIONS entry](../experiments/2026-11-12_legacy_november-6-architectural-program-protocol-frozen-before-new.md).
No new model training. At most two memory-heavy jobs and exclusive queued GPU scoring.

Source checks revise several launch assumptions: inverse means and cosine hubness have different
units; the actual PoE uses unconstrained splines; .75 correlation is not a causal variance decomposition;
the v3_set 281-query gain is selected on A3 losses. These are diagnostic design constraints, not
evidence against the new arms. Preserve both baseline protocols and the existing fitter.

Early runtime evidence: gate generation 41.3 s; complete analog transfer 91.4 s including startup;
full Stage-1 control 643.8 s. The unsplit v3_set scorer timed out at 900 s without a score export;
recover with query-disjoint partitions and count the failed attempt in total compute. Every remaining
run is capped at 15 minutes following the user's amendment. P9/new analog tie rates initially have
different populations; a common-pair readout is queued before attributing a quantitative reduction.

Compute audit correction: both current and historical graph inverse scorers globally sort graph-cache
rows and deduplicate within blocks. Candidate-query rows divided by unique structures is a hypothetical
naive-work ratio, not the new speedup available from global embedding caching. Per-call residual work
comes from block boundaries; separate scorer calls can repeat work. Moving CrossHead to a shortlist
is a distinct proposal, whose workload counts must weight each query by its number of spectra.
The historical 71.5-minute T4 total lacks the component timing needed for exact counterfactual savings.

### 2026-11-07 — Feature program complete; C3 compatibility remains open

All 22 prescribed fixed-shortlist arms completed five-fold paired readouts. Complete commands,
all-cell values/CIs, input/source hashes and runtime scopes are in the
[ABLATIONS synthesis](../experiments/2026-11-12_legacy_november-7-19-46-utc-feature-program-complete-synthesis-and.md)
and [durable results JSON](refactor-poe-results-2026-11-06.json). The frozen A3 substrate is
1,371,319 rows / 2,749 queries, original folds, expected-tie RR@25, 78/22 annotation clearing,
.03 smoothing and paired 2,000-draw cell-stratified 90% intervals. They exclude program-selection
and historical guided-pool uncertainty. Original full baseline stays .594619 headline/.668738
LB; route-free reference .553608/.647796.

- Gate_add qualified locally: LB delta full +.002373 [-.002586, .007287], route-free
  +.006026 [.001223, .011240]. Its full increment remains uncertain.
- V3_add qualified locally: LB full +.000890 [-.009174, .010562], route-free
  +.010980 [.001564, .019962]. V3 alone was worse than v2 on present truths (.380526 vs .398312),
  while their equal-LL mean reached .416897; complementarity is recipe evidence, not isolated
  attention causality. The selected hard 281 full-list gain is not the earlier partial-list assay.
- The prescribed synthesis of qualifying families, v3_gate, did not pass the full-protocol rule:
  headline delta -.000660 [-.008025, .006238], LB -.001833 [-.011245, .007048]. Route-free was
  positive: headline +.012275 [.004110, .020153], LB +.011402 [.001911, .020516]. Keep the original
  full baseline; do not promote the combination because its components qualified separately.
- Neither literal nor scaled CSLS passes the route-free LB uncertainty gate. Analog transfer
  improved matched-pair ties but not fusion. Swap variants did not qualify; removing all old
  forward scores is negative in both protocol points. All_features is negative full/uncertain
  route-free and is retired as tested. These do not establish universal failure of the mechanisms.

Selection order was clarified after gate/literal-CSLS results but before v3/scaled outputs:
first qualifying v3_add→swap→swap_all and literal→scaled. No retrospective largest-delta search
replaced it. All extras cover every key with finite noncolliding features. Centered/neutral
imputation avoids null-based leakage; unsupported-row patterns can still confound interpretation.
PoE uses the source-verified unconstrained splines, not the launch appendix's monotonic model.

Compute remains scoped. The 22 completed-wrapper timers sum 9230.287799 s, not total
program compute or queue wall. Scaled-CSLS route-free reused two saved folds: 112.043 s canceled
attempt plus 151.195 s resumed attempt = 263.238 s; its final 148.205827 s wrapper is not a fresh
five-fold cost. V3 successful shard wrappers sum 986.738249 s plus a separately charged 900 s
monolithic timeout. Compilation/preprocessing, GPU kernels, overlapping children and queue
wall are distinct. HVP score reuse and the reviewed columnwise Polars guard preserve fitting
arithmetic; no full-workload speed/RSS benchmark was performed. Source transitions/bindings
remain in the detailed record. Stage 1 no-XE lost 11/2,749 recall@500 truths on the base pool;
27.671x fewer logical cross pairs is not an exact T4 wall saving or a guided full-chain result.

Chimera support is real but not achieved ranking: fresh same-anchor reproduces 62/156 absent
pub/C3 truths, not the unreplicated 65. All-C3 support 635→898/1,146 with 143,394 new rows;
its weighted oracle ceiling is not MRR. The collapsed union 66/156 is only a
prospective artifact-policy screen, not fresh metric-before-budget evidence.

Both numerical calibration attempts failed the unchanged f9 envelope. Current main:
Pearson .999997051 passes, but raw normalized LL median .001996614>.001 and p95 .015294120>.01.
Support is exact; density warnings 10,440/20,792 and one strict pair reversal remain. Archived
W1 reference probe also fails: Pearson .999971333<.99999, normalized median/p95/max
.007819751/.054608679/.070196745 exceed .001/.01/.05. It took 34.441769 module/41.242 job-wall
seconds after the main dump 73.584721 s and comparison 7.272038 s. Heads/full legacy expansion
were skipped; no chimera ranking MRR exists. Preserve both failures, do not relax thresholds,
and do not infer a proven source/runtime/batch cause. Whole-current-producer matched ALL-C3
control/treatment is under assessment. This boundary also limits architectural attribution;
fixed-list v3 recipe increments remain conditional measurements.

At 19:46 UTC the queue snapshot was unpaused/empty; later recovery activity is logged separately.
No priority promotions or external-workload edits are permitted; CASMI leases remain default-
priority/exclusive/<=15 min, with bounded internal work. Earlier CleanRL exclusivity caused the
CSLS interruption; it was a resource decision, not quality selection. The
[Phase 2/3 design](codex_phase2_global_optimum.md) remains prospective and unimplemented.
Feature-arm completion does not open that gate: C3 producer qualification/ranking and final
Phase 1 closure remain outstanding. Original frozen history above is preserved.

### 2026-11-07 — Iteration 2 explicitly authorized; first conditional outcomes

User directive `cagents10891558` opens the prior Phase 1 completion gate and authorizes
current mixed-producer C3 heads/eight fits despite f9 failures, plus the compact/ridge, fresh
one-site, WS9 and versioned v4 work. This is a continuation waiver, not a parity pass, numerical
threshold relaxation or proof that BF16 caused drift. Both failure records above stay intact.
Latest resources permit default-priority <=15-minute jobs: GPU jobs declare max-parallel-runs=1
and heavy CPU concurrency is <=2, with 28G scopes. External exclusive jobs retain ownership and
priorities; no priority boosts or external-workload changes.

No-readout treatment-minus-matched-control is full headline +.012212 [.006302, .018387],
LB +.004343 [.000525, .008084]; route-free headline -.000716 [-.010866, .009290], LB -.006844
[-.017979, .002516]. This is conditional mixed-producer/pool/refit evidence, not pure generator
causality or a resolved gain against the original frozen systems. New-support rescues are
60/63 np/pub full and 55/63 route-free; the 199/200 and 193/200 e180 rescues have zero headline
weight. Readout heads/preparation passed 26.275332/29.992266 s; restored fit results are pending.

Fresh uniform metric-before-budget reach reproduces M0 at 62/156 A3 pub and 55/137 v12; union
reaches 66/156 and 58/137, adding four/three without lost queries. The 65 claim remains unreplicated.
A3 median candidates rise 89→115. This resolves the earlier collapsed-artifact limitation for
this new source, not model ranking. WS9 core passed 22 CPU and two compiled-BF16 CUDA-capture
checks (53.69 s); the effectiveness probe is pending. V4 implementation is authorized, but its
resource pilot failed capacity after 311 s without removing owners; exposure/packing remain
unfrozen and no training-efficacy result exists. Detailed evidence and active user-set knobs:
[Iteration 2 log](../experiments/2026-11-12_legacy_november-7-iteration-2-explicit-continuation-override-and.md)
and [canonical active program](codex_phase2_global_optimum.md#iteration-2-authorization-active-controls-and-measured-status).

Five of ten compact/ridge fits complete. Default compact is negative in full points and its
route-free LB interval crosses zero; baseline ridge .001 alone gives route-free headline
+.005112 [.001373,.009039] and LB+.007842 [.003175,.012859]. Wait for matched-ridge compact
controls and exact score replays. Frozen baseline slopes were already 25–29 versus compact 26–31;
a new norm explosion/collinearity cause is not established. All 25 completed folds converged;
these parameter diagnostics are not an adoption decision.

V4 production inventory 18391 was held before an attempt for a separate grid-boundary math
audit: integrated Gaussian P versus delta/floor-bin Q may prefer a wrong nearby ion. No v4
feature/efficacy result exists; preserve freeze1 and use a new physical-recipe namespace for
any accepted correction before production. This is not a demonstrated cause of the f9 failures.


Subsequent measured audit confirms the .01 Da centroid-delta target can reverse a true-versus-
nearby-rival preference under +/-1e-6 Da query jitter despite positive continuous likelihood
advantage. Same-native-width Gaussian Q removes that example flip; recipe v2 was authorized
before any quality output, retaining widths/grid/loss weights and requiring Q-tail capacity
accounting. Inventory 18391 and certificate 18393 were held before attempts. Version 1 stays
archived; neither full grid-origin invariance nor an f9 cause is established. Detailed audit
numbers and the versioned active recipe are in ABLATIONS and the canonical program.

Six of ten compact/ridge fits are complete. Added baseline route-free ridge .003 has headline
+.001194 [-.003751,.005989], LB+.005777 [.001075,.010893], despite negative pub/C3 and np/C3
cell intervals. Four stronger-ridge compact fits and exact score replays remain pending; this
is not evidence that compact features caused the ridge-control gain or a new adoption decision.


V4 A–D share the legacy v3_set EMA 5772 parent, whose historical split contents/held-out identity
remain unverified despite a checked split path. The corrected current roster does not repair
that provenance retrospectively. Treat results as matched continuation evidence under this
common limit; this is not a new launch block or a fresh independent holdout claim.


Restored-readout controls now complete: original-reference headline deltas full +.000517
[-.000086,.001297], route-free +.000361 [-.000063,.000969]; LB+.000328 [-.000150,.000938] /
+.000493 [-.000004,.001279]. Wrapper timers 398.778072/309.444764 s exclude initial binding
hashes and queue overhead. These are readout/reproduction/refit shifts; treatment fits remain
running, so no restored generator increment is available. All cells are in the Iteration 2 log.


All eight MAIN C3 fits now complete. Restored treatment versus original full headline is
+.015925 [.008538,.024405], LB+.006437 [.001088,.012097]; route-free headline+.013357
[.004411,.023185], LB+.005748 [-.000408,.012270]. Matched restored points are full
+.01540784/+.00610907 headline/LB and route-free +.01299565/+.00525477; matched CIs/cohort report
remain queued. Known-C3-only expansion, mixed-producer drift and refit/context differences make
this a conditional assay, not a deployable router test or isolated generator effect.

Fresh source 4130 all-C3 generation completed: M0 144,021 rows/1,136 queries versus M0+M1
183,697/1,142, budget 299, leader-wall sum 840.310 s/~5 GiB shared peaks. Union is not a strict
superset: 149 shared IKs have differing SMILES and 7,188 M0 metric candidates are displaced.
Source-aware scoring/cache qualification is pending; no new-policy MRR exists. Isotope audit
finds zero actual current exposure, while the generic future-input isotope-suppression hazard
still requires a separate versioned fix. Compact geometry confirms redundancy, not an identified
OOF-regression cause. Eight exact individual score replays passed; ensemble output is pending.
WS8 default-off fingerprint decay/dropout has 36 CPU checks, with GPU qualification pending.
All complete tables, timers, receipt paths and inference limits remain in the Iteration 2 log.


### 2026-11-07 — Iteration 2 matched reports, compact matrix and ensembles complete

Restored treatment-minus-control CIs now exist: full headline+.015408 [.008081,.023865],
LB+.006109 [.000649,.011965]; route-free headline+.012996 [.004087,.022753],
LB+.005255 [-.001042,.011645]. The current mixed-producer/known-C3 policy, overlapping reach
selection, nonnested seed/pool/ranker and unresolved f9 drift remain inference limits.
Old-truth-present C3 headline contributions are negative (-.000724 full/-.005740 route-free),
so new support and regressions coexist. This is not a deployable router or pure-generator test.

All ten compact/ridge fits/50 folds converged. Every stronger-ridge compact-minus-same-ridge-
baseline headline/LB interval spans zero; no compact increment is resolved. In contrast, the
specified five-member .2-each candidate-score ensemble has positive paired headline/LB CIs:
full+.005928 [.001377,.010757] / +.006713 [.000771,.012981]; route-free+.010027
[.004924,.015332] / +.010084 [.003917,.016479]. All ten individual score replays exactly
reproduce saved OOF RR before reranking the blend. This is a retained research candidate with
conditional intervals, not a deployment result or a new weight search.

Probe admission preserves exact original isomer-evaluation spectrum IDs while removing 882
metric-equivalent decoy rows; usable validation becomes 880 owners/2,981 spectra. Its 263,236-
owner cohort differs from v4's 260,552 complete positive+three-hard groups (2,684 excluded for
rival eligibility, common to A–D). Current admission/CPU tests do not measure objective quality;
legacy-parent provenance and unfinished GPU/cost/exposure qualification remain. All cells,
matched controls, source commands, timers and detailed limits are in the
[completed Iteration 2 log](../experiments/2026-11-12_legacy_november-7-iteration-2-completed-matched-c3-compact-matrix.md).
The measured .75 correlation is not a causal variance partition or evidence that 25% is due to
the noise gate.


Prerequisite completion is now actual: 18383 cohort admission passed, 18401 four compiled-BF16
FP/GraphTower CUDA tests passed in 62.06 s, and 18403 completed 512,508 x 384 raw spectrum inputs
in 33.888278 s. These are functional/cache receipts, not trained-objective effectiveness;
molecule cache, four head adaptations and matched ranking/mismatch readouts remain pending.
Separate Stage-2 serving integration has 177 pure checks/three GPU deselected, with CUDA
qualifications and exact full/route-free exports queued; no scientific auto-promotion or
Kaggle upload/submission occurred. V4 Gaussian-Q static certificate covers all eligible
acquisitions at <=7,113,120 edges/646,340 bins under 16M-edge capacity; full packing/GPU memory/
step cost remain unqualified. Fresh one-site 62-versus-66 reach still awaits fresh-policy MRR,
and the fixed-control-ranker diagnostic has no completed result in this evidence snapshot.


### 2026-11-07 — Fixed-ranker evidence, exact serving exports and packing defect

MAIN fixed-control theta/statistics replay is exact for all four policy/protocol cases, with
unchanged non-C3 evidence/RR. Full frozen-pool headline/LB intervals span zero; full refit-minus-
frozen headline is positive. Restored route-free instead has positive frozen increments:
headline+.011775 [.003426,.020706], LB+.005735 [.001669,.010085], while additional-refit intervals
span zero. This separates measured refit/context recipe contrasts, not pure generator causality
or removal of new-only producer drift. Full tables/source-bound artifacts are in ABLATIONS.

All four fresh M0/M01 matched readout reports completed; direct paired policy comparisons
remain queued. Additional reach 62→66 is not a superset or achieved ranking claim. Serving
qualification passed one readout/two graph-local CUDA tests; full/route-free baseline exports exactly
reproduce all five as-is/cleared scores and OOF RR on 1,371,319 rows/2,749 queries. This qualifies
export math, not new scientific selection, upstream release staging, full-chain accuracy or
Kaggle submission. Both WS9 raw-feature caches are complete; budget/loss audits and four-head
adaptation/effectiveness remain pending.

V4 packing failed IndexError at target-cell/bin indexing after 164/3,438 durable batches
(47.818828 s worker-session/52.94 s lease). Peak 28 GiB alone is not evidence of OOM; static capacity
bounds did not validate the index map. The versioned math repair is pending, 6A 18475 held without
an attempt, and no objective-quality inference follows. The weight-reading joint follow-up is
explicitly sequenced after Kaggle submission; that follow-up has not begun in this entry.


### 2026-11-07 — Fresh union unpromoted; loss-support premise corrected

Direct paired M01-minus-M0 policy comparisons are complete. Restored full headline −.002766
[-.006296,.000658]/LB−.000103[-.002413,.002379]; route-free headline −.006018
[-.010663,-.001708]/LB−.003204[-.007098,.000374]. No-readout contrasts are unresolved.
M01 is not promoted as tested; this does not generalize to all ring-walk chemistry.

Four-batch original-head audit assigns 90.11% of raw negative probability mass to owned slots
and 91.46% to same-formula slots; different formulas have 2.18% of total softmax mass despite
about 4,044 versus 14.86 owned negative slots. Negative counts did not establish formula
capacity domination or untrained isomers. This is finite-batch logit-gradient probability,
not parameter-gradient attribution or training efficacy. Head timing admission passed; the
matched two-epoch/3,984-update-per-arm exposure is frozen. The first quality attempt failed
before updates in a donated-buffer gradient diagnostic; its source/RNG-safe correction is
reviewed, GPU qualification and quality retry queued, no objective-quality result yet.

Versioned V4 geometry repair passed 19 math tests; clean packing is partial, not efficacy.
Old 6A never started and is archived/cancelled; its new freeze/shard are queued. Release
rehearsal preparation is queued, with no CSV/upload/submission completed. The weight-reading
joint follow-up remains after confirmed submission. Detailed tables, exact paths, charged
failure costs and current queued-versus-measured boundaries are in ABLATIONS.
