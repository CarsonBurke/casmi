# Phase 2/3 draft: forward evidence, one-site chimeras and inverse objectives

> **Iteration 2 authorization supersedes the original gate below.** On November 7 the user
> explicitly opened continuation in `cagents10891558`. Implementation and conditional C3
> evaluation have begun; the [dated Iteration 2 section](#iteration-2-authorization-active-controls-and-measured-status)
> is authoritative where it changes this earlier prospective design. Both f9 failures remain
> failures, not parity passes or a proven BF16 explanation. Pending work is not an efficacy result.

## Original prospective design, before the Iteration 2 override

Status, 2026-11-07: prospective design, not a frozen launch protocol or a global-optimum claim. The user
authorized continuation **after Phase 1's queued arms and synthesis are complete**. Until that
gate, only documentation and read-only inspection are allowed: no Phase 2/3 source changes,
shared-model changes, training, scoring or heavy preprocessing. Preserve Phase 1 artifacts and
lists. This draft incorporates read-only reviews by the forward, resume, inverse and chimera
workstream owners; it does not replace the [Phase 1 record](compute-efficient-redesign-2026-11-05.md).

Feature status at 19:46 UTC: all 22 feature-arm readouts and the selected fusion comparison
are complete, but the C3 producer/ranking follow-on is not. Both main and archived-reference
calibration probes failed the unchanged numerical envelope; heads were skipped and no chimera
ranking MRR exists. Thus the Phase 1 completion gate is still closed. See the
[feature synthesis and failure record](../../ABLATIONS.md#november-7-1946-utc-feature-program-complete-synthesis-and-calibration-decision)
and [durable paired results](refactor-poe-results-2026-11-06.json). This draft remains unimplemented.

Resource history: CleanRL `18294` was made exclusive at the user's request; overlapping CSLS
`18155` stopped (exit 143), retaining two converged folds as recovery state, not a complete OOF
result. `18294` has since ended; deferred resume `18298` was submitted at priority 0, max2,
<=15 min, after-terminal `18294`. A fresh read-only snapshot at 08:33:24 UTC on November 7
shows three active CleanRL jobs (`18300`/`18303`/`18304`), no active CASMI and pending CASMI at
priority 0. Recheck live leases before any launch; do not treat an old job ID as current or
change another workload's ownership. No CASMI overlap with a declared exclusive lease or queue
priority promotions. Every pending CASMI lease was subsequently set to max-parallel-runs=1,
priority 0 unchanged, so it cannot overlap a later CleanRL lease even if that lease permits3.
Standalone CPU fits are serialized. An explicitly bounded internal batch can use at most one
GPU and two heavy children inside its exclusive lease; this is not concurrent machine-wide
admission. All GPU/heavy CPU work uses mlq and <=15 min per invocation.
Later on November 7, the observed state was paused=True, two active CleanRL jobs (`18302`/`18306`),
no active CASMI and 15 pending CASMI jobs. This records a dated observed pause, not its cause
or the user's intent. A later snapshot at 18:48 UTC is unpaused: only CASMI `18266` runs at
priority 0/exclusive1 and CleanRL `18312` is queued at priority 11, with no overlap/promotions.
The 19:46 UTC snapshot was unpaused and empty; a later reference recovery probe ran and failed.
Recheck rather than treating any snapshot as permanent; do not change the queue or other workloads.
Use POLARS_MAX_THREADS=16 and the existing memory caps. No neural CPU/fp32/eager fallback,
multi-seed sweep or data outside PubChem, COCONUT, LOTUS and competition data.

## What the forward experiment can distinguish

The hypothesis is that a candidate may explain retained peaks while allocating excessive mass
to other physical ions, and that a condition-only noise gate plus explicit reverse-direction
evidence may improve isomer ordering. Several corrections constrain that hypothesis:

- Existing peak cross-entropy already penalizes allocation to unmatched items through its
  **spectrum-global softmax denominator**. A reverse loss is a different weighting/objective,
  not the first false-positive penalty. See `mixture_likelihood` in
  [forward/model.py](../../src/casmi/forward/model.py).
- Point Gaussian density has units 1/Da; cached `dens` is density relative to uniform. Neither
  is a probability mass for KL/JS. Latent item probabilities also differ from observable ion mass.
- The [collator](../../src/casmi/forward/data.py) keeps the top 128 peaks and normalizes
  intensity raised to power .5. Unretained bins are censored, not observed zero-intensity ions;
  these weights are not counts for a Poisson/hurdle likelihood.
- Aliased carriers, shifts and fragment formulas can describe the same physical peak. Splitting
  unmatched mass .6 into coincident .3+.3 leaves the spectrum unchanged but changes raw L2
  .36→.18, max .6→.3 and threshold/hurdle events. Raw total mass is invariant to exact splitting;
  raw L2/max/hurdle are not. Squaring one aggregate complement bucket adds no independent
  concentration ordering beyond total unmatched mass.

Retain the requested raw item total/L2/max/hurdle diagnostics with those labels. Primary controls
must also aggregate at shared measurement resolution before concentration penalties. Freeze
alias/bin definitions before measuring truth performance; do not treat an alias-sensitive win
as evidence of improved physical prediction.

## Observable-mass construction and controls

Use candidate-independent disjoint measurement bins over a declared acquisition range, with
complete outside/overflow accounting. For item probabilities pi and Gaussian measurements:

```text
Psignal[b] = sum_j pi[j] * (CDF(high[b]; mu[j], sigma[j]) - CDF(low[b]; mu[j], sigma[j]))
P[b]       = eps * U[b] + (1-eps) * Psignal[b]
U[b]       = bin_width[b] / declared_range
W[b]       = retained normalized sqrt-intensity assigned to bin b
W_eta[b]   = (1-eta) * W[b] + eta * U[b]
```

Choose finite-range normalization or explicit overflow bins and verify total mass, rather than
discarding tails. Freeze measurement offsets/widths and resolution for the initial contrasts.
Use a normalized acquisition-grounded background; a constant epsilon added to every bin changes
with grid size and is not that background. Calibrate eta/detection assumptions from eligible
training acquisitions only. Reverse KL against sparse W is infinite; negative JS and smoothed
negative reverse-KL are candidate ranking surrogates until censoring/detection is modeled.
Hurdle features need an explicit acquisition-specific detection/exposure model.

Evaluate common gate-free/fixed-eps diagnostics separately from a learned condition-only gate.
The common eps, eta and background calibration for a frozen diagnostic must be declared; do not
describe learned eps in the training arms as frozen. The precise C training loss (proposed
shared-bin JS versus a declared reverse-KL alternative), weights and gate-gradient policy remain
to be fixed before launch. Do not bundle several penalties and then attribute the result to one.

Use stable log-CDF/log-survival interval differences, log1mexp/expm1 and logsumexp. Naive CDF
subtraction loses tail mass. Validate tails, normalization, gradients and alias-splitting
invariance against numerical fixtures. Bound memory with tiled/sparse computation; any tail
approximation needs explicit mass/error accounting. No large candidate×grid allocation or
unmeasured claim of cheap full-shortlist execution.

The present no-item branch leaves mass eps<1. **Only future v4** should use uniform noise with
log_noise=0 and log_item=-inf for a real spectrum with no valid items, keeping padded dummies
inert. Apply this common numerical correction to A–D, retain the pre-v4 checkpoint as a
zero-update reference, and do not retrofit Phase 1's scorer or receipts.

## Four forward controls and gradient ownership

All four start from one declared parent checkpoint and identical shared weights, eligible
owners/acquisitions, holdouts, deterministic stream, common packing, optimizer/schedule and
completed positive exposure. The parent choice and exact exposure target await the audit below.

| arm | noise gate | generative objective | extra training objective |
|---|---|---|---|
| A | original glob+condition | continuation CE | none |
| B | condition only | same CE | none |
| C | condition only | same CE | one frozen mass-bin bidirectional objective |
| D | condition only | same as C | fixed hard-isomer ranking objective |

If library dropout .1 is used, use it in **all A–D**, with identical trained-unknown semantics.
Otherwise gate and library exposure are confounded in A→B. Report the unchanged parent
checkpoint separately; common v4 fixes/dropout are not silently attributed to B or C.

In D's **rank branch only**, detach the shared atom and global states immediately after the
molecule encoder and **before** pooling/cut/formula/fragment processing. Recompute the fragment
path from those detached states so ranking still trains frag_mlp, frag_proj, frag_set, FiLM
and item modules, with the intended condition/head gradients. Do not detach already-built
fragment states and thereby turn this into last-head-only training. Generative tower gradients
remain unchanged across A–D. Globally freezing all towers is a separate contrast.

Require module-level gradient checks: no rank gradient into the shared molecule encoder;
active requested fragment/head modules receive finite gradients. Preserve compiled BF16/CUDA
capture support; historical detached-tower attention-bias layout trouble is a qualification
test to solve, not a reason to fall back to eager. See
[forward/graph.py](../../src/casmi/forward/graph.py) and `fragment_states`.

Tower detachment does not remove shared head conflict. Historical forward/rank gradient
cosines near -.996/-.98/-.95 were measured for condition/item/fragment components in a prior
recipe ([ABLATIONS](../../ABLATIONS.md), October joint-rank entries); they do not predict D's
values. Measure per-loss module gradient norms/cosines on fixed training batches, held-out LL,
noise/fragment-count effects and inverse-miss rescues. Do not silently fork/freeze the requested
heads to avoid a negative result. Rank loss/temperature/weight and rival roster must be declared.

## Warmstart, exposure and exact session boundaries

Current [ForwardConfig](../../src/casmi/forward/model.py) rejects nonzero lib_dropout. Archived
library-dropout behavior also has a persistent train-derived lib_seen mask and unseen-library
remap to unknown; random masking alone is incomplete. A future explicit implementation must
train unknown through eligible acquisition dropout, initialize/migrate the mask without query
information, and audit unknown-row exposure. No ignored config fields or partial state loads.

The condition-only first linear layer changes from 2d inputs to d. Copying the condition block
and setting bias to old_bias + Wglob*fixed_training_mean is a declared initialization, not exact
function preservation for every molecule; zero-glob initialization is a different choice.
Bind the chosen train-only statistic/mapping and report zero-update score/gate shifts. Treat
new shapes/buffers explicitly. Historical best EMA checkpoints are weight-only warmstarts,
not complete optimizer/session resumes; use matched fresh optimizer/EMA/schedule states in A–D.
Do not relabel legacy missing holdout bindings as verified clean provenance.

Before freezing a training budget, inventory actual eligible positive owners, acquisitions,
packed batches/physical updates, fragments and ranking pairs per epoch; audit exclusions and
bounded compiled-GPU cost after the Phase 1 gate. Freeze a common completed update/exposure
target from that evidence, not an arbitrary epoch or minute count. Ranking negatives are an
explicit additional D exposure/cost. Never use undertraining from a deadline as a quality verdict.
Use the corrected identity exclusions, including held-out competitors, not just held-out positives;
the current hard-negative audit is `data/tmp/inverse_architecture/negative_identity_audit.json`.
Current split hashes matching that audit do not erase a legacy initializer's selection exposure.

Operational sessions may be shorter than the 15-minute hard cap (for example ~12 minutes with
checkpoint margin); this is not the scientific exposure budget. Preserve step/batches/epoch/
in_epoch/in_part, sampler plan, all RNG streams, optimizer/scheduler, EMA, culling state, best
selection and evaluations. Current [train.py](../../src/casmi/forward/train.py) checks its session
deadline after evaluation, so a long evaluation can overrun. Add a durable pending-evaluation
phase/cursor before it starts; finish pending validation/selection **before any next update**
after resume, preserving RNG. Chunk an evaluation if necessary and commit completion/best
state atomically. Verify uninterrupted versus boundary-resumed parameters, optimizer, EMA,
sample stream, evaluation outputs and selected checkpoint. Declare validation-only selection
or an endpoint EMA before inspecting outer ranking; the old FCP panel was itself selection data.

## Inverse regularization is a separate mechanism

The mined8x fp_weight table is (7168,2048), 14,680,064 parameters: **38.66% of the full model,
60.43% of the molecule tower**, not 92%. It deliberately remains with AdamW; current actual
weight decay is zero because only nn.Linear weights enter decay groups. Existing dropout .1
acts after hidden activations, not on input fingerprint bits. These are regularization
hypotheses, not proof that the table causes the training-proximity association. Sources:
[inverse/model.py](../../src/casmi/inverse/model.py),
[training.py](../../src/casmi/training.py), [optim.py](../../src/casmi/optim.py).

Do not blindly move this (in,out) table into NorMuon, whose row moments/scaling assume (out,in),
or replace it with nn.Linear and silently change layout, initialization, keys and optimizer
membership. If pursued, isolate an identity-specific AdamW decay override and training-only
input-count dropout before its GEMM as separate matched contrasts; coefficients/exposure are
unresolved. Preserve the mined-negative recipe rather than dropping unsupported historical
config fields. Holdouts, negative universe and eligible acquisitions must match. New trained
weights invalidate both molecular and spectrum embedding/CSLS caches; inference library-unknown
policy remains matched. Do not bundle an inverse change into A–D's causal contrasts.

## Fresh one-site chimera comparison

The frozen and fresh Phase 1 M0 artifacts reproduce **62/156** absent A3 pub/C3 truths with
the same recovered query IDs; 65/156 is unreproduced. A read-only screen of the already
collapsed same-anchor∪adjacent-ring-walk table gives 66/156 at IK-dedup budget 299 (v12 58/137).
That is provisional artifact-policy evidence, not a fresh metric-before-budget result. Most
parts chose the first SMILES/key across all mechanisms; among 37,834 inspected one-site rows
in v12 pub/C3 and A3 pub/np absent scopes, 1,891 off-budget metric keys are null. This is not
an all-e180 count. Sources: `data/tmp/refactor_20261106/chimera/{report.json,reach.csv,
truths.parquet,candidates.parquet}` and fresh `chimera_c3/provenance.parquet`.

After the gate, regenerate M0 and M0∪M1 from allowed **one-site routes only**, preserving full
seed/cut/substituent/anchor/route provenance. M0 uses existing substituted anchors; M1 is one
adjacent aromatic-bond walk to a replaceable H, not arbitrary meta/para placement. Keep <=16-heavy-
atom groups, local/vocabulary/analog sources, measured-mass 10 ppm and top-two candidate-predicted
formula filters matched. Compute uniform metric keys and deduplicate **before** the 299 budget;
retain route records rather than collapsing them through another mechanism's representative.

Freeze canonical representative/tie rules, old-shortlist overlap removal order, K5/10/20 prefix
versus regenerated-local-pool policy and any physical admission pre-ranker before truth readout.
Compare fresh M0 versus fresh union under the same identity/admission policy; separately show
the fresh-M0 versus frozen 62 difference. A proposed default is a frozen top20 generation prefix,
representative choice by minimum allowed seed rank/SMILES, and admission ties by seed rank/IK;
these distinct choices are not yet frozen. Report
IK and metric reach, incremental recovered identities, costs and all-query displacement. Score
old/new candidates with matched producers; keep generator delta separate from model/precision
shifts. The all-C3-only simulation remains a conditional policy, not a deployable class oracle.

## Workstream 9: owned InfoNCE, differentiable CSLS and static masked SIGReg

This is the user's Phase 3 addendum, under the same Phase 1/CleanRL gates. Future implementation
targets [inverse/model.py](../../src/casmi/inverse/model.py) and
[inverse/train.py](../../src/casmi/inverse/train.py), plus new
`src/casmi/studies/sigreg_infonce_probe.py` and `tests/test_sigreg_infonce.py`. Required fields
in InverseTrainConfig and/or InverseConfig are:

| field | type | default | enabled meaning |
|---|---|---:|---|
| iso_infonce_weight | float | 0.0 | auxiliary owned B×C CE |
| csls_alpha | float | 0.0 | subtract differentiable column hubness before both CEs |
| csls_topk | int | 0 | 0=valid off-diagonal mean; positive=finite top-K mean |
| sigreg_weight | float | 0.0 | masked SIGReg on specified raw/residual features |

The existing B×M global CE **already contains each owner's valid isomer negatives**. Owned CE
changes their relative probability/gradient weight; it does not introduce them for the first
time. Partition owned-same-formula, other-owner-same-formula and different-formula probability/
gradient mass; other-owner is not synonymous with different-formula. Parameter VJP norms and
cancellations are not negative-count fractions or a causal capacity decomposition. The claimed
80%-capacity/79%-entropy causal decomposition is unproved.
Keep static B×C shape but mask invalid, different-formula and metric-equivalent alternatives,
retaining positive slot0. C also contains FOREIGN slots, so ownership alone is not an isomer
mask. Formula metadata needs optional batch fields: current InverseShape does not retain it;
the zero-default layout must stay unchanged. Rows without eligible isomer negatives contribute
zero; make their logits benign and finite **before** CE, not only with a where afterward.
Its optional d_iso is the last 384 of 512 or the full 512, normalized/scale
semantics declared. Reuse the existing scale or create log_scale_iso **only when enabled**.

For each finite raw logit column m, derive owner(m)=floor(m/C), with dummy M-1 invalid. Hub
references must be **counted spectra**: spec_valid & mol_valid[b*C], not spec_valid alone.
Exclude that anchor spectrum for every owned slot and all metric-equivalent target rows.
Compute the hub before the global -inf exclusion mask; subtract alpha*hub before **both** global
B×M CE and owned B×C CE. For a separate subspace/scale, compute its hub in those same units.
Mean/top-K gradients must flow. Top-K counts only finite eligible references. Empty-reference
cases require a declared whole-row/batch raw fallback or auxiliary skip, with coverage counts;
never correct positives while leaving comparable decoys in raw units.

At alpha=1, adding column bias g[m] also adds g[m] to a nonempty off-diagonal mean/top-K hub,
so the corrected loss is invariant and its gradient to that additive g is zero. Test both
properties only where all active weighted rows are corrected. Raw fallback rows/batches keep
the raw CE/gradient and must not be included in an unconditional zero-g-gradient assertion.
These properties do not erase a legacy learned g or establish unbiased **raw** inference.
Report both baseline and every treatment in raw and fixed-training-reference-corrected inference,
with reference binding,
coverage and mismatch-bias diagnostics; new weights require newly encoded reference features.

Use SIGReg with 256 random slices on standardized **pre-normalized** spec_raw and mol_raw and
on standardized within-formula-centered owned residuals. Current outputs expose normalized
embeddings, so raw-state access must be explicit; normalized caches cannot recover lost raw
norms. A cached-feature-head probe instead defines its new heads' pre-normalization outputs.
Keep tensor shapes static: no boolean-index compaction inside capture. Define standardization
explicitly before launch: fixed train-only moments versus per-batch moment normalization changes
what SIGReg penalizes; neither it nor covariance whitening is cosmetic preprocessing. Compute
all calibration/reporting moments and ECF cos/sin means with validity/role weights.
Use where to mask invalid values before projection/moments (0*NaN is unsafe); zeroing invalid
vectors and then taking an unweighted mean wrongly adds observations at zero.
Declare residual pooling/owner weights, effective sample scaling and aggregation of the three
terms. The proposed three terms are spec_raw, mol_raw and pooled owned-molecule residuals,
averaged before multiplying by .05; this aggregation is not yet frozen. Empty/insufficient
groups need finite, mask-consistent behavior without fake samples. Do not skip n>=2 constant
groups based on learned variance: collapse could evade the penalty. Exactly collapsed features
can nevertheless have stationary gradients, so SIGReg is not an anti-collapse guarantee.
One spectrum per owner cannot produce spectrum residuals by replication. A separate spectrum-
formula residual term would need >=2 distinct valid spectra and an explicit fourth-term decision.
Preserve fresh random directions under CUDA graph replay and exact RNG restoration. Enabled
SIGReg draws can otherwise advance the default dropout stream: a dedicated generator needs
explicit CUDA graph registration and checkpoint state. Without it, do not claim identical
stochastic trajectories across conditions merely because the data stream/seed matches.

The existing SIGReg is in inverse/pretrain.py, which already imports inverse/train.py; a direct
top-level train→pretrain import would cycle. A lightweight import-neutral shared regularizer is
the proposed integration, preserving pretraining behavior. With all four defaults zero, old
checkpoint keys, RNG consumption, outputs, gradients and existing tests must be exactly unchanged:
do not register a new learned scale/buffers or run auxiliary random draws on the disabled path.
Keep that legacy loss branch verbatim; new masks/finite-row handling apply only when enabled.
Test exact disabled-source equivalence on the same original neural inputs/shapes; an identity
adapter on quantized unit caches need not reproduce the native checkpoint bitwise.
Request raw states explicitly in training; default spec.encode/molecules scorer interfaces must
retain their two-/three-tuple contracts even for a SIGReg-enabled checkpoint. Create any optional
scale before optimizer/EMA/capture, encode its presence in model config, and never inject it
after optimizer restoration. Normalize absent new config fields to known zero defaults without
silently dropping other unsupported historical fields; include strict shape comparisons if
optional batch metadata adds fields. Keep existing statistics indices/length unchanged when
disabled and append auxiliary statistics only on enabled paths.

The requested four **cumulative configurations** start independently from identical parent/head
weights, optimizer state and data stream; they do not inherit extra training from preceding rows.
The global baseline also adapts heads at the matched exposure; retain a separate zero-update
parent anchor in raw/corrected scoring. Existing encoder selection makes this conditional
validation, not a fresh outer test.

| probe | iso weight | CSLS alpha / top-K | SIGReg weight |
|---|---:|---:|---:|
| global baseline | 0 | 0 / 0 | 0 |
| + owned InfoNCE | 1 | 0 / 0 | 0 |
| + differentiable CSLS | 1 | 1 / 32 | 0 |
| + SIGReg | 1 | 1 / 32 | .05 |

Use v3_mined8x initialization or explicitly bound cached-feature heads; freeze dataset, projection
head/subspace and common completed exposure after the audit. Current p3 unit-vector caches have
no original validation spectra, and the A3 molecule cache covers only 532/263,248 training positives;
no raw 384-d spectrum/256-d graph head inputs were found. A faithful v3 projection-head probe needs
fresh bound extraction after the gate. A unit-cache adapter is a different conditional probe;
do not present it as recovery of the original heads or raw norms. Verify checkpoint hashes and
conditioning/holdouts, not cache filenames, and intersect caches with the actual eligible owner/
negative/exclusion manifest. Target **total GPU extraction/qualification plus all four matched
head adaptations/evaluations under 10 minutes**, hard limit 15 per invocation. Report setup,
extraction, adaptation and evaluation separately and cumulatively; preparation is not free.
If that complete target is infeasible, report feasibility rather than an undertrained quality
verdict. This does not benchmark full inverse retraining. No probe/test job or source implementation runs now.

Report val_mrr and val_hard_mrr with their preserved roster/tie definitions, plus the
mismatched-spectrum OWNER-versus-DECOY win rate (diagnostic
null target .5; the legacy ~.67 claim must be remeasured). Use frozen same-formula, molecular-size
and acquisition-matched swaps with coverage/identity exclusions, not arbitrary foreign spectra
whose formula mismatch itself changes difficulty. Report raw/corrected inference and gradients,
not only the easier training loss. The requested normalized singular participation is
`(sum(singular_values))^2 / (D * sum(singular_values^2))`; it is not causal feature entropy.
A centered C-item group has rank<=C-1, so its D-normalized ceiling is min(D,C-1)/D. A centered
N-row spectrum batch likewise has ceiling min(D,N-1)/D; fixed-stat uncentered matrices have a
different rank bound, so report the metric's centering policy. Pooled residuals have ceiling
min(D,sum_groups(C_valid-1))/D. Keep the requested singular-value formula distinct from covariance
participation or exp(entropy). Report ceilings/group sizes instead of calling unavoidable low
participation acquisition memorization.

There is also an architectural ceiling: current v3_mined8x raw heads are spec384→512 and
graph-mol256→512 after LayerNorm. Centered pre-L2 linear-head outputs have rank at most
383/255 from those affine constraints, before sample/group limits; per-feature scaling does
not restore missing rank. Full512 isotropic covariance is therefore unattainable for those
frozen heads. SIGReg pressure can still be tested, but its residual floor is not proof of
learning failure. Label raw versus unit-normalized statistics separately (normalization/bias
can change affine span); do not silently widen the model or whiten away this constraint.
Combined raw rank ceilings are min(N_spec_valid-1,383,D), min(N_mol_valid-1,255,D), and
min(sum_groups(n_i-1),255,D) for pooled owned-molecule residuals. Divide by D for the requested
participation ceiling. Even a linear adapter on old unit caches retains its input span bound;
a nonlinear higher-rank adapter would be a different declared architecture/probe.

Write the complete report to `data/tmp/refactor_20261106/sigreg_infonce_report.json` and
ABLATIONS.md. Tests must cover all-zero legacy equivalence; owner/equivalence/finite hub masks;
alpha=1 column-shift invariance and zero g-gradient for nonempty references; masked/padding
equivalence; static CUDA graph loss/regularizer operation and fresh-RNG replay. Match the same
holdout/exposure/session rules as above. Mismatch balance or isotropy alone is not a causal
proof or a substitute for held-out ranking and both PoE protocols.

## Evidence and launch checklist

Before launch, resolve parent/binding and library migration, actual common exposure/packing,
bin/range/overflow and stable-CDF implementation, background/censoring calibration, C/D losses
and weights, selection endpoint and session/evaluation restoration, inverse-arm scope, and the
fresh chimera admission rules, and WS9's masks/subspace/reference/regularizer aggregation and
probe exposure. Bound instrumentation to input/identity/parameter inventories,
numerical probability/alias tests, gradient ownership/conflict checks and exact resume contracts;
GPU or heavy CPU instrumentation itself goes through mlq only after the gate. No quality
claim comes from these functional checks, and no shared source changes are made beforehand.

Freeze candidate/query lists and report standalone expected-tie RR@25/top-1, within-formula
novelty/cell rescues and calibrated-spectrum controls, including same-formula spectrum swaps.
Every new Stage 2 extra covers the entire frozen shortlist, unique keys, finite scores and
query-neutral unsupported values, with higher=better orientation and no rank-dependent masks.
Run both full and route-free PoE protocols; compare to both original mandatory references and
the finalized Phase 1 synthesis using paired 2,000-draw 90% intervals for headline/LB mix and
cells. Expanded-pool chimera needs matched control/treatment plus original-reference shifts.
Preserve model/negative/selection exposure scope; intervals are conditional and unadjusted for
program selection. No Phase 2/3 gain, launch decision or completed experiment is asserted here.

## Iteration 2: authorization, active controls and measured status

Recorded November 7 after explicit user directive `cagents10891558`. The prior completion gate
is open: current mixed-producer heads and eight C3 control/treatment fits are authorized despite
f9 failure, as are the compact/ridge investigation, fresh one-site union, WS9 implementation/
probe and additive forward v4 work. This overrides the earlier wait-for-Phase-1 restriction;
it does not erase either calibration failure, relax the numerical envelope or prove a BF16 cause.
Matched readout controls cannot remove drift carried only by new-candidate scorer values.
Shared Phase 1 forward/Poe sources stay untouched for receipts; forward work is versioned in
`forward/v4*`. WS9's authorized inverse-core changes retain the tested default-off contracts.

Current resource authorization is default priority with no boosts, <=15-minute invocations,
GPU jobs declaring max-parallel-runs=1 and at most two heavy CPU jobs, with declared 28G scopes
and bounded threads. External exclusive jobs retain their ownership and priorities; no general
absence-of-meta-workloads rule is added.
Historical queue snapshots above are not permanent state. This document update changes no queue,
model or measured input.

### Active forward controls; exposure proposal still audit-dependent

All A–D use parent `runs/forward/v3_set/best.pt`, common library dropout .1 with trained-unknown
semantics, the common no-item uniform fix and frozen measurement offsets/widths. A retains the
legacy glob+condition gate. B uses condition only, copying the condition block and old bias with
zero global contribution; C/D share that initialization. These common changes and zero-update
shifts remain distinct from a bidirectional or ranking effect.

C adds gate-free shared-bin JS with eta=.02 and weight .1, plus weight .1 on the integrated
per-unobserved-physical-bin softplus surrogate:

```text
sum_unobserved_bins P[b] * softplus((log(P[b]+1e-12) - log(.01)) / .5)
```

The shared mass grid is .01 Da; sparse Gaussian CDF integration uses +/-8 sigma and finite-range
normalization. Bin/background/tail accounting stays explicit. Data uses all stored support
(up to 512 peaks); storage/detection censoring remains, so unobserved bins are not confirmed
chemical absences and this hurdle is not a proper count/detection likelihood. Alias-sensitive
raw item diagnostics remain separate. D adds fixed ranking CE weight 1/temperature 1, with
rank-only atom/global detachment before the trainable fragment path; generative tower gradients
remain unchanged. Do not reinterpret it as last-head-only or globally frozen-tower training.

The pre-quality exposure proposal is two complete eligible-owner passes, one acquisition per
owner/pass from a deterministic stream. With N eligible owners: warmup=max(1,ceil(.1*N)), then
cosine to min-lr fraction .05 at 2*N; evaluate every ceil(.5*N), select endpoint EMA, with EMA
smoothing horizon .5 owner-pass and matched parent optimizer recipe. These are owner-exposure
units, not silently optimizer-step counts. Exact conversion to physical batches, decay/EMA and
session/evaluation state remains **unfrozen until N, packing and step cost are audited**.
Incomplete sessions are not efficacy evidence.

Pilot 18366 failed after 311 s when an atomic batch needed about 2.172M edges beyond a 2M capacity;
no owner was removed to make it fit. The observed roster was 260,552 owners/3,438 logical batches,
not a completed training run or a frozen capacity-qualified budget. Revise capacity and complete
the bounded CPU/GPU cost audit before training. New v4 modules are implementation work in progress;
no A–D effectiveness result is claimed.

### Compact/ridge investigation and new C3 comparisons

The compact arm adds four columns to the existing PoE base: gf_ll_80, v3_ll,
inv_csls_top32_scaled and .6*z_q(gf_ll_80)+.4*z_q(v3_ll). The blend is dependent, not orthogonal.
Compare global ridge 1e-5/.001/.003 to no-extra controls at the same ridge (reuse frozen default
controls); changing global ridge affects the base too. OOF ensembles combine candidate scores
before reranking, not reciprocal ranks. Complete matched-ridge/ensemble outcomes are pending;
partial completed cases are logged in ABLATIONS, not adopted as a finished recipe.

Current no-readout C3 comparison is measured, conditionally: treatment-control full headline
+.012212 [.006302, .018387], LB+.004343 [.000525, .008084]; route-free headline-.000716
[-.010866, .009290], LB-.006844 [-.017979, .002516]. This combines pool, refit and new-only scorer
effects under the explicit waiver, not pure generator causality. Of 263 newly reached queries,
only 63 np/pub carry positive headline weight: 60/full and 55/route-free have positive OOF RR;
199/200 and 193/200 e180 rescues contribute zero headline/LB mass. Restored heads completed
in 26.275332 s and preparation in 29.992266 s; old non-readout values and null/non-C3 policy are
preserved, but raw readout/context shifts remain. The restored four-fit comparison is pending.
See the [dated Iteration 2 record](../../ABLATIONS.md#november-7-iteration-2-explicit-continuation-override-and-first-outcomes)
for all cells, mandatory original-reference comparisons and weighted cohorts.

Fresh one-site metric-before-budget reach is also measured. A3 pub M0 K20 stays 62/156 and its
fresh M0+M1 union reaches 66/156, with median candidates 89→115 and no lost recovered query.
V12 K20 is 55→58/137. The old 65 claim remains unreproduced; new 66 is a distinct union outcome.
Uniform metric keys, old IK/metric removal before 299 and full allowed one-site provenance now
replace the earlier collapsed-policy screen for this producer. This is reach, not model MRR;
full C3 union generation/scoring remains a follow-on.

### WS9 implementation qualification versus effectiveness

WS9 core is implemented: four defaults remain zero; shared temperature adds no new parameter;
both global/owned corrections are differentiable, mask/formula/identity-aware, and the three
static masked SIGReg terms are averaged with effective counts. The old unweighted pretraining
path is retained. Twenty-two CPU tests and two actual compiled-BF16 FP/GraphTower CUDA-capture
tests passed (18360, 53.69 s). These are functional/default-off contracts, not proof of ranking,
mismatch balance or semantic capacity recovery. Corrected cohort preparation/admission 18382/
18383 and the four-condition probe are pending; no val_mrr/val_hard_mrr gain is claimed.
All remaining uncertainty, fresh-reference conditioning and exact-resume requirements in the
original design still apply unless explicitly superseded here.

### Pre-production physical audit: v4 freeze1 on hold

Before any v4 production-quality run, inventory 18391 was held before its first attempt.
The mathematical red-team concern is specific: integrated Gaussian P versus delta/floor-bin
observed Q on a .01 Da grid can favor a wrong nearby ion across an arbitrary boundary
(toy ions 100.0/100.002 with query 100+/-1e-6). The subsequently completed pure-math comparison and authorized recipe v2 are recorded below. No v4 GPU
feature or efficacy result exists. Preserve physical recipe freeze1; any accepted correction
needs a new physical-recipe namespace before production, not post-quality tuning. This issue
does not explain the separate historical f9 failures. The resource/capacity failure also still
requires resolution before the exposure proposal is frozen.


### Physical recipe v2: Gaussian observed target, authorized before quality

The completed `data/tmp/forward_v4_20261107/bin_phase_audit.json` confirms the boundary
counterexample under frozen native sigma=.000992539 Da at m/z 100: continuous true-ion
advantage stays +2.032211/+2.028150 nats across query 100+/-1e-6, while centroid-delta negative-JS
advantage flips +.420507 to -.205309 (negative reverse KL +7.182451 to -6.007229).
Integrating a candidate-independent Gaussian observed Q at the same fixed sigma gives positive
JS advantages +.173628/+.173213 and reverse-KL +.588380/+.586842 in this example.

Physical recipe v2 was authorized under the user directive before any production-quality output:
Gaussian Q replaces
the centroid delta, with the same frozen widths, .01 Da grid, eta .02, loss weights, native
parent and finite +/-8-sigma integration. Use a new source version/namespace; preserve version 1
and the audit. The corrected capacity certificate must include Q-tail cells. Inventory 18391
and atomic certificate 18393 were held before attempts. No v4 GPU training or feature-efficacy
result exists. This repair removes the demonstrated flip, without claiming complete grid-origin
invariance, a true censored likelihood or an explanation of f9. Packing/cost and exact owner-
exposure conversion still need qualification before the two-pass proposal is frozen.

Six of ten compact/ridge fits now complete: baseline route-free ridge .003 has headline
+.001194 [-.003751,.005989] and LB+.005777 [.001075,.010893], with negative pub/C3 and np/C3
cell intervals. This joins the earlier positive ridge .001 control, not a compact-feature gain.
The remaining four strong-ridge compact fits and exact score replays are pending; all cell
readouts and actual subprocess timers are in the dated ABLATIONS record. No adoption follows
from these partial results.


### Common parent provenance limit

The v4 pilot's `require_kept_from` warning confirms parent v3_set EMA 5772 predates split-content
bindings: the split path was checked, but historical split contents/held-out identity are
unverified. Current corrected roster/exclusions do not prove this parent was held-out blind.
A–D share that legacy parent and may proceed as the user-authorized matched continuation assay;
this is a common inference limit, not a fresh independent holdout claim or an additional block.


Restored C3 readout controls are now measured against the original systems: full headline
+.000517 [-.000086,.001297], LB+.000328 [-.000150,.000938]; route-free headline+.000361
[-.000063,.000969], LB+.000493 [-.000004,.001279]. Treatment fits are still running. These
control shifts quantify rebuilding/refitting on the original candidate pool, not a generator
increment or an isolated precision cause. Actual all-cell receipts/timers are linked in ABLATIONS.


### Further measured status: restored treatments and fresh all-C3 generation

All eight MAIN fits complete. Restored treatment versus original full headline/LB deltas are
+.015925 [.008538,.024405] / +.006437 [.001088,.012097]; route-free +.013357 [.004411,.023185] /
+.005748 [-.000408,.012270]. Matched restored points are full +.01540784/+.00610907 and
route-free +.01299565/+.00525477; exact matched bootstrap/cohort report remains queued. These
assays expand only known C3 queries; all-query expansion and a deployable router are untested.
The f9 failures and mixed-producer/new-only drift caveat remain, not a pure generator claim.

Fresh source 4130 all-C3 generation is complete under uniform metric-before-budget policy:
M0 144,021 rows/1,136 queries; M0+M1 183,697/1,142. The policies compete under budget and choose
representatives differently: 7,188 M0 metric candidates are displaced, 149 shared IKs have
different SMILES. Do not assume a candidate superset despite no lost absent-pub reach. The
191,059 physical union needs only 48,807 novel NN rows after exact CORE reuse, but source-aware
cache/scorer qualification is pending and fresh-policy ranking has not been measured.
Current isotope exposure is zero; a generic future-input isotope-safe generator fix must be
versioned separately rather than altering frozen receipts.

Compact geometry is redundant but full rank in the measured pre-spline row scope; it does not
identify a Hessian or generalization cause. Eight exact individual OOF score replays passed in
the actual iter2 directory, without an ensemble result yet. WS8 default-off fingerprint decay/
dropout core passed 36 CPU tests; GPU qualification is pending. See the dated ABLATIONS record
for complete source paths, all cells and actual timers. No new efficacy is inferred from these
implementation tests.
