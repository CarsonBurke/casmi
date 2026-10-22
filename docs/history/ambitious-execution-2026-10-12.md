# Proposal support, measured conditioning and complementary evidence

Status: active design and implementation, 2026-10-12. User authorized ambitious team execution,
then specified intellectual optimization while the shared GPU is saturated, including actual code.
Existing frozen baseline jobs retain their inputs and scheduling. This is an implementation and
decision protocol; it does not claim trained quality or freeze an unpriced architecture campaign.

Evidence basis: [two-day review](run-review-2026-10-12/review.md),
[validation contract](../validation.md), [generator protocol](v13-generator-plan.md),
[baseline protocol](v13-baseline-protocol.md), [FCP transfer](fcp-transfer-2026-10-12.md).

## The system we are trying to improve

Distinguish three objects:

1. A proposal distribution supplies diverse, formula-compatible molecular identities.
2. Candidate-conditioned spectral evidence distinguishes those identities.
3. A calibrated decision rule selects metric-equivalent identities under a declared candidate policy.

They can share representations without being independent evidence factors. The proposed molecular
embedding posterior is a proposal mechanism, not an extra likelihood to multiply into forward scores.
Current forward weighted peak density is not a full peak-count/detection likelihood. Existing W1
readout already uses discriminative listwise training; simply adding that objective is not a new idea.

The key decomposition is truth presence -> chemistry-valid decoded support -> proposal retention ->
stage-1 shortlist -> final rank. Proposal improvements can reduce final MRR by changing rival sets and
ranker inputs. Conversely, a lower aggregate proposal recall can add useful identities absent from edits.
Track actual query IDs and rescue/loss mechanisms at each boundary, not just a headline.

## Work ownership and sequencing

| Track | Concrete implementation | Immediate question | Dependency for expensive work |
|---|---|---|---|
| G1 | Raw sampling/beam result API and structure-level accounting | Is truth decoded then discarded by max-string scoring? | CPU semantic parity, frozen CUDA decoding parity |
| G2 | Fixed-context development diagnostic | Does measured/clean gap persist with identical production relatives? | G1, exact context/identity manifest, prepared full-shape correctness |
| G3 | Analytically normalized multimodal spherical proposal module | Can measured supervision express uncertainty without a point-average bottleneck? | Mathematical checks, compiled BF16 GPU proof, audited paired-data preparation and full training recipe |
| F1 | Gate-free peak export and compiled nested readout bridge | Do selected FCP recipes add useful evidence after W1 fusion? | Output-definition parity, frozen lists/folds, full-shape performance proof |
| F2 | Five-system paired transfer runner | Replacement versus addition, compared with fresh matched W1 | F1, exact archive/feature/readout bindings and priced full protocol |
| R | Cross-track review and execution manifest | Do implementations isolate the intended mechanism? | Independent code/science review before submissions |

Workers own separate modules; live frozen source is never modified. All GPU work uses mlq at normal
priority/max-parallel-runs 1 unless there is an explicit later priority instruction. Profiling retains
the two-minute hard limit; compilation/preparation is a separate stage. No neural CPU execution or
eager/FP32 model fallback. BF16 neural operations and FP32 stable probability/reduction arithmetic
are different requirements. Mathematical helper tests may execute on CPU.

The first expensive commitment is correctness, not new training. G2 is prepared as a resumable
development diagnostic; it is not automatically a four-cell multi-hour grid. G3 is an untrained
prototype until the measured population, objective, price and full recipe are frozen. F2 satisfies an
existing transfer obligation but its bridge must be proven before scoring or fitting.

## G1: distinguish sequence selection from molecular support

Current sample512 -> beam/sample union512 -> fixed inverse reranking can lose truth before the
spectral gate. The inverse checkpoint also produced the conditioning representation; reranking is
separate from generator log probability, not independent representation evidence.

Retain all sampled sequences and their constrained-decoding log probabilities, including incomplete
or invalid outcomes. Beam decoding returns finite EOS continuations archived across positions,
including EOS continuations not selected into the live beam; it is not a final-frontier-only API.
Discarded non-EOS branches remain unavailable. Chemistry validation labels exact formula and
metric-equivalent identity. Record:

- Number of draws, terminated sequences, valid-formula draws and unique valid strings/metric keys.
- Draw multiplicity by metric key; maximum sequence score; log-sum-exp over distinct observed strings.
- Truth survival in raw support, legacy sample512, legacy union512 and alternative equal-size selectors.
- Scoring/chemistry/storage costs and unsupported cases, with all frozen identities in denominators.

Sample frequency estimates the actual constrained, temperature-dependent sampling law. Distinct-string
log-sum-exp captures observed probability mass, not complete molecular probability. Summing probability
again for repeated occurrences double-counts a string. Beam counts are not sampling frequencies.
Legacy selection output must retain its exact scoring/tie behavior so the scientific intervention is
accounting first, with alternative selection reported separately. Raw products cannot be reconstructed
from existing selected-key Parquet; a new source-bound diagnostic is required.

Prediction: if selection is a material bottleneck, raw metric-key truth support exceeds retained
support, and alternative spectral selection recovers some losses at acceptable total cost. If raw and
retained truth support coincide, selection is not that population's main bottleneck. A frequency gain
alone can still reflect different molecular priors; final spectral rank and displacement remain needed.

## G2: the smallest useful production-context contrast

Required cells use the same selected checkpoint and all 436 development identities, eight unsupported
cases included. Formula is known. The measured anchor is the first eligible acquisition, matching the
earlier development diagnostic; it is not production multi-acquisition aggregation. Retrieve relatives
once using the production retrieval algorithm over the declared development universe: full corpus,
corpus-excluded/empty-key rows and all validation metric identities removed. This is not the B1
per-query novelty-pruned universe. Freeze relative identities, order, scores, tokens and
embeddings. Compare:

1. Measured condition plus frozen measured-retrieved relatives.
2. Clean truth molecular embedding plus those identical relatives.

Use the same full production decoding budget: 4,096 sample draws, beam width 512, then declared
512-key selection. Pair the sampling streams by query/cell, but do not mistake shared randomness for
identical resulting trajectories. Retain G1 readouts. Optional empty-context cells require an explicit
additional cost/identifiability decision; the historical 83-identity no-context prefix is not a completed
factorial. Changing relative scores under clean conditioning would confound the intervention.

This is an oracle intervention on a frozen decoder. It does not distinguish information lost in the
encoder, acquisition ambiguity, mismatched corruption, or decoder conditioning capacity. Its purpose
is to decide whether a direct-condition problem remains after production context. Further tests can
separate retrieval-bank policy, spectrum swaps and measured/synthetic condition distributions.

Selection stays on development, not B1/B2. B1 baseline proceeds separately. Formula-driven full-stack
results need actual formula accuracy in the pruned universe, reach conditional on correct formula,
wrong-formula opportunity loss and displacement. Historical 97–99% formula accuracy is not evidence
for the new universe.

## G3: a measured-conditioning distribution, not a point repair

For unit donor molecular embedding g and measured embedding f with cosine c:

```text
r = f - g
g dot r = c - 1
||r||² = 2(1-c)
```

For an unrelated unit target u whose dot product with r is approximately zero, normalizing u+r yields
cosine with u approximately 1/sqrt(3-2c). This stylized calculation predicts cleaner transferred
conditions without assuming the empirical embeddings are isotropic. Actual anisotropy and population
weights matter; observed mismatch does not establish its causal share of generation errors.

Tangent transport is a useful geometric control, not a settled fix. It preserves angular error while
potentially rotating chemistry/acquisition-correlated directions away. A proper measured-conditioning
proposal instead learns q(g(M) | f(S), formula, acquisition) with multiple modes. The initial prototype
uses power-spherical components with analytic normalization to avoid high-dimensional Bessel-function
approximations. Mixture weights and concentration are learned; missing acquisition fields are masked.

Training labels must come from eligible measured training identities, exclude validation/recent and
global B1 exposure masks by metric-equivalent identity, and bind all initializers/data. Current prepared
conditions contain validation/calibration, not a usable measured-training table. No fit to the small
validation table is an eligible shortcut. Exact eligible paired counts are a required preparation result.

Observed molecular-embedding NLL is a proper distribution objective, but can reward concentration around
finite labels without improving molecular decoding or generalization. Use held-out identity likelihood,
neighborhood/retrieval coverage, mode utilization and decoded metric-key reach together. Samples may
leave the decoder's trained manifold; latent density quality is not sufficient.

If decoder supervision is added, the intended objective is a marginal, not mean per-mode loss:

```text
loss = -log E_z[p_decoder(target identity | z, formula, relatives)]
```

Mean_z[-log p_decoder(target | z)] pressures every mode to explain each observed truth and can erase
specialization. Finite Monte Carlo log-marginal estimates are biased and sample-sensitive; mode-point
likelihoods are not within-mode integrals. Randomized SMILES need identity probability accounting too.
The existing decoder's synthetic mixture does not establish an exact latent factorization.

First freeze the decoder and use the posterior only to propose structures. A later measured residual
token path is a separate contrast. Multiplying posterior/decoder probability with spectral evidence
can double-count priors and observations. A direct-token gain over a well-optimized posterior would
strengthen, rather than prove, an information-bottleneck explanation.

## F1/F2: complementary evidence with exact export semantics

The detailed [FCP transfer design](fcp-transfer-2026-10-12.md) records checked compatibility issues.
Fresh FCP model outputs differ from archived W1 scoring/readout APIs. Export gate-free item density
relative to uniform, preserving exact model/config/weights. FCP peak item density already includes its
candidate noise gate; exporting that directly would silently change the readout feature definition.

Five systems: freshly matched W1, control replacement, query replacement, control addition, query
addition. Use original production multi-formula shortlists and fixed stage-1 fallback. Reuse source
readouts across addition/replacement, with nested outer/single-pair fold exclusions. All metric-equivalent
identities share folds; weights are frozen from the same full population. Eight paired numerical jitter
fits keep fold assignment fixed and share perturbations by source/candidate key.

These are conditional transfer comparisons on inspected historical W1 lists, with upstream guided-pool
dependence retained. They do not become fully nested novel-chemistry claims by nesting the readout alone.
Likelihood improvement and dev tie cannot settle transfer. Predictor complementarity means additional
correct final decisions, not disagreement or lower feature correlation alone.

The next substantive forward bet is richer mixture-compatible intensity/assignment evidence before
formula aggregation, with actual deployed rivals, not another identical listwise head over fixed
densities. Physical edges need local-descriptor and broken-correspondence controls at identical support.
Assignment entropy is not chemical truth; equal-mass latent assignments can be unidentifiable.

## Adoption and execution gates

1. CPU math/identity/accounting tests and static checks pass; independent reviewers inspect each change.
2. Frozen source and inputs, exact jobs/configs and queue environment are journaled before CUDA proofs.
3. Actual full-shape compilation/precision/parity evidence passes. Profiles are bounded and priced;
   preparation time is included separately. No small quality run stands in for a full recipe.
4. Development mechanisms choose the next full contrast; one deterministic training per contrast,
   checkpoint selection and continuation gates frozen before execution. No multiple neural seeds.
5. Outer support/ranking/system metrics remain distinct; query bootstrap and ranker-fit sensitivity
   are reported separately. Changes smaller than historical fit noise require setup-specific evidence.
6. Candidate expansion recomputes candidate-relative features and fits; report C1/C2 displacement,
   unsupported failures and the recall–MRR–cost frontier. Historical posterior outputs after support
   changes remain exploratory unrecalibrated estimates, not observed leaderboard uplift.

Measurements and decisions append to ABLATIONS.md; this plan preserves hypotheses and unresolved choices.

## Revised next-method execution after explicit B1 stop

The user subsequently stopped all baseline B1 continuation. Service inactive,13035 cancelled;
stop_requested.json prevents recovery/submission. Earlier finish-B1/diagnostic scheduling is superseded.
Partial outputs remain available for scoped CPU analysis but are not a complete682 gate.

Implemented next contrast: deterministic residual measured-to-molecular adapter, formula count/mass
features, angular target anchor plus duplicate-aware metric-positive contrast, identity-uniform
acquisition aggregation and same-exact-target companions. Frozen inverse and string decoder are not
updated by this trainer. Development is held out from the adapter but exposed to the inverse initializer.
Latent unadapted and same-formula spectrum-swap controls are implemented; a trained formula-only control
and independently held-out decoded support/ranking are still needed for spectral attribution/adoption.
Power-spherical mixture remains an untrained ambiguity hypothesis; concentration fitting is not the
first quality experiment.

CPU-only supervision planning13036 freezes100Python files under
`data/tmp/intellectual_execution_20261012/measured_alignment_v1`, verifies the full source snapshot
before/after the subprocess, and audits competition raw-row/library/structure lineage plus every
identity/global mask. No GPU embedding or training automatically follows. Audit retained counts and
library/complexity/acquisition coverage before deciding the full training budget. Freeze training
selection, learning schedule, formula-only control, decoded evaluation population/context/budget and
adoption gates before submission. Latent-angular checkpoint selection is explicitly limited; utility
selection must not quietly reuse the outer query labels. A CUDA correctness/performance proof needs
the actual configured training shapes; bounded profile≤2minutes and no reduced training as evidence.

External-method progress: comparison readouts preserve every failure/raw sample slot, native DiffMS
full-InChI frequency separately from harmonized metric-key frequency, exact-formula versus native
admission, and paired query/bootstrap accounting. Formula-only pinned DiffMS graph inputs exclude truth
bonds and fingerprints, preserve implicit-H representation, and mark unsupported elements. No weights
were downloaded, no external-method inference ran. Clean allowed-data retraining, spectral feature
adapter, isolated-runtime sampler parity, common independent scorer and cost-matched system comparisons
remain substantive work. See generator-comparison-protocol-2026-10-12.md for exact interfaces.
