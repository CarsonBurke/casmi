# Research bets

Working priority: shared chemical state/action learning connecting forward prediction, inverse
explanations and structure construction (R1–R3). [Architecture and run matrix](shared-actions-plan.md).
The leverage is new spectral evidence and new candidate support. R4 can dominate if acquisition transfer
is the main limitation; R5 controls cost. Priority is judgment, not an estimated effect-size ordering.

## R1. Coupled inference and generation

**Bet:** coordinate complementary roles through chemistry representations; retain private adapters
for retrieval, generative calibration and discriminative ranking.

```text
forward:   p_theta(S, Z, U | M, A)
inference: q_phi(Z, U | S, M, A)
proposal:  r_psi(M | S, A, permitted structures)
```

q proposes explanations for integrating forward evidence; it contributes no independent likelihood
factor. Observation-conditioned decoder scores require valid marginalization or a discriminative label.
Full sharing, partial sharing and distinct encoders exchanging explanations remain candidates.

**Evidence:** early multitask learning helped inverse validation but lost full-chain MRR; fixed-list
head swaps exposed weaker forward evidence. One already shares fragment/context states with split
heads. [Results](history/README.md#selected-evidence-relevant-to-model-design).
Gradient conflicts describe those parameterizations, not an inherent incompatibility of tasks.

**Prediction/test:** coupled explanations should rescue baseline same-formula mistakes without losing
proposal recall. Compare equal-support shared/uncoupled models, head swaps, spectrum swaps and fusion
rescues; then candidate expansion. If specialization consistently wins at matched cost, retain distinct
encoders and exchange explanations. Scalar agreement alone is insufficient.

## R2. Joint fragmentation explanations across measurements

**Next isolated test (implementation and feasibility underway; quality unmeasured):** [fragment-conditioned pooling protocol](history/fragment-conditioned-pooling-plan.md).
Replace shared atom-only attention weights with chemistry-dependent fragment queries while retaining
support, mean/complement/boundary features and the spectral objective. Compare fresh matched training
with ranking-aligned checkpoint selection; remove direct mean summaries only in a later ablation.
This tests adaptive readout before adding fragment interactions or acquisition-dependent pooling.

**Bet:** retain alternative atom-resolved assignments and model compatible ion states/transitions across
acquisitions. Acquisition-specific pathways share chemistry; mixtures need not follow one chain.

**Evidence:** W3 found overlapping cut-mass support and weak reach discrimination. Marginal intensities,
assignment compatibility and rearrangement-sensitive evidence remain open. Current critic jointly
encodes spectra but does not instantiate a latent process. A normalized action lattice can first improve
marginals; joint-spectrum inference is a separate extension.

**Prediction/test:** relational gains should concentrate on distinct energy/adduct/polarity views whose
rivals share mass support. Compare fixed-support marginal, interacting-fragment and joint-process models;
break assignment/path/acquisition correspondence while preserving marginals. If informative relational
controls tie, prioritize support/intensity/domain learning. Support expansion gets its own contrast.

## R3. Spectrum-constrained graph assembly and repair

**Bet:** infer uncertain supported regions and propose formula-compatible connectivity changes from
candidate contradictions. Include skeleton/ring/heteroatom changes beyond local edits; preserve several
formula and assignment hypotheses. Unlabeled completion learns a chemical prior; spectrum conditioning
must learn which completion is supported. Atom attention alone is weak localization evidence.

**Evidence:** guided edits improve seed selection within fixed operators. Reachability/W0 probes do not
test unbuilt graph assembly. Earlier notes already consider graph search and repair; field novelty needs
prior-art comparison.

**Prediction/test:** add correct keys with no existing edit route, especially farther from allowed known
structures. Compare fixed edits, unguided search and explanation-conditioned repair at equal total cost.
Measure new-key recall, independent rescoring, oracle/actual MRR and C1/C2 displacement. Rising optimized
scores with flat correctness indicate exploitation. Recall gains with MRR losses implicate scoring/pool
competition. Missing predicted ions drive repair only under a credible detection model.

## R4. Acquisition and chemistry transfer

**Bet:** model instrument/energy/adduct nuisance separately from source/chemistry priors; use simulation
where it supplies useful target-regime exposure. Existing library conditioning confounds these effects.

**Prediction/test:** gains survive on measured held-out target-regime spectra after removing simulated
answer spectra. Compare matched control training, with/without simulated C2 truths, distant structures,
calibration sensitivity and independent forward rescues; exclude C3 identities. Answer-specific gains
support transductive augmentation. Teacher agreement alone does not supply new chemistry.

## R5. Uncertainty and compute allocation

**Bet:** distinguish candidate absence, ambiguous connectivity and acquisition mismatch to allocate
retrieval, support expansion, search and integration. Best-candidate confidence need not reveal absence.

**Prediction/test:** improve the recall–MRR–cost frontier over fixed budgets on new candidate policies.
Outer-calibrate absence and within-pool uncertainty separately; include high-confidence wrong graphs and
runtime tails. If coverage confidence fails under expansion, retain diverse fixed exploration and revise
its population before using hard gates.

## Decision rule

Preregister the mechanism contrast, exposure/cost match, selection and outer population using
[validation.md](validation.md). A deployment tie can still resolve a mechanism. Keep predictions here,
measurements in [history](history/README.md), and update priorities when the distinguishing evidence changes.
