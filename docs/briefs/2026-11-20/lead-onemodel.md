# The one model: lead's design sketch (2026-11-20, draft for critique)

**Status: largely superseded by a red-team the same day.** Most of this design is "omni" (2026-11-15), which was (CORRECTION: omni did not lose; see common.md)
built and lost on W1 rows (.292 vs fwd_readout .308); its Poisson emission variants lost .036-.061 sel. The column
softmax does not cancel an offset the row CE rewards (use donor-centred row scores). Section 1's diagnosis explains
internal inflation (catalogue/NP selection) but not the H1 deficit, which is confounded by Orbitrap, missing eV,
adduct mix, polarity and size. Kept for the record; see common.md's correction.

An input to judge and ideation, not a decision. Written after reading the record; the decisive measurements it asks
for are listed at the end.

## 1. Diagnosis: why every learned part learns the wrong thing

A spectrum-to-structure ranker trained on library data sees positives that are always *measured* compounds
(purchasable standards, isolated natural products) and negatives that are catalogue isomers, most of which nobody
has ever measured. The cheapest way to separate them is not to read the spectrum but to recognise "measured-looking"
structures. Any term of the score that depends on the structure alone gets rewarded. That is what we keep finding:
c2's spectrum-independent offset (.80 serving vs .93 interaction), its preference for its own writes, NP-likeness and
membership features that help on COCONUT-selected panels and flip sign on CASMI 2022, and W1 stage 1 collapsing from
.73 to .37 on a fresh lab's standards. The shortcut is a property of the training objective, not of any one model,
so adding stages on top cannot remove it. Every stage we added was fit to the same biased contrast.

The one direction that cannot learn it from its inputs is the forward direction, p(spectrum | structure): the
structure is given, so "is this structure measured" is not information the likelihood can use to explain peaks.
Our forward model F does not exploit this:
- It models only where peaks are (a normalised mass density, weighted by observed sqrt intensity). It does not
  predict intensities, so it cannot use the main near-isomer signal (which of two shared fragments is stronger).
- Its explanation grammar is permissive (up to 3 cuts, H shifts -3..3, water losses 0..2, all free), which is exactly
  how rivals out-explain truths.
- It is not a proper likelihood of the observed spectrum: no cost for predicted ions that are absent, normalisation
  per spectrum, a noise gate. Structure-dependent normalisation can therefore act as an offset.
- It conditions on library and domain, i.e. lab identity, which is unknown or new at test time.
- It is trained by MLE and selected on W1 lists, never trained on the decision.

## 2. The model

One network, AlphaFold-3-shaped: a trunk that builds rich representations of the candidate structure and of the
query's spectra, with a pair representation where they meet, and heads whose losses are all functions of a single
properly normalised generative story.

**Generative story** (per query; spectra s = 1..S with conditions c_s; candidate molecule M; nuisance z):
- z: per-query acquisition latents (collision-energy calibration offset and scale, mass-error scale, detection
  threshold, noise intensity), with a prior learned across labs. Lab identity is never an input.
- Fragmentation: M yields fragment ions f (connected subgraph from a cleavage path, plus a hydrogen/charge state).
  Each has an exact mass and a learned, CE-dependent expected abundance lambda_f(c_s, z). Every additional cut and
  every H shift has a learned cost inside lambda (it lowers the prior abundance of that ion), so permissive
  explanations are priced, not banned.
- Observation: a marked Poisson point process over m/z. Observed peaks are explained by fragment ions within the
  mass-error kernel or by noise; intensities are marks with a likelihood given lambda_f; and predicted ions above
  the detection threshold that were not observed contribute exp(-expected count). Every peak is read; there are no
  caps or floors, only the detection model.
- log p(S | M, c, z) is then exact up to the fragment enumeration and is comparable across candidates of the same
  formula, catalogue or generated.

**Trunk.** Atom and bond tokens with a pair representation over atoms (triangle-style updates carry ring and path
context, which is what bond-cleavage propensity depends on). Fragment tokens are pooled from atoms (AF3's atom/token
hierarchy) with their exact formula. Peak tokens carry m/z, intensity, scan and condition. A sparse
fragment x peak pair representation holds exact mass relations (direct match, neutral-loss differences, isotope
offsets) and is updated jointly, so assignment is learned in context rather than by a fixed rule. Recycling lets
assignments sharpen.

**Heads and losses.**
1. Forward likelihood (MLE) on all training scans: teaches fragmentation physics for any structure. Same model,
   same parameters as the ranking score.
2. Discriminative training of that likelihood over same-formula candidate sets (maximum mutual information, as in
   speech recognition's sequence training): row softmax over candidates for each query, and a column softmax over
   same-formula queries for each structure. The column term cancels any structure-only offset exactly, because an
   offset shifts a structure's score against every spectrum equally. Negatives include measured isomers (formulas
   with several measured structures; about 596 train formulas exist) so "measured-looking" carries no signal.
3. Nuisance z is inferred per query (amortised encoder, refined by a few gradient steps at test time on z only).
   This is test-time adaptation in its principled form: it adapts what differs between labs and nothing about
   chemistry.
4. Prior p(M): an explicit, small, separate term with its weight chosen on a transfer-faithful panel. It is where
   population knowledge belongs, and keeping it separate stops it leaking into the likelihood.
5. Writer for absent truths: c2 (or a generative head on the same trunk) proposes structures; they are scored by the
   same forward likelihood, which has no self-preference because it never generated them. Presence is then decided
   by comparing evidence: insert a write only when it beats the best catalogue candidate by a calibrated margin.
   This is Astra's presence gate as a consequence of one normalised score.

## 3. Why it should transfer
- Fragmentation chemistry is the same in every lab; collision-energy scale, mass error, thresholds and noise are not,
  and they are explicit latents.
- Structure-only signals are removed by construction (the forward direction plus the column softmax), not by hoping
  a model ignores them.
- Intensity ordering of shared fragments, the near-isomer signal that transfers across collections (.807 on public),
  is a predicted quantity.
- Generated and catalogue candidates are scored on one scale.

## 4. Risks
- Forward models are what the field already uses (ICEBERG, MARASON); the gain has to come from the discriminative
  objective, the proper likelihood and the nuisance model, not from the forward direction alone. F alone ranks below
  W1 internally (.39 vs .55), but internal eval rewards the shortcut, so that comparison may mislead.
- Fragment enumeration cost and coverage (the current store caps at 8,192 fragments, 3 cuts).
- Intensity prediction across instruments may be poor; the nuisance model has to absorb CE scale differences.

## 5. Decisive measurements, cheapest first
1. Standalone RR of each existing component on H1 vs internal C2 (running now, CPU, archived scores). If F keeps
   much more of its internal RR than W1 stage 1, the forward core is supported; if F collapses too, the diagnosis in
   section 1 is wrong or incomplete.
2. On the transfer-faithful panel: F with library/domain inputs removed and the column-softmax discriminative
   fine-tune, against F as is. Isolates objective and lab-input effects on the existing forward model.
3. Add intensity marks and the censoring term to F's likelihood; measure near-isomer pairs separately.
4. Only then the full trunk.
