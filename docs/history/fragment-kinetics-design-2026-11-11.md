# Fragment-kinetics design (2026-11-11, lead)

Chosen after three independent read-only design reviews (literature, our measurements, first principles;
summaries in docs/lead.md) and the E2S s0 exact-Z result (ABLATIONS "E2S s0, exact log Z"). Replaces the
factorised slot likelihood of `e2s-design-2026-11-11.md` as the scorer; keeps that doc's one-model framing,
whole-slice + generated candidate set, truth deletion and exchange generation.

## Why
- All three reviews converge: the ranking signal is in explicit bond cuts (fwd-v2 cut block -.194 when
  removed; molecule state ~0), and 98 % of s0's near-pair deficit sits on fragments both structures form,
  i.e. which cuts win. 16 slots against a median 453 fragments cannot express that.
- Exact Z closes ~5 % of s0's gap; ~80 % of the gap is already present against fwd-v2's plain likelihood.

## Model (one network)
- Candidate side: the structure's enumerated fragment graph (<= 3 cuts, H shifts, water losses, adduct
  carrier items; MolStore). A graph transformer predicts a barrier per cut and a stability per product ion.
- Energy as temperature (new, untested): rates A exp(-Ea/T), T a learned monotone map of (instrument, CE,
  adduct, precursor mass); one cascade explains every energy of a molecule jointly; a stepped spectrum is
  the sum of its energies, not extra evidence. Fallback if the scalar-T check fails: learned acquisition
  embedding (fwd-v2's form). [E2 passed: pooled best-match cosine .839, monotone .997, mass exponent ~.7;
  below replicate level, so keep a residual instrument channel with dropout. Map above ~40 eV unmeasured.]
- [E1 result: energy-ordered genealogy carries no information, dropped. Complementary pairs decide .276 of
  near pairs, truth wins .746 of those. On fwd_readout's losing near pairs: .478 of decided (bar .60), decided
  .098: already in fwd-v2, at chance where it fails. Both genealogy channels DROPPED.]
- Genealogy constraints (new, untested): parent->daughter edges from intensity trends across a query's
  energies and complementary pairs (formulas summing to the precursor) constrain the assignment of peaks
  to the candidate's fragment graph. Built only if the oracle (E1) passes.
- Per-peak noise gate from the measured spectrum (fixed 80 % gate measured .432 vs .398).
- Score = sum over spectra of log p(spectrum | c, T) [+ genealogy] + small prior; one softmax over the
  whole formula slice + generated rows.
- Reference evidence: shifted-subformula channel from the nearest library structure, for <= 3-atom edits
  (pair translation +.06-.09 there, ~0 beyond); also scores exchange sites in generation.

## Training
- Maximum likelihood on every spectrum, grouped per molecule acquisition series; scaffold-cluster weighted.
- Discriminative: whole-slice softmax + serving generator rows + self-mined top wrong rows (refreshed) +
  truth deletion; auxiliary binned Tanimoto/MCES head; separate heads for likelihood and ranking (shared
  heads showed -0.95 gradient opposition).
- Dropout on every conditioning channel (domain, library, adduct): the test-library row at random init cost
  np -.02 to -.05.
- Evaluation rivals never training negatives (127k generated rows equal eval candidates: verify, mask).
- Selection on an LB-weighted cell mix: e180 C2, low-literature np/pub C2, rollback C3. Never np headline.
- Ensemble of members if serving budget allows (T4 throughput unmeasured; kaggle-ops measuring).

## Falsifiers, run first
- E1 genealogy oracle (CPU): on truth-losing near pairs and Enveda-180 multi-energy molecules, count the
  constraints truth vs rival satisfy. Kill if truth wins < 60 % of pairs or edges exist for < 30 % of queries.
- E2 scalar energy (CPU): molecules on both Orbitrap (pluskal) and timsTOF (Enveda-180): best-matching
  Orbitrap energy per timsTOF spectrum; kill scalar T if median best cosine < .7 or mapping varies by class.
- E3 discriminative fine-tune of fwd-v2 as it is (1-2 GPU-h), matched likelihood-only control, read on
  identical A3 rows by rival source. Kill the hard-negative premise if RR vs generated rivals rises < .05
  (from .381 np/pub). Sets the floor the kinetic model must beat.
- E4 LB probes P-A/P-B (kaggle-ops): ranking loss vs reach loss.

## Not built
Slot cache / factorised slot likelihood; triangle updates over peak pairs; recycling; wide learned
generator; alignment stack as a ranker; no-proton special work beyond adduct items; organism prior.
Note: facts drawn from data/raw/competition/test.parquet describe a training-data placeholder, not the
hidden set (docs/DESIGN.md "Populations").
