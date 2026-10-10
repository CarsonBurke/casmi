# CASMI

## Goal

Kaggle competition "Enveda CASMI 2026 molecule ID from mass spectra"
(slug `enveda-CASMI26-molecule-id-mass-spectra`): identify molecular structures from MS/MS spectra and
maximise the leaderboard score.

Pipeline, roughly:

1. Candidate retrieval/generation: a structure DB (PubChem, COCONUT, LOTUS) plus structural edits of seeds.
2. Scoring: an inverse model (spectrum/structure compatibility), a forward model (structure -> spectrum
   likelihood, fragment-based), and spectral analogs.
3. A learned ranker over those features.

Read `docs/README.md`: maintained ontology, implementation and research context. Frozen protocols
and snapshots belong in `docs/history/`; experiments/results in `ABLATIONS.md`. Read
`docs/validation.md` plus the exact experiment protocol before judging results. Update the log when
running/concluding experiments. Write compact agent context: precise facts, hypotheses, predictions,
unresolved questions and evidence links. Preserve measurement scope; keep interpretations revisable.

## Data rules

* Disallowed: NIST, NPAtlas, NPASS, HMDB. Never use them, even for features, priors or validation.
* Allowed: PubChem, COCONUT, LOTUS, and the competition data.

# Thinking and approach

- Don't think about seeds. This is a very deterministic training loop what doesn't warrant multiple
- Keep a reasonable epistemology. You should maintain uncertainty about what runs, diagnostics and architecture say about broader truths. Don't over-rely on ablation results. Things are often much more complicated than "X works or it doesn't", not to mention there are so many implementation details. There are no simple answers or easy conclusions without a good mental model (and those are often wrong as well).
