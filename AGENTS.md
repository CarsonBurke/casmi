# CASMI

## Goal

Kaggle competition "Enveda CASMI 2026 molecule ID from mass spectra"
(slug `enveda-CASMI26-molecule-id-mass-spectra`): identify molecular structures from MS/MS spectra and
maximise the leaderboard score.

Pipeline, roughly:

1. Candidate retrieval/generation: a structure DB (PubChem, COCONUT, LOTUS) plus structural edits of seeds.
2. Scoring: an inverse model (spectrum -> fingerprint), a forward model (structure -> spectrum
   likelihood, fragment-based), and spectral analogs.
3. A learned ranker over those features.

`ABLATIONS.md` records every experiment, what it was measured against, and the decision. Read its
validation protocol before judging any result, and keep it updated when you run or conclude an experiment.

## Data rules

* Disallowed: NIST, NPAtlas, NPASS, HMDB. Never use them, even for features, priors or validation.
* Allowed: PubChem, COCONUT, LOTUS, and the competition data.
