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
* `data/`, `runs/`, `artifacts/` are gitignored. Never commit them.

## Decision principles

* Validation must be trustworthy before it drives decisions. Check for leakage (mirrors of query
  spectra, the truth's other records, derivatives as seeds) and compare systems paired, on the same
  eval version, against the noise interval in `ABLATIONS.md`.
* Submissions are limited. Spend them deliberately, on changes that offline validation already supports.
* Don't mistake a smoke run for evidence.

## Compute

Compute is the main constraint.

* All GPU or heavy CPU work goes through the `mlq` queue:
  `mlq submit --name ... --max-parallel-runs 1 --time-limit ... --max-attempts 1 --cwd <repo> -- cmd`.
* Single seeds. Autocull runs that stop being informative (`casmi.autocull`).
* Never fall back to CPU, fp32 or eager for model work: use bf16 autocast, `torch.compile`, CUDA graphs.
* Forward training uses a static padded `BatchShape` and one monolithic CUDA graph per train step
  (`src/casmi/forward/graph.py`). Keep steps free of host syncs. Prefer GEMM-shaped ops over
  atomics-heavy gathers/embeddings on huge index sets.
* Benchmark before and after perf work: `python -m casmi.forward.bench collate|loader|step [--profile]`.
* `/tmp` and `/dev/shm` are RAM-backed; use them sparingly.

## Engineering principles

* Write idiomatic code that matches the surrounding style.
* Fix root causes, not symptoms. No clamps or patches that hide a bug.
* No backward-compat shims. Update callers and delete dead paths.
* Determinism wherever outputs feed comparisons: break ties explicitly (e.g. by library order).
* Cross-run caches live in `casmi.cache`; tests use private caches, never the shared ones.
* Prefer one shared helper (reader, candidate builder, metric) over parallel copies.

## Workflow

* Python project managed by uv. Run code with `.venv/bin/python`.
* Tests: `tests/` (pytest). Lint and format with ruff.
* Worktrees go in a gitignored `.worktrees/`.
* Commits are "Area: imperative summary" (see `git log`), one concern each, with no AI co-author or credit lines.
