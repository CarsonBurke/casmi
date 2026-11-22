---
date: 2026-11-21
line: ranker
arm: serial-refits-the-guard-line-prior-kept-additive-pre
status: legacy
result: pre-registration: serial booster creation (inc-serial reproduces inc bit for bit, read in ...where-dev-s-guided-route-gap-comes-from-diagnosis.md), guard line (fam-m1@200 FAIL e180 C2 -.014, inc-noguide FAIL np·non -.032), m1-addprior
topics: ranker-gbdt, eval-protocol, catalogue-prior
moved_from: ABLATIONS.md line 28886 at b2b89c7b
---
### 2026-11-21 · ranker: serial refits, the guard line, prior kept additive · pre-registration

- **Serial refits (lead).** Every phase-A fit (`inc`, `fam`, `inc-long`, `fam-m1`, `m1-l2_100`, `m1-e180`) created its
  five boosters concurrently, which corrupted the heap once (`m1-l2_10`).
  - `inc-serial` and `fam-m1-serial` repeat `inc` and `fam-m1` with serial creation.
  - Prediction: OOF identical to the concurrent fits (max |Δ| 0, or float32 rounding ≤ 1e-6), since deterministic=True
    and `inc` already matches S2o-nbL to 2.4e-7.
  - If not identical, every phase-A number is refit before it is relied on.
- **Guard line.** Every read against `inc`@600 now prints PASS/FAIL per arm (`lab.guard`).
  - Phase A: `fam-m1`@200 FAIL (e180 C2 −.014), `fam-m1`@1000 FAIL (−.030), `m1-l2_100`@600 FAIL (−.012).
  - `fam`@2000 PASS (e180 C2 −.001, worst pub/C2 −.003).
  - `inc-noguide`@600 FAIL (np·non −.032).
- **`m1-addprior`** (the diagnosis fork's proposal; lead: constrain the group the attribution names). Setup: mean 1,
  family folds, 1,500 rounds. The popularity prior (log_pc_*, prior_*, formula_literature, in_pubchem) is its own
  interaction set, so a tree reads the prior alone or the rest alone. The score is monotone non-decreasing in
  log_pc_literature, log_pc_synonyms and prior_pct.
  - Prediction: e180 C2 against `inc` improves from `fam-m1`'s −.014 (200) / −.030 (1,000) to between −.015 and 0 at
    every rung.
  - np/pub keep ≥ 70% of `fam-m1`'s gains per population.
  - If e180 doesn't move, the prior isn't the channel through which fit strength hurts e180, which fits the fork's
    finding that the losses are spread over the spectral features.

