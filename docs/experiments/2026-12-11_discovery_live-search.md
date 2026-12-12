---
date: 2026-12-11
line: discovery
arm: live-search
status: running
result: unknown
topics: retrieval-recall, eval-protocol, shortcut-leakage
code: scripts/discovery/live_search.py
---

## 2026-12-11: live-search (discovery)

[Live inverse](2026-12-11_discovery_live-inverse.md) accepts a native search callback. [Direct](2026-12-11_discovery_direct-issue.md) used the canonical winner of each key based on the complete v32 primary search scores. [Prior decomposition](2026-12-11_v34_slate-prior.md) confirms those scores include query-dependent channel and formula effects. Records search for v32 primary, live inverse and log_L_E found no existing pre-aggregation live adapter.

The retained `.worktrees/v6-makefast-p2` source supplies `src/casmi/v32/pipeline.py` 205469c9 and `src/casmi/bayesian/v31_factorised_serve.py` 4862c1b7. The latter returns full `row_scores` and `log_L_E` before log-summing stereoisomers. The former drops those fields from the diagnostics and emits top-k probabilities. The source `scripts/eval/v31_prior_head_and_loco.py` filters alternate hypotheses at the prior stage, joining separately scored E. Preserve full E input and apply that filter before the query-dependent primary head. Retain the raw drawing and both likelihood terms before sanitization, pass the same cached fingerprint to E and Direct, and reject missing evidence or substitute scores.

CPU fixtures only. Predict primary output agrees with the native scorer evaluated on a restricted prior using full E to absolute 1e−12, including tied primary aliases and rank below 25. Test alternate-induced prior movement, missing evidence and exact fingerprint capture through [live inverse](../../scripts/discovery/live_inverse.py). No real files beyond code, production checkpoints, labels, development or reserved data, GPU, new statistical result or exposure. Two CPUs, 3G cap and 39s via cpujob. Minimum Python and torch imports with a tiny E forward ~2 CPU-s and .4 GiB RSS, estimate 4–11 CPU-s (.0031 CPU-h), 1 GiB RSS. No persistent output.
