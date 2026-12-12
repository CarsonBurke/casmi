---
date: 2026-12-11
line: discovery
arm: live-search
status: completed
result: "37727 passed 4 synthetic CPU checks. Native v32 control flow retained all 3 primary logits at top_k=1 after one 4-row E call, matching the restricted native scorer to 1e−12. Tie and alias fixture preserved rank 27. Production assets and real-slate parity remain open."
topics: retrieval-recall, eval-protocol, shortcut-leakage
code: scripts/discovery/live_search.py
---

## 2026-12-11: live-search (discovery)

[Live inverse](2026-12-11_discovery_live-inverse.md) accepts a native search callback. [Direct](2026-12-11_discovery_direct-issue.md) used the canonical winner of each key based on the complete v32 primary search scores. [Prior decomposition](2026-12-11_v34_slate-prior.md) confirms those scores include query-dependent channel and formula effects. Records search for v32 primary, live inverse and log_L_E found no existing pre-aggregation live adapter.

The retained `.worktrees/v6-makefast-p2` source supplies `src/casmi/v32/pipeline.py` 205469c9 and `src/casmi/bayesian/v31_factorised_serve.py` 4862c1b7. The latter returns full `row_scores` and `log_L_E` before log-summing stereoisomers. The former drops those fields from the diagnostics and emits top-k probabilities. The source `scripts/eval/v31_prior_head_and_loco.py` filters alternate hypotheses at the prior stage, joining separately scored E. Preserve full E input and apply that filter before the query-dependent primary head. Retain the raw drawing and both likelihood terms before sanitization, pass the same cached fingerprint to E and Direct, and reject missing evidence or substitute scores.

CPU fixtures only. Predict primary output agrees with the native scorer evaluated on a restricted prior using full E to absolute 1e−12, including tied primary aliases and rank below 25. Test alternate-induced prior movement, missing evidence and exact fingerprint capture through [live inverse](../../scripts/discovery/live_inverse.py). No real files beyond code, production checkpoints, labels, development or reserved data, GPU, new statistical result or exposure. Two CPUs, 3G cap and 39s via cpujob. Minimum Python and torch imports with a tiny E forward ~2 CPU-s and .4 GiB RSS, estimate 4–11 CPU-s (.0031 CPU-h), 1 GiB RSS. No persistent output.

## 2026-12-11 Initial fixture and native preparation

37667 and 37678 exposed missing frozen source imports and a missing synthetic validity mask. 37682 passed all three checks with 0.48 GiB anonymous memory and 0.75 GiB including cache. E read the four synthetic drawings exactly once and the three primary logits agreed with the native scorer within 1e−12 at top_k=1. A tied pair of aliases at rank 27 retained the first eligible drawing, its fingerprint and its physical evidence.

Next verify a single raw group through the actual `run_v32_serving` control flow, using stub DB and Forward outputs in memory and the same tiny CPU E model. Predict one acquisition encoding, no output file and identical per-row evidence. Also reject nonfinite packed peaks ahead of historical zero substitution. Same 2 CPU, 3G, 39s cap. Minimum ~2 CPU-s and .4 GiB for imports, prediction 4–11 CPU-s and 1 GiB RSS. No real data or weights.

## 2026-12-11 Native handoff result

CPU job 37727 passed all four [fixtures](../../tests/test_discovery_live_search.py) in 3.09s of pytest. The job ran 5s with two CPUs, 0.49 GB anonymous peak, 0.50 GB resident and 0.63 GB including cache. On a synthetic fresh query, one encoding served the actual v32 serving loop, native Stage 1 assembly and E evaluation through `LiveInverse.query`. DB retrieval and Forward returned invented arrays and the writer emitted nothing. The test disabled Stage 2 generation. Every retained score, isotope term, ppm term and E value matched bypassing the assembly loop on the same packet. Changing one input to NaN failed before native feature sanitization. On the separate three-primary plus one-alternate check, applying the prior before removing the alternate changed primary scores. This supports the implementation order for this example.

Use [V32Search.from_serving](../../scripts/discovery/live_search.py) with `(fps, key_of=store.key_of, **assets)` as the search callable. Supply native `run_v32_serving` options including the actual retriever, catalogue, Forward and E assets and prior parameters. The adapter owns the single bag, encoding, strict error handling and early return before writing CSV. `fps` maps each literal drawing, including alternates and generated products, to its cached 256 packed bytes or 32 uint64 words. A caller with an existing producer can use `V32Search(prepare)` where `prepare` returns the original finalizer keyword arguments and this mapping. Neither path can reconstruct information lost upstream of that packet, including prior deduplication. Duplicate raw keys fail explicitly. Canonical aliases with distinct original keys are resolved by highest primary score then ascending original key.

### Reproduction and dependencies

Two fixtures require only main. The two native fixtures skip if any of the following source files is absent from `.worktrees/v6-makefast-p2/src/casmi/`. Only the native tests temporarily load those modules by path. Runtime construction requires their importable equivalents packaged alongside main. The [capability audit](../v13-capability-audit-2026-12-11.md) identifies the v32 serving revision as `bc677c7d6`. The digests below identify the exact tested files. No git comparison against that revision was performed.

| Archived source under src/casmi | SHA-256 |
|---|---|
| v32/pipeline.py | 205469c9fce4626aa53f22286db32b4b79a0e573a007f611ec28ea017f983896 |
| bayesian/v31_factorised_serve.py | 4862c1b7fcdd2f50536a3537ebb0ad32ce3ecce727088029107784d8b592257b |
| retrieval/compact_c1.py | d90fead0aa284720da4ca8be635f13d980f84a6e739d7a51153e61765166770d |

The adapter checks the pipeline and factorised producer file digests. The tests use main for the other dependencies, including `v32/input.py` 9508e7f7, `v32/c3.py` 720886d3, `v32/retrieval.py` 6866fdb9, `forward/peak_comparative.py` e1bb0469 and `forward/serve_scorer.py` 330400cb. Loading the entire historic source tree changes this combination. A deployment still requires an approved fingerprint provider and frozen model, retrieval and reference assets. Single-bag ppm calibration, upstream raw-key rewriting, reference exposure, generated drawings and actual search parity with historical Direct have no real-data verification here. No holdout access, training, or leaderboard inference.
