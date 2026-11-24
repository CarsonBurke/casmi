---
date: 2026-11-10
line: legacy
arm: per-stage-ranker-diagnostic-on-the-served-shortlist
status: completed
result: per-stage diagnostic (2,215 queries): spectrum scores alone give truth RR .15-.36 on np/pub (gf_ll_80 np C3 .227, pub C3 .355); Stage 1 lowers C3 (e180 C3 .534 vs .740 alone), Stage 2 np C3 .459, pub C3 .433, e180 C3 .690
topics: decision-layer-2q, ranker-gbdt, forward-model
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10062 at b2b89c7b
---
### Per-stage ranker diagnostic on the served shortlist (2026-11-10, diagnostic)

`data/tmp/serve_20261110/stage_diagnostic.md` (agent e2s-serve; shortlist `shortlist_v3_frag_nosid_f`, 2,215
queries with the truth in it, RR@25 unweighted, same rows for every score). RR of the truth under one score
alone / after Stage 1 / after Stage 2:

| cell | joint_mean | fwd_ll | gf_ll_80 | stage 1 | stage 2 |
| --- | --- | --- | --- | --- | --- |
| np C1 | .151 | .260 | .318 | .893 | .920 |
| np C2 | .148 | .215 | .266 | .808 | .822 |
| np C3 | .094 | .190 | .227 | .366 | .459 |
| pub C1 | .282 | .278 | .319 | .762 | .767 |
| pub C2 | .251 | .279 | .313 | .721 | .755 |
| pub C3 | .264 | .319 | .355 | .322 | .433 |
| e180 C2 | .515 | .699 | .743 | .773 | .873 |
| e180 C3 | .469 | .673 | .740 | .534 | .690 |

Two readings. (1) On np/pub the spectrum models alone place the truth at RR .15-.36 (median rank 8-35 of
~500); C1/C2's .72-.92 comes from Stage 1's non-spectral evidence. The spectrum-reading part of the system is
weak exactly where the leaderboard weight is, which is the room a judge has. (2) Stage 1 lowers C3 truths
below what `gf_ll_80` alone gives (pub C3 .322 vs .355, e180 C3 .534 vs .740) and Stage 2 does not fully
recover e180 C3 (.690). Of the C3 truths some single score ranks first, Stage 2 demotes 73 of 149 (pub),
27 of 82 (e180), 9 of 17 (np); in C1/C2 it demotes 84 of 709. The trees' evidence for known compounds
works against truths without it. Not yet tested: a ranker conditioned on a per-query "truth is novel" belief.

