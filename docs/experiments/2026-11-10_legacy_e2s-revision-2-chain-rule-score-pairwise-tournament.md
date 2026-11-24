---
date: 2026-11-10
line: legacy
arm: e2s-revision-2-chain-rule-score-pairwise-tournament
status: legacy
result: pre-registration only: E2S revision 2 chain-rule score and pairwise tournament (predicted .25, tournament >= gf_ll_80 .279 with P .5); frozen-trunk J withdrawn; read in 2026-11-10_legacy_e2s-t1-scored-result.md (e2s_lr .021)
topics: architecture, forward-model
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 9994 at b2b89c7b
---
### E2S revision 2: chain-rule score, pairwise tournament, experiment J withdrawn (2026-11-10)

Design: `docs/history/e2s-design-2026-11-09.md`, "Revision 2". Reasoned, not measured: block pseudo-likelihood
conditions every factor on the candidate's own remaining structure and so cannot charge a wrong scaffold;
the nested (chain-rule) masks estimate log p(G|S) - log p(G) at the same cost, and between two aligned
candidates the difference reduces exactly to the masked difference region. The frozen-trunk 4-block "J" is
withdrawn before running; its gate text above no longer applies. The first training is the full model
(trained trunk from the inverse encoder, 8 blocks, buckets 32 and 64), budget 8 GPU-hours.
Lead prediction for that model on the A3 shortlist, np/pub C2/C3 macro: chain-rule score alone near `fwd_ll`
(.25, range .18 to .32); with the tournament on the top 16, above `gf_ll_80` (.279), P = .5.

