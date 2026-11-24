---
date: 2026-11-11
line: legacy
arm: third-lead-takeover
status: legacy
result: no finding recorded: lead takeover note; corrects fwd_readout .329 and gf_ll_80 .286 (np/pub C2/C3 macro on 2,153 scored queries) to .322 and .279 on all 2,212 truth-present queries
topics: eval-protocol, compute-infra
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10407 at b2b89c7b
---
### Third lead takeover (2026-11-11 14:15 MST; nothing new measured)

The lead session and its four agents stopped at about 11:45 on a usage limit; their mlq jobs continued. State
recovered from the lead transcript (cagents session `87da2f9c`) and the agents' transcripts; resume notes and a
transcript reader are in `data/tmp/lead_20261111b/`. Restarted with the same names and scopes: `e2s-build`
(slice graphs 19575 and slice benchmark 19581 succeeded; index build, `slicetrain.py`, `slicescore.py` not yet
done), `e2s-reach` (M1 state unknown, M2-M4, `casmi.generate.reach` and the training-row table pending),
`e2s-pairs` (outputs under `data/tmp/serve_20261110/pairs/` written 12:47-14:04 by a chain whose code version
is unverified), `perf-integrate` (verdict only; no new optimisation work). Probes P-A / P-B / P-C: specified,
not built, not submitted, waiting for the user.

Correction owed by the previous lead: the references `fwd_readout` .329 and `gf_ll_80` .286 (np/pub C2/C3
same-formula macro, A3) are on the 2,153 scored queries; on all 2,212 truth-present queries they are .322 and
.279 (`casmi.e2s.evaluate`).

