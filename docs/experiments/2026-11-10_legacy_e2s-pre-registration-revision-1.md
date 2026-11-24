---
date: 2026-11-10
line: legacy
arm: e2s-pre-registration-revision-1
status: legacy
result: pre-registration only: E2S revision 1 (gate np/pub C2/C3 macro vs fwd_ll .250, gf_ll_80 .279; predicted .27, P(>=.28) .4); red-team: 32-atom cap covers 67-78% of truths; read in 2026-11-10_legacy_e2s-t1-scored-result.md
topics: architecture, eval-protocol
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 9838 at b2b89c7b
---
### E2S pre-registration, revision 1 (2026-11-10; after red-team, before any training)

Full list of changes: `docs/history/e2s-design-2026-11-09.md`, "Revision 1". What changes in the registered
gates:

- The pooled stage 1 gate above (.44 / .47 against `fwd_ll` .398, readout .459) is withdrawn as the reading:
  the pooled number is e180-driven (629 e180 groups at .70 on `fwd_ll`, np/pub at .19 to .32). Gate: np/pub
  C2/C3 macro same-formula RR@25 (`fwd_ll` .250, `gf_ll_80` .279), e180 separate, plus scaffold-novel e180 C2
  and pub C2.
- First experiment (frozen inverse encoder, 4-block candidate module, masked flow with rival-contrast
  masking, k=8 pseudo-likelihood ratio, `data/tmp/fgate_20261109/a3` rows): predicted np/pub macro .27 (.20
  to .34); P(at or above .28) = .4; predicted information gain on rival-difference regions above 0 with
  probability .75. Below .22 with gain near 0: repeated once with a trainable trunk; only then recorded as
  failed.
- Full model: predicted np/pub macro .31 (.25 to .40) for the ratio plus confidence logit.
- Failure rule is stated in passes over the training structures (10 to 20 planned), not hours.
- Verified by the red-team and not known before: the planned alphabet round-trips the metric key for only
  .874 of molecules (1.000 with hydrogen count and charge as node variables); held-out truths sit in all
  three decoy tables; 66-88 % of C2/C3 truths share a Murcko scaffold with training.

