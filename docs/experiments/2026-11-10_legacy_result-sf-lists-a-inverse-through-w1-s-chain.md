---
date: 2026-11-10
line: legacy
arm: result-sf-lists-a-inverse-through-w1-s-chain
status: completed
result: sf_lists_a through W1 chain: Stage 2 np +.0351 [+.0160,+.0548], pub +.0098, e180 -.0014 vs refit-only control; weighted headline +.0051 [-.0085,+.0186], LB-mix +.0009 [-.0152,+.0171]; raw np gain +.249 shrinks to +.035; no release
topics: inverse, domain-token, decision-layer-2q
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 9943 at b2b89c7b
---
### Result: `sf_lists_a` inverse through W1's chain (Pre-registration A; 2026-11-10)

Source: `data/tmp/chain_sf_20261109/REPORT.md` (one seed, single Stage-2 fits, 90 % paired bootstrap).
- Stage 2, arm minus refit-only control: np +.0351 [+.0160, +.0548], pub +.0098, e180 -.0014. The
  pre-registered rule passes. Against the jittered whole-path control np is +.0187 [-.0003, +.0387]; that
  control alone moves np by +.012, so single-fit np noise is about .01.
- Weighted reads are flat: headline +.0051 [-.0085, +.0186], LB-mix +.0009 [-.0152, +.0171]. The .490 to .510
  LB forecast is not supported.
- Gain is np/C2 +.047 and np/C3 +.040 (five queries carry about two thirds of each weighted delta); weighted
  pub/C2 -.006, pub/C3 -.003, within noise.
- Pass-through: raw within-formula inverse gain np +.249 becomes +.039 at Stage 1 and +.035 at Stage 2; pub
  +.093 becomes +.023 then +.010. Where the truth is still outranked, the top rival has the truth's formula
  (99 to 100 %), is mostly a generated row that is also a database compound, and the forward features side
  with the rival more often than the new inverse does (np 20 of 25).
- Unchecked: whether `sf_lists_a`'s training saw the 250 np truths more directly than v3_frag's (raw np
  whole-pool MRR .125 to .375). The pool and generated rows are W1's, not regenerated from the new inverse.
Reading: the rule passes but the LB-weighted read is flat, so this is not worth a release on its own. It
repeats the standing pattern: a much better within-formula scorer loses most of its gain in the stages after
it, and the forward features are what hold the rival up. No release until the np exposure check is done.

