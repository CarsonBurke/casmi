---
date: 2026-11-22
line: inverse2
arm: s1-t-withdrawn-s1-apf-pre-registration
status: planned
result: S1-T withdrawn before queueing (every timsTOF training spectrum is Enveda-180's); pre-registration only: S1-APF (S1-A plus cross-fitted b0/b1 source priors) predicts np timstof - qtof -.02 [-.07,+.03], np timstof .14 [.09,.20], e180 own -.04 vs S1-A; no read in this record
topics: domain-token, inverse, training-recipe
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (agent inverse2; brief `docs/briefs/2026-11-21/new-lines.md` "inverse2"; code `scripts/inverse2/`; scratch `data/tmp/inverse2_20261121/`)
---
### S1-T withdrawn; S1-APF, pre-registration (lead, approved 21:40)

S1-T (relabel public high-res spectra as timstof at p=.5, plus domain dropout) is withdrawn before queueing. Every
timsTOF training spectrum is Enveda-180's, so no relabel can identify an instrument-only timstof token. At p=.5,
timstof's Enveda share is still about 64%, against about 47% overall. It reaches the marginal only at p=1, where the
token carries nothing (S1-P). So S1-T only interpolates between S1-A and S1-P. Its code was written and then deleted unmerged:
`InverseConfig.timstof_relabel`, which flips the domain in `SpectrumEncoder._source` for non-Enveda qtof, orbitrap
and itft spectra before domain dropout, with a test.

S1-APF: S1-A's config, unchanged, plus `priors` = the cross-fitted source priors b0/b1 that S1-PF uses (b(lib,
domain, m), fit on chemistry alone and added to both heads' training logits; evaluation and serving read the model
alone). Config: data/tmp/inverse2_20261121/s1apf/s1-apf.json (sha256 27f3639f), which validates under fe577487373b.
The token stays, so b absorbs the chemistry each source carries, and the token keeps only what it adds beyond b: the
instrument physics. That is the only arm that literally trains "timstof without Enveda chemistry". It is queued after
b0/b1 pass the fold gate, at pri 3. Why pri 3: item 2's fine-tune base waits on this result, and the lead approved the
priority. It has max-parallel 2 and a 14G cap, so it shares the card with one more job; it is held until b0/b1 pass the fold gate.
Its cost is S1-A's, and S1-A's gpulog mean W and peak GiB are recorded with the read.

Reads: S1's own (dev np under own/timstof and qtof, e180 own, pub; RR@25 with family bootstrap, on S1-A's harness).

Predictions:

| read | S1-A | S1-PF | S1-APF |
|---|---|---|---|
| np timstof - qtof | -.10 [-.16, -.04] | n/a (no token) | -.02 [-.07, +.03] |
| np timstof (own) | .08 | .14 (as served) | .14 [.09, .20] |
| e180 own, vs S1-A | 0 | -.05 | -.04 [-.08, -.01] |
| pub, vs S1-A | 0 | +-.02 | +-.02 |

Lead's bars: (1) np timstof - qtof >= 0, P = .35; (2) np timstof >= .20, P = .15; both, P = .10. S1-APF minus S1-PF on
np: within +-.03. On e180 own: +.02, the token's physics that S1-PF lacks.

Decision:
- Both bars pass: S1-APF is item 2's base. If its e180 loss exceeds .05, both its own and qtof columns go to the ranker.
- Bar 1 passes, bar 2 fails: the token is deconfounded, and np's level is set by the physics route (CE, peak density).
  The base is whichever of S1-APF and S1-PF reads higher on np, and the render, top30-floor and ce-30 reads attribute
  the rest.
- Bar 1 fails: the token's e180 content depends on the spectrum, not the marginal b(lib, domain, m), which a logit
  offset cannot remove. The token-keeping route closes, and serving uses S1-P/PF.

