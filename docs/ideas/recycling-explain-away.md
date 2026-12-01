---
idea: recycling-explain-away
title: Recycling: analysis by synthesis
status: open
since: 2026-11-11
pitch: feed the top candidates' predicted spectra, or the peaks they leave unexplained, back into the trunk and rescore: iterative explain-away of near rivals
topics: architecture
---

# Recycling: analysis by synthesis

## Claim

From the AlphaFold 3 mapping (2026-11-11, lead).

Recycling / analysis-by-synthesis. Feed the current top candidates' predicted spectra (or the residual:
measured peaks the top candidate does not explain) back into the query trunk and rescore; train with
random number of cycles and stop-grad as AF2/AF3. Iterative explain-away for the near-rival case.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-11: first-principles review (architect-wild, read-only; an argument, not a measurement)

Verdict: drop (one candidate's residual is its likelihood).

Failure locus: review


### 2026-12-01: SpecUni v8-recycle (1-Step RecycleCrossBlock on v7-arch, `docs/experiments/2026-11-30_specuni_v8-recycle.md`)

Implemented 1-step analysis-by-synthesis recycling (`RecycleCrossBlock`) between Head 2 and Head 3 on `SpecUni v7-arch` (`34.74M`, `4L/3L`, `16k` Stage-2a + 6-ep RAG): detached Pass-0 posterior consensus `(resp_cons, gain_cons, lpd_cons)` + 6-dim unexplained/rival residual `R_rec` into one comparative `TreeCrossAxialLayer` with AF2/AF3 stop-grad on `score_0, x_last, a_last, pair_bias` and top-`K_rec=16` eval slicing (`99.2 ms/q` on 5090 = `1.98m` projected 2xT4).
- **Measured:** Step-4k SwapGuard PASS (`.64707/.09193/rho=.14768`); at 16k + RAG, standalone regressed vs 12k `v7-arch` on 4/5 panels and marginally failed SwapGuard (`.63475/.10072/rho=.13382` FAIL; `NP500-k128 .64216` vs `.65652`; `H1-k128 .31811` vs `.32514`; `W1 strict .45902` vs `.46779`; `EnvNP .58086` vs `.61012`), while beating `v7-arch` on `W1 disj` (`.42050` vs `.41749`, `+0.00301`) and lifting 6-model ensemble `v234678` to all-time records on `H1-k128` (`.33372`, `+0.00947`), `W1 disj` (`.44261`, `+0.00227`), and `SwapGuard` (`.66814/.09801/.1019` PASS).
- **Diagnosis:** (1) top-`K_rec=16` eval slicing applied learned `recycle_head.bias=+0.1537` and `h_rec` offset only to the top-16 vs all 24 at train, creating a boundary discontinuity into `r_cross` and `duel_head`; (2) `aux_rcross0_weight=0.25` without SwapGuard regularization on `r_cross_0` drove `perm` drift `.0919->.1007`; (3) train-time one-hot collapse of `p_0` on fit bags (`list~0.14`) vs flatter unseen `K=128` eval posteriors.

Failure locus: implementation
