---
idea: latent-collision-energy
title: Collision energy as a per-scan latent
status: building
since: 2026-11-27
pitch: a forward model at the wrong collision energy throws away most of the near-isomer signal; infer each scan's energy instead of defaulting it
topics: forward-model, instrument-shift
---

# Collision energy as a per-scan latent

## Claim

Matching collision energy is what makes spectra separate near-isomers. Across measured same-formula pairs at
Tanimoto .45-.70, separability by square-root cosine is AUC .74 with energies mixed and .91 when the pairs are
CE-matched (|dCE| <= 5 eV); same-compound replicates go from median similarity .77 to .98. Hidden, H1 and H2 scans
often carry no energy, and ramped scans (24.6% of the competition's test file) were collapsed to one scalar. So
every scan's energy (or effective energy, ramp included) is a latent: score log p(S | G) marginalised over a CE grid
per scan, or estimate the scan's energy once from the shortlist's posterior and score every candidate at it. A scan
has one true energy shared by all candidates, and multi-scan bags have one latent per scan, never one per bag. In a
shared-lattice model the energy only changes the structure-conditioned logits, so the marginalisation is cheap.

See also `ce-lability`: the breakdown curve across energies is the evidence a latent energy makes readable.

## First test

- Per-candidate maximisation over the grid is not this idea: it gives wrong candidates a free fitting knob.

## Attempts

### 2026-11-27: zero-training grid on frozen Forward-v4.0 (lead, b24fce2b)

Grid [10, 20, 30, 40, 55, 75] eV, per-candidate logsumexp and per-scan query-shared posterior, on H1-K128 (0% CE)
and NP500-K128 (64% missing). Running. A null here is weak evidence: the frozen model's CE conditioning was trained
mostly on NaN energies.

Failure locus: pending


### 2026-12-03: trunk-once anchored query-shared latent-CE + stepped-CE superposition on Forward-v5-10xData-ZeroCE (forward/latent-ce-zeroce)

Evaluated trunk-once multi-CE readout (`1.31x` 6-grid / `~1.45x` 4-grid+native single-pass time via CUDA events, `~+0.4m/400q` on `2xT4`) on `Forward-v5-10xData-ZeroCE` (`runs/forward/v5_10x_zeroce/ema_fixed.pt`) across `H1-K128` (`154q` 0%-CE), `NP500-K128` (`500q`), `SwapGuard NP500-k64`, `EnvNP` all-250 real timsTOF NPs, and `W1-locked-1,181`.
- Zero-parameter anchored query-shared per-scan posterior `anch_50_20_b8` (`{native, 15, 30, 45, 65} eV`, `p_native=0.50` on CE-present / `0.20` on missing CE, `beta=8.0`) wins monotonically across all 5 unsealed panels: `EnvNP` all-250 `0.20302 -> 0.21771 (+0.01469* SIG)` (resolving an effective-CE shift on real timsTOF NPs vs `e180`: `q_s` keeps `90.4%` on `native` for `e180` stepped vs only `48.1%` on `EnvNP`), `H1-K128` `0.22898 -> 0.24195 (+0.01297* SIG; qsh7_unif_b8 0.24313 +0.01415* SIG)`, `W1-locked-1,181` `0.46593 -> 0.46763 (+0.00170)`, `NP500-K128` `0.63000 -> 0.63188 (+0.00188; Z320 +0.00268)`, and `SwapGuard` PASS (`0.6344/0.0967/rho 0.179` vs stock `0.6322/0.0942/0.192`).
- Stepped-CE physical superposition proved causally: native peak-level mixture beats scalar `40 eV` collapse (`+0.00871` `EnvNP` stepped, `+0.01316` `W1` timsTOF stepped) and beats scan-level `log(mean p(S|G,e))` (`+0.0017..+0.0032`).
- Shortlist-conditioned posterior recovers true calibrated CE on timsTOF with `MAE 4.30 eV / rho 0.8927` (ahead of 44-feature V4-clean `HistGBR` `5.41 eV / 0.8312`), while naive single-energy `e_hat` plug-in hurts `-0.033` on NP500 QTOF due to losing the 3-node quadrature hedge.
- Implemented as opt-in `with_latent_ce=True` in `score_forward_v5_tta_live` (`src/casmi/forward/latent_ce.py`, `src/casmi/v8_unify/serve_engines.py`, `8/8` unit tests PASS).
[Record](../experiments/2026-12-03_forward_latent-ce-zeroce.md)

Failure locus: none
