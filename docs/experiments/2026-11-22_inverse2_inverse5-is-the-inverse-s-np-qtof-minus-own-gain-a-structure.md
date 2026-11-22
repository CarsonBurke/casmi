---
date: 2026-11-22
line: inverse2
arm: inverse5-is-the-inverse-s-np-qtof-minus-own-gain-a-structure
status: unknown
result: unknown
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (agent inverse2; brief `docs/briefs/2026-11-21/new-lines.md` "inverse2"; code `scripts/inverse2/`; scratch `data/tmp/inverse2_20261121/`)
---
### 2026-11-22 · inverse5: is the inverse's np qtof-minus-own gain (+.138) a structure prior or spectrum calibration? (lead, shortcut audit red team) · registered before the read

Two stories fit the token read (`kaggle_20261122/token`, v3_frag's inv_mean on S2o-nbL's shortlist, RR@25: np own .065,
qtof .203). (S) Structure prior: the timstof row, trained only on Enveda-180 spectra, carries "prefer e180-like
structures", whatever the spectrum. (C) Calibration: np timsTOF spectra (median 141 peaks) are read badly under a row
calibrated on e180's (209), so any other token helps (orbitrap +.099, unknown +.078 on np).
- Delta: D(q, c) = inv_mean under qtof minus under timstof, for every query (all 2,749 were scored under both), demeaned
  within the query (only within-query differences move a rank). Under S, D is mostly a candidate effect a(c), the same
  for every query and pool; under C it depends on the query's spectrum.
- Reads (`scripts/inverse2/token_sides.py`, CPU):
  1. Candidate fixed effect: on rows whose ik14 is on two or more queries' lists, the share of demeaned D's variance
     predicted by that candidate's mean D over the other queries (leave-one-query-out R^2), overall and on np rows.
  2. e180-likeness: a structure-only LightGBM probe (Morgan bits) of "has Enveda-180 training spectra" against other
     training structures of v3_frag's split, cross-fitted on four formula folds and applied out of fold. Reported: the
     within-query correlation of demeaned D with it, by pool, and the slope of D on it.
  3. Calibration: per query, the gain (RR qtof minus RR timstof) and the within-query SD of D against the query's
     spectra's peak count, by pool. pub queries span 8 to 200+ peaks under one forced token, which is the natural
     experiment.
  4. The np gain (qtof minus own) by the truth's e180-likeness tercile.
  5. Counterfactual: own plus the structure-only part b * e180-likeness(c), with b fit on the other pools, recovers what
     share of np's +.138.
- Predictions:

  | read | prediction |
  |---|---|
  | 1. LOO candidate-effect R^2, all shared rows | .35 [.15, .60] |
  | 1. same, np rows | .25 [.05, .50] |
  | 2. within-query corr(D, e180-likeness), np / e180 / pub | -.20 / -.20 / -.15, each [-.40, -.05] |
  | 3. corr(per-query gain, peak count), pub | -.05 [-.20, +.10] |
  | 3. same, np | -.05 [-.25, +.15] |
  | 4. np gain, truth e180-likeness low / mid / high tercile | +.20 / +.14 / +.06 |
  | 5. share of +.138 recovered by the structure-only part | .40 [.15, .70] |

- Decision: S if read 1 is at .30 or more, or read 2 is at -.15 or below in all three pools, with the read 4 terciles
  falling. Then the token-free retrain (S1) is the fix, and matched-structure negatives under each domain are the
  follow-up. C if read 1 is under .10, read 2 is above -.05, and peak count tracks the per-query gain at |r| .20 or
  more. Then calibration is the fix: train timstof on more than e180's spectra, or condition on peak statistics.
  Anything between: both, sized by read 5.

#### Revision after its red team (before any run; the first job was stopped in the queue, unrun)

The red team, from the code (`model.py`: score = scale * <z_mol(c), unit spectrum embedding>):
- Read 1 cannot separate S from C as stated. A candidate effect shared across queries is a common component of the
  embedding shift d_q = e_qtof - e_timstof, which acts on every query as the same a(c) = <z_mol(c), u>: a
  query-independent structure preference, whatever its origin. So S is defined operationally as the common part of
  d_q, and C as the spectrum-dependent rest, and both are measured in embedding space.
- Peak count enters capped at 128 (52% of np spectra and 68% of e180's are at the cap), so 141 vs 209 mostly vanishes
  inside the model. Clipped peak count and intensity entropy replace it.
- Read 2 is confounded: under C a better reading lifts truth-like candidates, and np truths may be e180-like. It is
  now read net of Tanimoto to the truth, beside exact membership as an e180 training structure.
- Read 5's cross-pool effect defaulted to 0 on 84% of np rows. It is replaced by the exact counterfactual below.
- Shared candidates are 97% same-formula, so read 1 leaves out every query of the row's own family.
- Gain reads were zero-inflated by unlisted truths: now listed truths only, with log-rank change. Intervals resample
  families. A null truth e180-likeness no longer falls into "high".

Added (`token_shift.py`, CPU: every query spectrum embedded under timstof, qtof, orbitrap and unknown, as
`score_joint` encodes them; `token_counterfactual.py`, GPU about 3 min: np's shortlist rescored under timstof plus a
shift vector, with "full", each spectrum's own shift, required to reproduce qtof within the rescore's noise):

| read | prediction |
|---|---|
| cos(u_np, u_e180) / cos(u_np, u_pub) | .60 [.30, .85] / .55 [.25, .85] |
| share of np's sum ||d_q||^2 explained by u_other (e180 and pub's mean shift) | .30 [.10, .55] |
| statistics map (clipped peaks, entropy, m/z, adduct; fit on e180 and pub) beyond the constant, np spectra | +.05 [.00, .15] |
| cos(u_np, u_e180 reweighted to np's statistics) | .65 [.35, .90] |
| counterfactual share of np's qtof - timstof RR gain: u_other | .45 [.15, .80] |
| same: u_np (np's own common shift, the upper bound of any query-independent fix) | .65 [.35, .90] |
| same: statistics map | .50 [.20, .85] |
| read 2 net of Tanimoto to the truth, np / e180 / pub (standardised slope on e180-likeness) | -.05 / -.05 / -.03, each [-.15, +.03] |

Decision, replacing the one above: the counterfactual decides. S if u_other recovers .5 or more of the gain, or u_np
recovers .7 or more with the statistics map adding under .15 over u_other: the token-free retrain (S1) is the fix. C if
u_np recovers under .3 while the statistics map recovers .5 or more: calibration is the fix. Between: both, in those
proportions.
