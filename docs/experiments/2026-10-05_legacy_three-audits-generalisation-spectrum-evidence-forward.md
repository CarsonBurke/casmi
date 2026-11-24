---
date: 2026-10-05
line: legacy
arm: three-audits-generalisation-spectrum-evidence-forward
status: completed
result: np regime absent from training (91 NP of ~178.5k timsTOF structures); unseen-DB truth RR e180 .79, pub .65, np .44; generated near-isomers hardest for forward (np top-1 .195 vs .470 DB); failures are prior vs weak evidence
topics: np-chemistry, instrument-shift, forward-model, popularity
moved_from: ABLATIONS.md line 1768 at b2b89c7b
---
### Three audits: generalisation, spectrum evidence, forward fidelity (2026-10-05, analysis, CPU)

Scripts and tables: `data/tmp/audit_general/`, `data/tmp/audit_spectra/`, `data/tmp/audit_forward/`. Unweighted
counts on queries whose truth is in the stage-2 shortlist (np 236, pub 1259, e180 516) unless noted. Each line is
one audit's measurement, not replicated.

- **The test's regime is absent from training.** Of ~178,500 trained timsTOF structures, 91 are natural products
  (COCONUT/LOTUS members); 22 timsTOF training spectra are of CHO-only molecules, against 55 % of np queries.
  Truth RR among database candidates by the inverse joint score, unseen structures: e180 0.79, pub 0.65, np 0.44
  (np minus pub −0.21, 90 % −0.28..−0.15). Not explained by distance to training (held-out NP nearest-neighbour
  Tanimoto 0.73–0.78 against 0.65 for held-out e180; gap persists at matched distance and size) nor by peak count
  (flat across bins). Moderate confidence that it is instrument x chemistry rather than those 250 structures.
- **The models under-fit the real task and do not overfit.** Trained structures are first in their real mass
  window 43 % (NP) to 67 % (e180) of the time by retrieval; winners are dissimilar (median Tanimoto 0.37–0.46).
  The step-5130 EMA peak is the EMA bonus shrinking with the learning rate plus rising CE (overconfidence): raw
  weights' MRR changes by 0.000 to +0.008 from step 5130 to the end in five runs.
- **Generated near-isomers are the forward model's hardest competitors.** Forward top-1 among same-formula
  shortlist candidates, all / database only / generated only: np 0.140 / 0.470 / 0.195, pub 0.196 / 0.639 /
  0.252, e180 0.812 / 0.812 / 0.994. 71–72 % of np and pub same-formula competitors are generated (e180 7 %). No
  model has trained against generated structures.
- **The evidence is intensity on shared peaks, not reach.** The truth's items reach 0.78 of np weight, a random
  same-formula candidate's 0.76 (e180 0.77 / 0.63); every vocabulary extension (4 cuts, more H shifts, a third
  water) lowers the ratio. 64.5 % of np weight is on peaks >= 90 % of decoys also reach (per-peak AUC 0.61;
  e180 28.9 %, 0.72). ~80 % of the truth-versus-winner score difference sits on peaks both reach; peak selection,
  rarity (IDF) weighting and fragment-match counts show no headroom. Ruled out as causes of the np deficit: the
  fragment cap (2 % of np truths), the untrained library embedding and the domain embedding (remaps move np MRR
  by <= 0.02), molecule size, the noise gate.
- **Spectra of a query are unequal and combined equally.** Single-spectrum same-formula MRR on np: [M-H]- 0.27,
  [M+H]+ 0.23, [M+Na]+ 0.15, [M+NH4]+ 0.06, CE > 60 0.06. A pair of opposite polarity adds +0.08 (np) / +0.11
  (pub) over its members' mean; a second collision energy of the same adduct adds 0 on np. Label-oracle best
  single spectrum: +0.11 np over the sum.
- **Cheap rescoring effects (np 236 queries, variant picked on them):** peak weight I^0.65 or the top 32 peaks
  +0.035 MRR on np (pub −0.005 to −0.009); isotope peaks carry 13.5 % of np weight unexplained.
- **Failures are prior against weak evidence.** The final winner is in PubChem in 91–95 % of failures (truth
  30–52 %) and has library spectra in 32–40 % (truth 3–7 %); neither `fwd_ll` nor `joint_mean` prefers the truth
  in 36 %. Analog evidence is the largest np gain on the shortlist (`comb_ana` top-1 0.373 against 0.182 for the
  per-peak readout).

