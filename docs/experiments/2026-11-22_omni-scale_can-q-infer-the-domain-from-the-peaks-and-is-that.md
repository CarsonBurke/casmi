---
date: 2026-11-22
line: omni-scale
arm: can-q-infer-the-domain-from-the-peaks-and-is-that
status: completed
result: "spec_out dr separates timsTOF from qtof at matched density (AUC .82-.86), confounded with dataset; pinning that direction to qtof moves no np top1 (RR DiD within ±.002): not a lever"
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
---
### 2026-11-22 · omni-scale: can Q infer the domain from the peaks, and is that a chemistry prior? · registered before the read
Scripts: data/tmp/omniscale_20261121/qprobe/{dump,probe,intervene}.py. Red team's point (lead): Q's per-spectrum
calibration output is `spec_out(cat[tok, z]) + domain_out(dom)` (query.py), and tok reads the peaks. So dr, which
offsets the chemistry route r(x), can carry the domain without the token. Step 0's route surgery (the token's per-domain
rows) cannot see this route. Corpus timsTOF has a median of 209 peaks against 5–66 for qtof.

**Probe (W1 query spectra, m1 ema_2832 and kin2 ema_2822, fp16).** Cross-fitted logistic AUC for timsTOF vs qtof,
5 folds grouped by query. Predictions (mine; the lead's where marked):

| features | m1 | kin2 |
|---|---|---|
| log peak count alone | .95 | .95 |
| dr including domain_out | ≥ .99 | ≥ .99 |
| spec_out's dr alone | .95 | .94 |
| z | .95 | .94 |
| spec_out's dr + log peak count | .97 | .96 |
| spec_out's dr within log-peak-count deciles | **.80** (.70–.90); lead: **.75** | .78 |

Both predictions say the spectra carry the domain beyond density (noise floor, adducts, mass precision). If so, a
calibration-only token (arm c) does not close the route by itself.

**Intervention (lead's addition: domain-predictive is not the harm; does that direction reach truth-vs-decoy?).**
- w_hat is spec_out dr's timsTOF-vs-qtof direction, fitted with log peak count as a covariate.
- On W1's np-pool (timsTOF) queries, each spectrum's dr component along w_hat is set to qtof's mean. Everything else in dr is kept.
- Re-scored with that, against the fp16 reads, by stratum, 90% paired query bootstrap.
- Prediction:
  - m1 np/C2+C3 top1 changes by +.01 [−.01, +.03]; kin2 by about 0; DiD about +.01, unresolved at n = 208.
  - For scale, the token swap moved m1 by +.048 and the base by +.010.
  - pub qtof, the sanity row, changes by about 0.
- Decision:
  - If the DiD is ≥ +.02 with the token swap's sign, m2's domain arm must also neutralise dr's domain direction (for example a density-matched adversary on dr, or a projection in training), not only re-route the token.
  - If it's within ±.01, arm (c) as designed, with this probe kept as a monitor on m2.


### 2026-11-22 · read (jobs 22945 dump, 22960 intervention; probe and intervene-read under cpujob)
Spectra: 3,437 W1 query spectra (2,390 timsTOF, 1,047 qtof) over 1,528 queries, 5 folds grouped by query. Outputs are in qprobe/{probe,intervene_read}.json.

**Probe: cross-fitted AUC, timsTOF vs qtof (m1 / kin2; my prediction in brackets).**

| features | m1 | kin2 | predicted |
|---|---|---|---|
| log peak count alone | .739 | .739 | .95 |
| dr including domain_out | .992 | 1.000 | ≥ .99 |
| spec_out's dr alone | .864 | .866 | .95 / .94 |
| z | .973 | .952 | .95 / .94 |
| spec_out's dr + log peak count | .881 | .868 | .97 / .96 |
| spec_out's dr within peak deciles (one fit scored per bin / refit per bin) | .825 / .861 | .805 / .844 | .80 (lead .75) / .78 |

- **Density.** I overrated how much density separates the domains on W1's query spectra: .74, not .95. So most of what dr carries is not density.
- **Matched density.** spec_out's dr does separate the domains with density held fixed: about .80–.86, near my prediction and above the lead's .75.
- **The direction is confounded.** In W1, instrument is the pool: every timsTOF spectrum is np or e180, and every qtof spectrum is pub. Two controls the agent added:
  - Instrument held fixed, np timsTOF vs e180 timsTOF: dr gives .851 for m1 and .751 for kin2, against .66 for acquisition fields plus peaks.
  - Pool held fixed, pub qtof vs pub orbitrap: .685 for m1 and .736 for kin2, against .63.
  - So m1's dr tells the two timsTOF datasets apart about as well as it tells timsTOF from qtof. What it encodes is a dataset/chemistry signature at least as much as an instrument. Acquisition fields plus peaks separate the instruments better than dr does (.976).
- **Scale.** Along w_hat (fitted with log peaks as a covariate), timsTOF sits .030 / .028 from qtof, with a spread of about .026.

**Intervention: spec_out's dr component along w_hat set to qtof's mean on every spectrum, and a second arm doing the same to the whole dr (domain_out included). One capture per model, against an unpatched control in the same graphs.**
- **top1:** not one query changes in np/C2, np/C3 or np/C2+C3, for either arm or model. My prediction was m1 +.01 [−.01, +.03], DiD about +.01.
- **RR@25, np/C2+C3:** DiD −.0015 [−.0040, +.0009] for the spec_out arm and −.0001 [−.0026, +.0026] for the whole-dr arm. C2 and C3 separately straddle 0, within ±.0022.
- **Sanity, pub qtof:** about 0, as expected.
- **Control vs the existing omni-*-fp16 reads** (W1 alone against W1 with w1-rest and w1-fix, so a different shape family): top1 is identical on np, and RR@25 differs on 1–7 queries a cell by at most .0015.
  - So between these two layouts, the noise on np is far below the .056 the audit names for the route tables. Step 0's paired re-check (jobs 22986, 22987) measures it on the route tables directly.

**Decision (by the registered rule: within ±.01 → no dr neutralisation).**
- dr's domain direction is not a lever on m1's np gap at the dose the data carries.
- m2's domain arm does not need an adversary or projection on Q's dr.
- This does not test a larger dose (replacing all of spec_out's dr with qtof's mean). It also leaves open whether dr's dataset signature is a chemistry prior that hurts in some other way; the probe stays as a monitor on m2.
- **For the lead's condition** ("R kept off domain-calibrated inputs only if the Q probe shows a matched-density domain direction"): the direction exists (.82–.86) but is inert under intervention. I read the condition as being about harm, which the lead's own point (a) supports. So on Q's account, R keeps its inputs.
- **m2's arm, provisional:** (iii) token dropout at .5 plus (i) floor and detection fitted to spectrum density, with no domain row.
  - It is final once step 0's paired re-check confirms calib's np DiD stays above 0. If it crosses 0, a calibration-only token (c) is open again, and I'll weigh it against (i).
