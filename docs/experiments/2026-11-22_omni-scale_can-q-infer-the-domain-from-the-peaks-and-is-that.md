---
date: 2026-11-22
line: omni-scale
arm: can-q-infer-the-domain-from-the-peaks-and-is-that
status: unknown
result: unknown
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

