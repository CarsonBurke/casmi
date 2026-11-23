---
date: 2026-11-22
line: omni-scale
arm: physics-keyed-omni-retrain-no-domain-token
status: stopped
result: stopped after step 0. omni carries no candidate-level e180 chemistry prior on any channel measured: the token (0a: m1 np −.031, e180 +.023 SD; kin2 −.028 and +.038), the raw peak count (0b α: ≤ .007) and the CE list (0b β: +.036 and +.028), against a registered bar of .15 SD; R² ≤ .012 throughout; the token's np effect is calibration-route, so the physics-keyed retrain has nothing to remove (lead's rule)
topics: omni, domain-token, instrument-shift, shortcut-leakage, spectrum-density, forward-model, training-recipe
parent: 2026-11-22_omni-scale_forced-domain-w1-read-qtof-token-on-np.md
code: src/casmi/forward/kinetics.py (Acquisition), src/casmi/omni/{emission,query,data}.py, src/casmi/spectra.py, the kinetics ktrain (branch rung2-kinetics, 08894473, unmerged)
scratch: data/tmp/omniscale_20261121/physkey/
---

## 2026-11-22: physics-keyed-omni-retrain-no-domain-token (omni-scale)

**Question.** Every timsTOF training spectrum is Enveda-180: 822k of the corpus's 823k timstof spectra, 47% of
training. So omni's domain token is a library identity, and it carries an e180 chemistry prior that doesn't depend
on the peaks. The evidence:
- dev np read under the qtof token: +.138 (lead notes, 22716);
- omni forced to qtof: +.031 on np unknowns, −.007 on e180 (the parent record).

If omni is retrained so that no table keys on anything that names a library, and every row keys on measured
physics shared by several libraries, does np rise without serving a foreign token? And what does e180 give back?

**Prior records (`records find domain-token`, `find --topic instrument-shift`, 2026-11-22).**
- The token's cost has been measured three ways:
  - omni's domain swap on m1: np C2+C3 DiD +.039 [−.005, +.087] (2026-11-21 m1-audit);
  - calib's paired DiD +.058 [+.010, +.101], with m1 holding e180 under the relabel (−.005) (2026-11-22 step-0);
  - forced qtof on the board mix +.021 [+.004, +.039] (parent).
- The inverse's timstof row is likewise an e180 identity: qtof swap on npx W1 +.077 (2026-11-08 weight-space).
- Bound on the gain: omni-full found that omni's np weakness is mostly chemistry, not acquisition: e180 at np's
  acquisition .751 against np .276, and within-pub instrument/CE moves under .10 (2026-11-21 why-omni-is-weak-2). So
  this arm can recover the token's share (about .03–.06), not the np gap.
- Caution on transfer: the inverse's domain remap gained np +.0195 at Stage 2 but cost the weighted headline −.003
  and the LB mix −.011 (2026-11-09 second-lead-takeover). A token fix must be read through the board-mix weights,
  not np alone.
- Density as a covariate: omni-p512 found no dose response to peak count (2026-11-20 omni2), and one warm epoch
  didn't refit the floor. That is a further reason the floor goes in at the kin stage.
- kaggle's which-domain-token record is pre-registration only; nothing has been read.

**Where the token enters today (inventory, 2026-11-22).**
- Acquisition, per domain D = 8:
  - u1 rows: t0, beta, u1_unknown (D × adduct class);
  - scale and gamma, the energy map;
  - u2 rows: beta2, scale2, u2_unknown;
  - r_domain, a free R_DIM embedding with no physics form, the most shortcut-prone table;
  - tau and tau_slope (rho = m_ion/m_prec splines);
  - precursor and precursor_slope;
  - the floor and log_detect;
  - log_t_domain (isotope transmission).
- Emission: offset_ppm (domain × polarity), log_sigma_ppm, log_sigma_abs.
- Q: domain_out, an 8 × SPEC_OUT embedding added to u1, u2, r, floor and rho per slot.
- The drop bit reaches only r_domain and domain_out. Every other table reads the true domain even when the bit is
  set.

**Design.** One change at the source, plus two removals.
1. **Physics key in place of the domain.** A fixed map from domain to an acquisition class, every class populated by
   several libraries:
   - `beam` (collision-cell CID): timstof, qtof, qqq. 11+ libraries; qtof alone holds riken, gnps, massbank, mona,
     spectraverse and msdial.
   - `hcd`: orbitrap, 8 libraries.
   - `trap` (resonant CID): iontrap, itft.
   - `unknown`.
   TimsTOF's fragmentation is collision-cell CID, physically a Q-TOF's. Its separate row is what let a library hide
   behind an instrument name.
   - Every per-domain table becomes per-class: the Acquisition rows, the emission's calibration rows and Q's
     domain_out.
   - It is applied once where `domain_id` is produced for the model (the collate's `s_domain`/`u_domain`), so no
     table can see the raw domain.
   - The emission's mass-error rows (offset_ppm, sigma) key on resolution × polarity instead (corpus `high_res`,
     shipped in the store, which drops it today). `ppm` itself is label-derived and stays out.
2. **r_domain removed.** It has no physics form; r(x) keeps the adduct embedding.
3. **Floor and detection from peak density.** m2's `floor="density"` curve, shared by every class, over raw peak
   count, with the class row beside it.
   - Density identifies e180 within `beam` (median 209 peaks against 14 for qtof).
   - But the curve is 30 scalars of a chemistry-independent threshold. It can't carry a candidate-dependent prior.
     The probe below checks that.
4. **Train-time token-free.** The drop bit maps to `unknown` for every table, not only r and domain_out, at
   cond_dropout .2 (kin2's rate). Serving uses the class; `unknown` is a real class for 31k corpus spectra.
5. **A kin-stage retrain, not a warm start.** kin2's rows are the shortcut, and arm A showed a warm net stays at its
   stationary point (attn-res record). Then omni's m-stage on m2's kmine2 plan and recipe.

**What leaks remain, and the checks.**
- Q reads the peaks. It can still infer "dense, e180-like" from them (the domain-from-peaks record: AUC .82–.86,
  though pinning that direction moved no np top1 at m1).
- Checks, registered with the run:
  - (i) **Source probe.** A logistic probe from Q's spec_out and r(x) to the library, inside `beam`, group
    cross-fitted. Bound: AUC excess over a physics-only probe (peak count, CE, pmz, adduct) ≤ .02, compared against
    m2-ctl's probe.
  - (ii) **Within-precursor shuffle.** Spectra swapped between e180 and public qtof at matched precursor m/z and
    adduct. The score shift on a fixed candidate set should not depend on the spectrum's source beyond its peaks:
    the e180-vs-public shift difference, compared against m2-ctl's.
  - (iii) **Own-serving read.** W1 by stratum, served with each spectrum's own class (no token choice left to make),
    paired per query against m2-ctl served native and m2-ctl served all → qtof.

**Prediction (registered now, before any code).** RR@25, paired per query, against m2-ctl served native:
- np/C2+C3: +.04 [+.00, +.09]. The token's np cost, recovered without a foreign token. At least the forced-qtof
  +.031, since nothing in the model keys on e180 now.
- np/C1: +.02 [−.03, +.07].
- e180/C2+C3: −.03 [−.07, +.00]. The e180 prior is gone; its peaks-only signal stays.
- pub/C2+C3: .00 ± .015. pub is qtof or orbitrap either way, and qtof's rows are now shared with e180.
- Board mix (np .75 / e180 .14 / pub .11): +.025 [−.005, +.06]. Against m2-ctl served all → qtof: +.005 [−.02, +.03].
- Probe (i): excess ≤ .02, against m2-ctl's ≥ .10.
- The arm fails if np/C2+C3 < +.01 while probe (i) passes: the token was not the np gap's cause, and the domain-route
  reading would be wrong. It is a shortcut still if probe (i) fails: then density or Q carries the identity, and the
  next step is a source-adversarial head on Q.

**Price.**
- Code:
  - the kinetics ktrain port first. It lives on branch rung2-kinetics (08894473, unmerged; the rung2k worktree adds
    127 uncommitted lines);
  - the class map;
  - shipping `high_res`;
  - the drop-to-unknown for every table;
  - r_domain off;
  - tests: the map is total, no table sees a raw domain, the drop reaches every table.
- GPU:
  - kin stage at kin2's recipe, 16,400 steps at ~31 ms, ~38 min wall with plan and reads;
  - the m-stage at ~12 min;
  - the W1 reads at ~8 min (three tables).
  - Total ≈ 60 GPU-min.
- CPU: probes (i) and (ii), ~10 min.

### 2026-11-22 · revision after the red team (supersedes the checks, predictions' failure rule and price above)
The red team's findings, each checked against the code or corpus it cites:
1. **Removing r_domain doesn't close the r(x) channel.** Q's spec_out writes dr (R_DIM 8), which is added to r(x)
   (`emission.py:165-166`), and every candidate's fragment rows dot r(x) (`kinetics.py:70`, ROW_TERMS). Q reads
   peak count, raw count, the cut flag, log_floor, CE, pmz and adduct (`query.py:317-337`). Identity inferred from
   the input therefore still reaches a candidate-dependent term.
2. **Identity is decodable from physics alone, so probe (i) can't fail.** Within beam, held-out AUC is .997 from
   peak count, CE, pmz, adduct and polarity; .9996 with the floor. Single channels: CE .924 (the stepped set
   20/40/60 covers 213k e180 spectra and no public one), pmz .882, count .879. 68% of np-examples read P(e180) > .5.
   - So "decodable" isn't the test. "Used to rank candidates" is.
   - The failure rule "np < +.01 with the probe passing → the token wasn't the cause" would misread a prior that
     moved into Q.
3. **Check (ii) pairs different molecules.** e180 and public qtof share 7 molecules, so a within-precursor swap
   measures how well the peaks fit, not the source.
4. **The comparison against m2-ctl is confounded.** A fresh kin stage plus six changes. It needs a same-recipe
   kin retrain with raw domain keys as control.
5. **The class map is mostly right.** But beam is 69% e180, so its rows fit e180's calibration. qqq (low-res, V or
   unknown CE units, unit isolation) and Shimadzu IT-TOF (resonant CID, mapped to qtof by `domains.py:16`) don't
   belong in beam.
6. **unknown, trained at .2 dropout, fits the ~47% e180 mixture.** It isn't neutral for the 31k real unknowns.

Prior evidence that bears on the fix:
- inverse's serve-time dense→public render lost everywhere (22829: np render+qtof − qtof −.027 [−.045, −.010],
  e180 −.066 to −.079; handoff inverse-5.md). Rendering peaks destroys signal, and the lead rejected noise-peak
  augmentation (inbox/inverse.md:140). Input-side de-identification is out.
- The inverse line's chosen fix is a training-only cross-fitted source prior (S1-APF): an explicit per-source
  chemistry term b absorbs the gradient incentive to learn the prior, and is dropped at serving. That works
  whatever channel carries identity (token, dr, density, CE), which answers findings 1 and 2. omni-scale's own
  m1-negatives record already proposed "origin as a training-only offset" for m2.

**Revised plan.**
- **Step 0a (CPU, now).** The token channel's use, on m1, from the forced-domain tables.
  - Per candidate: z(score | timstof) − z(score | qtof), within query, regressed on candidate features: e180
    membership of its structure, NP-likeness, mass, amide/aromatic/stereo counts (inverse's f_feat.py axes).
  - Read by stratum (np, e180). It gives the e180-prior slope omni's token carries, comparable to inverse's
    +.75 SD.
- **Step 0b (~8 GPU-min).** Q's metadata channel, on m2-ctl once trained.
  - Counterfactuals that leave the kept peaks untouched: (α) raw peak count and the cut flag set to public-like
    values; (β) e180's stepped CE set relabelled as one CE (this moves legitimate energy physics too, so it is
    read only through the slope, not the score).
  - The same per-candidate slope regression. A slope near 0 under α and β, with a large slope under the token,
    means the token is the channel, and step 1's class map plus dr-off suffices. A slope under α or β means the
    prior also lives in Q, and the source prior below is required.
- **Step 1 (the retrain, after step 0).**
  - The class map: beam = timstof + qtof less IT-TOF; qqq its own class with the low-res rows; IT-TOF to trap.
  - r_domain off.
  - dr removed from Q's spec_out. du1, du2, the floor shift and rho are per-spectrum calibration scalars and stay.
  - The density floor.
  - A training-only cross-fitted source-chemistry offset b(source, candidate), dropped at serving (S1-APF's form,
    on omni's matching CE), if step 0 shows the prior outside the token.
  - Control: the same kin-stage recipe with raw domain keys and the same seed.
- **Pass/fail.**
  - The slope regression (step 0's) at serving, on np and e180: |slope| ≤ 1/3 of the control's.
  - The board mix against the control, paired per query.
  - np/C2+C3 ≥ the control served all → qtof (that is, no foreign token is needed).
- **Price.**
  - The rung2-kinetics ktrain port.
  - Two kin stages (~38 min each) plus two m-stages (~12 min each) plus reads (~8 min): ≈ 110 GPU-min.
  - Step 0: ≈ 8 GPU-min plus CPU.

### 2026-11-22 · step 0a on omni-kin2, the served omni (the lead's release question)
kin2 ema_2822 at fp16, scored on the forced timstof and qtof W1 tables (mlq 23206, 140 s). The slope is
token_slope.py run for kin2 (slope/token_slope_kin2.json), on the same rows as m1's 0a. The prediction was
registered in slope/prediction.md before the read.

| model | pool | queries | shift SD | e180-member gap (SD, 90%) | R², 9 axes | axes with abs(β) ≥ .03 |
|---|---|---|---|---|---|---|
| m1 | np | 248 | .268 | −.031 [−.072, −.006] | .008 | fsp3 −.10, stereo +.07 |
| kin2 | np | 248 | .264 | −.028 [−.062, −.005] | .007 | fsp3 −.10, stereo +.08 |
| m1 | e180 | 628 | .130 | +.023 [+.017, +.027] | .003 | none |
| kin2 | e180 | 628 | .135 | +.038 [+.032, +.044] | .005 | in_e180 +.04 |

- **Calls.**
  - e180 gap: +.038, inside its band [+.02, +.18] near the low end.
  - np gap: −.028, just inside its band [−.03, +.10]; the predicted sign was wrong.
  - R² inside both bands.
  - The registered rule calls kin2 calibration-route, like m1. Both gaps are within ±.05 of m1's; the np gap's lower
    bound is below zero, not above +.05; the e180 gap is well under +.15.
- **The served omni has no candidate-level e180 chemistry prior.** On e180 queries its token lifts members over
  non-members by .04 SD, against the inverse's +.75. On np queries it doesn't lift them at all.
- **How this fits the route surgery's "kin2's label carries e180" (calib −.048 top1 under the relabel).** That loss
  is rank-level. A calibration change that is nearly uniform over a query's candidates can still move the truth's
  rank where the margins are thin, which they are on e180 at .76 RR. Whether the truth itself moves was not
  measured here (truth_shift is unset). So "carries e180" means kin2's e180 accuracy depends on the timstof
  calibration. It does not mean the token prefers e180 molecules.
- Scope: there are only 149 e180-member candidate rows on np, so the np gap rests on those 149 rows.

### 2026-11-22 · step 0b: Q's metadata channel on m1 (mlq 23205, 203 s)
m1 ema_2832 at fp16 is scored on the native W1 table and on two counterfactuals. Only the np and e180 query spectra
are changed; the kept peaks are untouched.
- **α:** the raw peak count is set to the kept count, with no cut flag.
- **β:** each multi-CE spectrum's CE list is replaced by its mean.

The shift is z(native) − z(counterfactual). It goes through the same 9-axis within-query regression as 0a, and RR@25
is paired per query (`slope/slope_0b.py`, `slope/slope_0b.json`). The predictions were registered in
`slope/prediction.md` before the build. 0b ran on m1, not on m2-ctl as the revised plan said, because the m2 pair is
still queued.

| arm | pool | changed RR queries | shift SD | e180-member gap (SD, 90%) | R², 9 axes | dRR@25, counterfactual − native |
|---|---|---|---|---|---|---|
| α | np | 36 | .036 | .000 [−.006, +.006] | .007 | +.000 [−.006, +.007] |
| α | e180 | 36 | .027 | +.007 [+.007, +.009] | .012 | +.003 [−.001, +.007] |
| β | np | 74 | .130 | +.036 [+.020, +.061] | .004 | −.003 [−.016, +.012] |
| β | e180 | 79 | .076 | +.028 [+.024, +.031] | .006 | −.002 [−.010, +.006] |
| token (0a, reference) | np | | .268 | −.031 | .008 | |
| token (0a, reference) | e180 | | .130 | +.023 | .003 | |

- **Calls.**
  - α:
    - Gap |·| < .03 on both strata: held.
    - R² < .005: falsified marginally (.007 and .012), on a shift whose SD is .03. That is about 1/8 of the token's,
      so the fitted part is about .003 SD.
    - RR within ±.01: held.
  - β:
    - The shift SD is larger than α's: held.
    - Gap |·| < .05: held (+.036 and +.028).
    - R² < .01: held.
    - e180 RR −.002, inside −.01 [−.03, .00]; np within ±.02: held.
  - No coefficient other than in_e180 reaches |β| ≥ .03.
- **By the registered rule,** an e180-member gap ≥ .15 SD under α or β would have put a chemistry prior in Q's
  metadata path. The largest gap is +.036, so the prior question is closed for omni.
  - m1 and kin2 carry no candidate-level e180 chemistry prior: not through the token (0a), the raw peak count (α) or
    the CE list (β).
  - The token's np effect is calibration-route.
- **What this does to the retrain.**
  - Step 1's purpose here was to remove a prior that step 0 now finds absent on every channel it measures. So the
    physics-keyed retrain is stopped, as the lead's rule says ("small: report and stop").
  - The training-only source offset isn't needed.
  - The calibration finding stands. The lead's follow-up for it (refit timstof's calibration rows on training e180
    and NP spectra, read against all → qtof) is the open omni item, not this retrain.
