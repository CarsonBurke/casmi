---
date: 2026-11-22
line: omni-scale
arm: physics-keyed-omni-retrain-no-domain-token
status: planned
result: pre-registration only: physics-keyed omni retrain from the kin stage (timstof merged into a beam-CID class, r_domain removed, density floor, drop-to-unknown on every table); predicts np/C2+C3 +.04 [+.00, +.09], e180 −.03 [−.07, +.00], board mix +.025 against m2-ctl native; ≈60 GPU-min plus the rung2-kinetics ktrain port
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
