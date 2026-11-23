---
date: 2026-11-22
line: omni-scale
arm: qtof-gain-split-acquisition-rows-not-mass-sigma
status: completed
result: kin2's np gain from serving as qtof (+.016 RR@25, truth +.047 SD) comes from qtof's acquisition rows (energy, transmission, floor and r_domain together: .92 of the truth shift, .78 of dRR), not its mass sigma or offset (.30 of the truth shift, dRR −.004), nor Q's domain offsets (.03). The e180 cost comes from the same rows (1.76× of A4's truth shift), and qtof's wider sigma offsets part of it (+.13 SD). Swapping every per-domain tensor reproduces forced qtof exactly. So the fix is the calibration refit, not a serve-time sigma correction (lead's rule)
topics: omni, instrument-shift, domain-token, forward-model, kaggle-serving
parent: 2026-11-22_omni-scale_physics-keyed-omni-retrain-no-domain-token.md
code: none (checkpoint row swaps in scratch); casmi.omni.evaluate score
runs: kin2 ema_2822 fp16 and row-swapped copies; mlq 23387, 23395 and the corrected re-read (omniscale-sigsplit-ts2)
scratch: data/tmp/omniscale_20261121/sigsplit/{prediction.md, read.py, read.json, ckpt/}
---

## 2026-11-22: qtof-gain-split-acquisition-rows-not-mass-sigma (omni-scale)

**Question (lead, 61d8b054).** Serving W1's timsTOF spectra as qtof gains on np. Does the gain come from qtof's
wider mass sigma and offset, which a serve-time sigma correction could reproduce, or from its energy and
transmission rows, which would need the calibration refit?

**Prior records.**
- `2026-11-22_omni-scale_forced-domain-w1-read-qtof-token-on-np.md`: the gain is calibration-route.
- The R probe (`2026-11-22_omni-scale_what-omni-s-readout-r-reads-on-np-spectrum-swap-and-structure-only.md`):
  serving as qtof moves np's R by .51 of its SD.
- The physics-keyed record, step 0: no e180 prior in any channel.

**Prediction.** Registered before the read in `sigsplit/prediction.md`, with the lead's rule.

**Treatment.** kin2's checkpoint has 20 per-domain tensors. Each arm copies the checkpoint and overwrites the
timstof row with qtof's, or the reverse for A3. The arms are read on the forced-domain W1 tables, which differ only
in `domain_id`.
- A1: timstof, as is.
- A2: E's mass rows (offset_ppm, log_sigma_ppm, log_sigma_abs). A2s swaps sigma only and A2o the offset only.
- A5r: the acquisition rows (t0, beta, scale, gamma, u1/u2_unknown, beta2, scale2, r_domain, tau, tau_slope,
  precursor and precursor_slope, floor, log_detect, log_t_domain).
  - A5 is the same without r_domain, and A8 is r_domain alone.
- A6: Q's domain_out row.
- A7r: all 20 tensors (the validity check).
- A3: the qtof table with timstof's sigma.
- A4: the qtof table, as is.

**Evaluation.** Each arm is paired per query against A1:
- dRR@25 (90% bootstrap);
- the mean truth shift in within-query z-score, and its share of A4's;
- the within-query SD of the change in R, over SD(R).

| arm | np dRR | np truth dz (share of A4) | e180 dRR | e180 truth dz (share) | pub dRR |
|---|---|---|---|---|---|
| A4 all → qtof | +.016 [−.004, +.037] | +.047 (1.00) | −.027 [−.039, −.014] | −.216 (1.00) | +.004 |
| A7r every per-domain tensor | +.016 | +.047 (1.00) | −.027 | −.216 (1.00) | +.004 |
| A2 mass rows | −.004 [−.014, +.006] | +.014 (.30) | −.000 | +.129 (−.60) | +.007 [+.001, +.013] |
| A2s sigma only | −.005 | +.011 (.24) | −.000 | +.121 (−.56) | +.008 |
| A2o offset only | −.001 | +.018 (.39) | +.002 | +.012 (−.05) | −.000 |
| A5r acquisition rows | +.013 [−.008, +.035] | +.043 (.92) | −.026 [−.040, −.014] | −.381 (1.76) | −.001 |
| A5 acquisition less r_domain (exploratory) | −.005 | +.039 (.83) | −.031 | −.361 (1.67) | −.002 |
| A8 r_domain alone | −.007 | +.001 (.02) | −.004 | −.038 (.18) | −.000 |
| A6 Q's domain_out | +.003 [+.001, +.005] | +.001 (.03) | −.003 | −.007 (.03) | −.001 |
| A3 qtof, timstof sigma | +.012 [−.011, +.035] | +.054 (1.16) | −.023 | −.366 (1.69) | −.001 |

**Validity.**
- A7r equals A4 on every stratum to the fourth decimal, so nothing outside these 20 tensors reads the domain.
- The first A7 missed r_domain, which has 9 rows (the swap filter took tensors with 8). It read np dRR −.000 and
  failed the check. This was disclosed in `prediction.md` before any share was read.

**Calls against the predictions.**
- **np truth shift, share of A4's:**
  - A2 .30 (predicted .45 [.15, .80]) and A2s .24 (.35 [.05, .70]): held.
  - A2o .39 (.10 [−.10, .35]): falsified high.
  - A5r .92 (.45 [.15, .80]): falsified high.
  - A6 .03 (.10 [−.10, .30]): held.
  - A3 loses −.16 of the gain (predicted .45): falsified, because A3 keeps all of it.
- **e180:** A2 carries −.60 of the cost, against a predicted +.40, so it is the opposite sign. A5r carries 1.76,
  against .45: falsified.
- **np dRR:** A2 −.004 (predicted +.008 [−.005, +.02]) and A5r +.013 (+.008 [−.005, +.02]): held.
- **The lead's rule.**
  - A2 recovers .30 of the truth shift and none of dRR, under the .60 bar, so it is not a serve-time sigma
    correction.
  - A5r recovers .92 and .78, so the energy, transmission and floor rows carry the gain, and the calibration refit
    goes ahead as specified.

**Reading.**
- qtof's np gain lives in the acquisition rows: how energy maps to fragmentation, isotope transmission, and the
  detection floor.
- r_domain matters only together with the other acquisition rows. Alone it does nothing (A8), but leaving it out
  turns A5's dRR from +.013 to −.005.
- The same rows cost e180 more than A4 does (truth −.38 against −.22). qtof's wider mass sigma recovers part of that
  on e180 (A2's +.13), so A4's e180 cost is the net of the two.
- That makes the refit's target concrete: timstof acquisition rows that serve NP spectra as qtof's do without
  e180's loss. Fitting them on training e180 and NP spectra together is the lead's specification. Leaving the mass
  rows at timstof's is correct for np (A2 adds nothing there).
- On pub, qtof's sigma on timstof-labelled public spectra gives +.007 [+.001, +.013]. That is small and not
  pursued.

## 2026-11-22 · the refit is not run (lead, abd44053): closed pending board probe B
- **Approved after this split:** the lead approved two refits of timstof's acquisition rows as a pair:
  - (a) under omni's objective;
  - (b) through R's gradient, with a held-out NP read.
- **Why they don't run.** A data check before any code found almost no NP data to fit on:
  - Roster v2's training timsTOF holds 171,037 enveda-180 bags and 125 enveda-np-examples bags (541 scans).
  - 121 of the 125 are W1 np truths' molecules. With W1 excluded by ik14, 4 NP bags remain.
  - So "training e180 + NP" is e180 alone, and kin2's timstof rows were fit on it already.
  - No labelled NP timsTOF set lies outside both W1 and training:
    - eval's enveda-np-examples bags are W1 np;
    - the test's 400 are unlabelled;
    - np500's public spectra are qtof (domain 1).
- **What was left to buy.** Over all → qtof, the refit's only upside was avoiding e180's cost. That is −.027 on
  e180, about .004 on the board mix. The forced-domain record agrees: the np-only routing oracle gives +.0209
  against all → qtof's +.0214.
- **Status.** The calibration line is closed for omni, pending the board score of kaggle's probe B (58756070), which
  serves all → qtof with the qtof switches engaged. Reopen it if probe B shows a board gain and a labelled NP
  timsTOF set outside W1 appears.
