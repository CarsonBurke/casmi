# v12 plan (2026-10-09)

> Dated execution plan. Preserve its original predictions and gates; results/status are recorded
> in [ABLATIONS.md](../../ABLATIONS.md). Current research hypotheses live in [research.md](../research.md).
> Amend an affected execution protocol explicitly before running it.

Starting point: W1 (`casmi-submit-v10-guided`), public 0.484 (#1). Two tracks: a higher-scoring model, and the
external bias report's concerns. Scripts and logs are in `data/tmp/v12/`; code is in `.worktrees/omni`.

## Constraints carried over

- Each queued job is capped at 29 minutes. Runs that need longer (the inverse model, about 33 minutes) run in
  25-minute sessions: `casmi.inverse.train` `session_minutes` writes `last.pt` and exits, and the next job
  resumes exactly.
- No NIST, NPAtlas, NPASS or HMDB data. Simulated spectra come from our own forward model, which was trained
  on corpus spectra, applied to COCONUT/LOTUS structures (both allowed).

## Bias report: status

1. **Nested guided chain.** The readout → stage-2 path was refit nested per outer fold
   (`casmi.studies.nested_audit`; mlq 12263–12273): nested 0.5418 against standard 0.5410, a difference of
   +0.0008 [−0.0037, +0.0051]. No leak inflates the headline (ABLATIONS.md, v12). The stage-1 → guided-references →
   pool path is not nested. It costs about 70 minutes of GPU per outer fold and remains a documented residual.
2. **Class-mix assumptions.** `casmi.studies.mix_sweep` ran over C1 0.05–0.35, C3 0.10–0.60, non-NP share 0–0.45
   and obscurity 0/0.5/1. W1 stays ahead of the unguided bag8 for C3 ≥ 0.25 (significant at C3 ≥ 0.39–0.5). It
   loses only at C3 = 0.10, by about 0.015, which is not significant.
3. **Effective sample sizes.** These are reported alongside every comparison; mix_sweep gives paired cell
   bootstraps.
4. **Duplicate acquisitions across labels.** `casmi.studies.dup_audit` pairs every eval query spectrum with
   training spectra of other structures at the same precursor and entropy similarity ≥ 0.95.
5. **Metric parity.** `casmi.chem.metric_key` now strips stereochemistry before tautomer canonicalisation, as the
   official metric does. The key cache is `metric_keys_nostereo`. This is fixed in omni only.
6. **Spectra per molecule.** `TEST_SPECTRA_COUNTS` is the exact histogram of the visible test file: 400 molecules,
   1,213 spectra, 1–9 per molecule, median 3. The 7 bucket pools only 5 molecules with 7–9 spectra. The hidden
   test is described as 1–16 per molecule, with about 1,500 spectra over about 400 molecules (mean about 3.75,
   against 3.03 here). Our eval queries therefore carry slightly fewer spectra than the test. More spectra only
   strengthen the per-query means, so the offline levels are mildly pessimistic. Pipeline comparisons would
   flip only if an arm gains disproportionately from extra spectra. Re-drawing the eval with a heavier tail
   would mean re-scoring every pool feature (about 2 GPU-hours), so this stays a documented residual.

## Forward model

- F1a (`runs/forward/v12_f1a`): the fwd-v2 recipe with dropout 0.1. Best val_ll is −1.3429; fwd-v2 sat at about
  −1.37 at matched steps. It is evaluated on W1's shortlist with `data/tmp/v12/fwd/feval.sh`.
- libdrop (`runs/forward/v2_libdrop`): within-shortlist OOF readout MRR moved np 0.321 → 0.363 and pub
  0.369 → 0.315. `fwd_ll` moved np 0.245 → 0.229 and pub 0.329 → 0.291. Mixed, not adopted on this evidence.

## Forward-simulated natural products for the inverse model (preregistered)

Outcome so far (ABLATIONS.md, v12): the first treatment fails the np gate. It also leaked the eval C3 truths into
the simulations, which has since been fixed. pub improves broadly, including C1, and np C2 regresses. A C3-clean
rerun (`v12_inv_sim2`) is the valid treatment.

Rationale: in the np folds (ABLATIONS.md, 2026-10-05), 200 NP structures with timsTOF spectra raised the
inverse model's `joint_mean` from 0.09 to 0.25 on the np pool. Natural products on the timsTOF are the regime the
corpus lacks. The forward model can write spectra for every database natural product under the test's
conditions.

`casmi.forward.simulate` covers 286k COCONUT/LOTUS structures with masses of 150–1200 and a decoy formula.
Structures already in the training corpus are excluded, as are validation structures. Eval-query truths stay
in, because at test every database NP, including the test's C1/C2 truths, gets a simulated spectrum.
Each structure gets three spectra under conditions drawn from `enveda-np-examples` (adduct, CE), with the
forward model conditioned as `enveda-180`. The library is `fwd-sim`, and inverse lib dropout exempts it.

- Control `v12_inv_ctl`: the v3_frag recipe with `e180_share` 0.3 (neutral on validation in `v3_e180w03`) and
  `np_val`/`pub_val`, run for 7 epochs over two sessions.
- Treatment: the same recipe, but the freed e180 draws go to simulated structures. `sim_share` is set so the
  simulated draws per epoch equal the freed draws, keeping the step count unchanged.
- Readout: `np_mrr` (102 np queries, folds 0–1, top-100 stage-1 shortlist plus the truth) and `pub_mrr`
  (400 pub queries).
- Prediction: `np_mrr` rises by ≥ +0.03 over control (v3_frag scores 0.108), and `pub_mrr` stays within ±0.01.
- Adoption gate for the full-chain rescore: `np_mrr` ≥ +0.02 with `pub_mrr` ≥ −0.01. The rescore is the inverse
  on 37.75M pool rows (56 minutes, split into sessions) followed by both stage 1s and stage 2.
- Follow-up ablation if the gate passes: drop the simulated spectra of eval truths. This separates
  "learned the NP × timsTOF regime" from "saw a simulated spectrum of the answer". The latter is legitimate
  at test, but how much of it carries over depends on the forward model's fidelity there.

## Direction review (2026-10-09, afternoon)

Two reviews informed this: the history of every forward-ranking attempt, and a strategy pass that included an
LB calibration refit with W0 (0.074) and W1 (0.484) added. Findings that set the plan:

- **Calibration refit** (`casmi.studies.lb_calibration`, all 13 LB scores). Reachable C3 falls from 0.25 to
  0.14 (0.05–0.25) and unreachable Z rises from 0.21 to 0.28 (0.15–0.40). C1 is 0.125, C2 0.285 and C2n 0.11.
  The W0 probe pins this.
- **Where the score is.**
  - The shortlist cut costs about 0.01, so it is not a lever.
  - Perfect ordering of the reachable pool would score about 0.72, against 0.46. That is about 0.25 of
    ranking headroom: C2 family 0.12, C3 0.10, C1 0.02.
  - About 95 % of lost queries lose to a same-formula rival.
- **Pass-through to stage 2.** The inverse model passes about 5–10 % of a gain through (fold release +0.27 →
  +0.017). The forward model passes about 35 % (readout +0.03 within-list → +0.011). The forward model is
  the main stage-2 evidence (logit weight 11.5/SD).
- **The forward model has almost never seen the test regime.** About 91 natural products are among 178k
  timsTOF structures. `runs/forward/v2_npf0` (np release, boost 20) was trained on 2026-10-06 and never
  evaluated.
- **Forward ranking attempts** tied at stage 2 for three diagnosed reasons:
  - likelihood and rank gradients are opposed on a shared head (cosine −0.95);
  - a shared tower makes the forward score track the inverse;
  - fixed decoys are memorised.
  Never tried: training against **generated** competitors (71–72 % of same-formula rivals; forward np
  top-1 is 0.47 against database rivals vs 0.195 against generated ones).

### Evaluation protocol (all tracks)

1. **Cheap screen:** within-shortlist weighted MRR of the score on W1's real guided shortlist, out of fold
   (np, pub). This is the only proxy that has tracked stage 2. Trainer validation, val_ll and standalone
   critic MRR have not.
2. **Decision:** stage 2 on W1's shortlist with the candidate feature swapped in, 8 jittered fits, paired
   query bootstrap. Report under the refit posterior and at C3 shares 0.1 / 0.2 / 0.39. Adopt at
   ≥ +0.008 averaged over the posterior, with pub ≥ −0.005.
3. **LB:** one change per submission, used only for gross failures and calibration.

### Track A: natural products on the timsTOF in the forward model (running)

- Fold forward models `v2_npf{1..4}` follow the `v2_npf0` recipe: np folds other than k released, boost 20,
  `n_adducts` 22. Each scores W1's guided shortlist with per-peak dumps (`data/tmp/v12/fwdnp/fold.sh`,
  mlq 12325–12329).
- Each np query's `fwd_ll` and densities come from the fold model that held it out. pub queries come from
  `v2_npf0` (no fold model saw any pub query). Then the out-of-fold readout, then stage 2 against the fwd-v2
  chain.
- Prediction: np within-shortlist readout MRR rises ≥ +0.03 (fwd-v2 0.321), pub stays within ±0.01, and
  stage 2 gains ≥ +0.008 under the posterior.
- **Amended after the screen (2026-10-09, evening):** the np gain is analog transfer within the np-example
  set. Reweighted to the test's analog distribution (ABLATIONS.md, v12), it is −0.008 [−0.050, +0.036].
  Track A is not submitted on the raw-pool stage-2 result; its stage-2 decision is also read with np queries
  reweighted to the test's analog distribution.
- **Retracted (2026-10-10):** that "test" distribution was the visible placeholder (enveda-180 structures), not
  the hidden test. The stage-2 decision (posterior judge −0.000) stands; the analog-transfer explanation does not.
- If adopted, the shipped forward model trains on all 250 np structures, and stage 2 trains on the fold
  models' features. W1's conditioning is kept, so the LB comparison changes one thing.

### Track B: forward ranking, done where it failed before

A ranking objective on a forward scorer that shares nothing with the inverse model, so it stays
independent. Its negatives are refreshed every epoch and drawn from the distribution stage 2 actually sees:
generated same-formula structures as well as database ones. The likelihood trunk is kept as the generative
prior, and ranking acts through a residual that cannot fight the likelihood's gradient. Designed after
Track A, so it starts from the better data regime.

Re-scoped after a design review (2026-10-09, evening):

- **Most of it was already tried.** `casmi.omni` (edge scorer v1–v3) had a frozen trunk, a residual on
  detached per-peak evidence, and listwise groups with 32 generated decoys per owner. It tied the readout
  within the shortlist (0.264–0.279 vs 0.271) and at stage 2.
- **The rival premise does not hold at stage 2.** The 71–72 % generated-rival share describes the forward
  score alone. On W1's bag, where the truth loses, the winner is a database structure:

  | | C1 | C2 | C3 |
  |---|---|---|---|
  | np | 3/4 | 74 % of 31 | 90 % of 70 |
  | pub | 95 % of 42 | 90 % of 266 | 87 % of 340 |

  Moving every novel rival below the truth (oracle) is worth about +0.02 under the refit mix. At 35 %
  pass-through that is below the bar.
- **Next steps.** Closed as specified. The gated follow-ups:
  - **E0** (CPU minutes): refit the readout in-sample on W1's lists, with same-formula contrast features. If
    even in-sample stays near 0.3, frozen densities are the cap.
  - **A forward-only score aimed at losses to database rivals**, trained on what stage 2 gets wrong. Designed
    once Track A reports.

### Track C: in-kernel transductive adaptation of the forward model (after A)

Pseudo-labels from the pipeline's posterior over each test query's shortlist: soft labels with
confidence-weighted training, not hard top-1. The forward model is fine-tuned briefly on the test spectra,
then the shortlist is rescored. Offline it is replayed per fold on the np pool and measured on the
non-pseudo-labelled queries. Track A's true-label folds are its upper bound.

### Track D: stage 2 retargeted to the refit composition (CPU)

Train the boosters and the guided gate on the posterior's class mix (about 0.18 / 0.62 / 0.20 over reachable
mass) instead of 16/45/39. Guided products cost known classes 0.01–0.03, and the calibration says C3 is
smaller than assumed.

Amended before running (2026-10-09, evening):

- Arm `mixD`: stage 2 exactly as W1's bag (`data/tmp/guided/chain.sh`; same inputs, the same 8 jitter draws),
  with `--class-mix C1=0.2 C2=0.61 C3=0.19 --non-np-share 0.28`. These are the refit posterior's reachable
  shares: C1 + C1n 0.14, C2 + C2n + U 0.43, C3 0.136; and its non-member share (C1n + C2n + U) / (C1 + C2
  families) 0.28. The guided gate is not part of this arm.
- Control: fit 0 of W1's bag refit with the current code (`v2ctl`, 12336). It must reproduce W1's fit 0
  (0.5415), or any difference to W1's bag mixes in code drift.
- Judge: `data/tmp/v12/judge.sh` (`casmi.studies.arm_rr`, then `lb_calibration --boot`). It gives the paired
  difference to W1's bag under the posterior with query resampling, plus `mix_sweep` at fixed C3 shares.
- Prediction: +0.005 to +0.010 under the posterior, with the gain coming from C2 and a loss on C3 at the
  headline mix. Adopt at ≥ +0.008 (the protocol's bar).
- Result: the control reproduced W1's fit 0 (0.5415). Posterior judge: +0.002 [−0.013, +0.015], P > 0 0.60;
  headline at the old mix 0.524 (about −0.017, as expected). Below the bar; not adopted. Retargeting the
  training mix trades C3 for C2 almost one for one under the posterior.

### Forward schedule matched to convergence (2026-10-09, evening; mlq 12354)

Every forward run so far was scheduled for 30 epochs (9,090 steps) of cosine decay, but was culled at 5.8–7.0k
steps. Its best checkpoint (by val_ll) came at 4.6–5.2k steps, with the learning rate still about half of its
peak. fwd-v2 itself was never annealed. Arm `v12_sched16`: the fwd-v2 recipe with `epochs=16`, so the schedule
decays fully where the runs converge, at about half the GPU time.

- Screen: within-shortlist OOF readout on W1's shortlist (`data/tmp/v12/fwd/feval.sh`).
- Prediction: readout np and pub each ≥ fwd-v2 (0.321 / 0.369), and val_ll better than −1.37.
- If so, every forward model trains on the matched schedule, including Track A's shipped np-release model and
  a rerun of its folds. That rerun also tests whether Track A's pub loss (−0.023) is under-training.
- Result: failed on both halves. Best val_ll −1.3950 (step 3256); readout np 0.309 / pub 0.349, `fwd_ll` np
  0.220 / pub 0.327. Rejected; forward runs keep the 30-epoch schedule. With F1a, libdrop and Track A, no
  forward recipe change has improved ranking, consistent with the isomer analysis (intensity over shared peaks,
  data-bound).
