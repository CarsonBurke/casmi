# LB forensics: what the probes say about the hidden population, and why A3 lost to W1 (2026-11-09)

This is a CPU-only analysis of saved artifacts; no model was trained or served.
- Scripts are in `scripts/lb_forensics/` and outputs in `data/tmp/lb_forensics_20261109/`.
- Strata tables from the parallel held-out rehearsal are in `data/tmp/heldout_rehearsal_20261108/strata/`.

Conventions:
- **Systems.** A3 is the release single fit (`a3_artifact_20261025/ranked_mined8x_g_s2_env_fit.parquet`). W1 is its production single fit (`eval_v2g/ranked_v3frag_g_s2.parquet`). W1E is W1's stack plus the env prior, as a single fit (`eval_v2g/ranked_v3frag_g_s2_env.parquet`).
- **Noise.** The public split has about 133 molecules. Two systems differ on it with a paired SD of about .013 (A3 - W1 .0128, ABLATIONS ~6142) to .02. A single LB difference below about .025 is noise.

## 1. Population implied by the probes (A1)

**How each probe is built.** Each probe is one ranking rule (`casmi.submit --mode`, reproduced offline in `studies/query_rr.py`):
- `prior`: popularity only.
- `np_prior`: COCONUT ∪ LOTUS members first, each group ordered by popularity.
- `np_last`: members last, then popularity. Its score is `-100 * member + prior`.
- `pnov` (W0): no DB prior.

**The LP.** `probe_population.py` fits truth types (eval stand-ins with known probe RR) to the four LB scores. The bounds below include the red team's correction, which evaluates the variance at the candidate share rather than at the observed LB:

| share of hidden public molecules | bound |
|---|---|
| popular non-members (NP flags cleared from popular members, the `NON_NP_SHARE` construction) | <= .05 (1 SE), about .07-.08 (95%) |
| COCONUT/LOTUS members | .30-.68 (1 SE), >= .18 (2 SE) |
| members with popularity > 10 | <= .20-.25 |
| no-DB truths reachable by guided generation (W0's .074, after members' ~.012) | .04-.17 at 1 SE, 0 not excluded at 2 SE |
| everything else: **obscure non-members** (PubChem-only or no DB, e180-like) plus unreachable | remainder, about .3-.6 |

**Crux: NP-last .010 does not mean "almost every truth is an NP-DB member".**
- Under NP-last, a non-member truth is ranked by popularity among the other non-members.
- An obscure PubChem-only truth therefore scores about 0. The eval e180 C2 truths (synthetic, PubChem-only) have NP-last RR .000, the same as members.
- So NP-last .010 rules out popular non-members only. Obscure non-members are invisible to it, and to `prior` and `np_prior` too.
- The probes and the strata reading are consistent. The hidden public set mixes NP members, mostly not highly popular, with a large block of obscure, synthetic-like, PubChem-only or no-DB truths.
- That block is what the e180 pool simulates. The 400 visible test molecules are all enveda-180 compounds (`lb_diag_20261108/visible_truth.parquet`), which fits this reading.

**What this contradicts.**
- `NON_NP_SHARE` .22 manufactures non-members by clearing the NP flags of popular np/pub members. The probes cap popular non-members at about .05.
- Those cleared truths keep their NP structure (env_ratio about +0.8 to +1.1, against -0.89 for e180 truths) and their popularity. They are not a stand-in for the hidden non-members.
- `TRAIN_POOLS = {np: 1, pub: 1}` excludes e180 from ranker training. The comment says "e180 in training costs 0.024". That cost was measured on the headline, which gives e180 zero weight and C3 .39.
- The real non-member population therefore appears neither in training nor in selection.

## 2. The calibrated instrument (A2): what it can and cannot measure

`judge.py` fits LB_s = sum_k w_k mu_sk on the simplex.
- **Inputs:** 16 LB points (4 probes as near-hard constraints, 12 systems), with eval strata as the basis and an all-zero stratum Z.
- **Basis and weights:** basis Kc has 9 weights, of which 5 are nonzero (C2 low-coverage .37, cleared members .02, e180 C2 .16, C3 low-coverage .23, Z .22). That leaves about 4 free parameters on the simplex.
- **What actually sets the weights:** the red team showed the weights do not move for tau anywhere from .01 to 1. The four probes pin the solution, and the 12 systems only break ties.
- **Effective degrees of freedom:** about 4, set by 4 probe measurements. The judge is not "calibrated on 16 points".

| check | Kc | LB_MIX (affine) | LB_MIX (offset) |
|---|---|---|---|
| LOO RMSE, 12 systems | .025 | .030 | .037 |
| LOO RMSE without P6 | .024 | .023 | .027 |
| leave-family-out RMSE | .046 | – | .041 |
| leave W1+A3+P6 out: order | A3 .463 > W1 .451 > P6 .442 (wrong) | reversed | reversed |

Red team findings (subagent; details in this session's report). They are accepted.
- Kc's edge over LB_MIX is one system (P6), and Kc was chosen after P6's score was known.
- The env prior's "+.008" is specific to Kc. Under K8, K0 and Kr it is between -.0025 and +.001.
- The judge's own model error is about .02 per system. With it, A3's miss against the judge is z about -1.2, not -2.8.
- In-sample, the judge's residual sits on W1 (+.034), the LB maximum, which suggests winner's curse. It does not sit on A3.
- Usable as: a veto for stratum-specific regressions larger than about .05, such as P6's e180 collapse. Not usable to rank systems within .03, and not a gate.

**Bound over all eval mixtures** (`gap_bound.py`): 16 fine cells with n >= 40, fitted to the probes within 2 SE.
- The largest W1 - A3 any such mixture produces is +.015, or +.010 if every other LB system must also fit within .05. The LB shows +.029.
- Reweighting eval data cannot reproduce the full gap. Once the noise SD of about .013 is counted, the gap is consistent with "+.01 to +.015 real plus noise".

## 3. Attribution of A3 - W1 (A3), at the mechanism level

**Conclusions that survive the noise.**
- **P6 < W1 is real:** -.076, about 5 SD. P6's mechanism is in ABLATIONS 2026-11-08: route-density and DB-intercept learning, with guided-only top-1 at 30%.
- **A3 does not beat W1:** -.029, 2.3 SD from 0. It falls about 3 SD short of the +.013 the old judge predicted.
- **The size of A3's deficit is not established:** its 90% range is about -.05 to -.008. A single A3-vs-W1 component of .01 cannot be resolved on the LB.

### 3.1 What changed between W1 and A3

The LB differences above are only ranges, so this analysis looks for mechanisms that hold in every population, not for an LB-matched split.

The facts below are verified, and several correct the brief.
- **Stage-2 features.** A3's stage 2 has W1's 141 features plus 24 env-prior features (`env_ratio`, `env_np`, `env_np_min`, `env_seen` and their gap, pct, fgap, fmax_gap and fmean transforms). It has no curated flags; those exist only in the PoE repair arm RFX2. Guided settings are the same as W1's (k 20, refs 5). A3's stage 1 picks the guided references.
- **Serving path** (code audit, subagent):
  - **Shared code and data.** A3 and P6 ran the overlay `casmi-a3-lgbm-20261108` and served `data/corpus` byte-identical to W1's. No `data/library` or MassBank additions were staged; those exist only in the working-tree `build_assets.py`. The candidate DB, conditioning, domain mapping, candidate retrieval and output writer are all identical to W1's.
  - **A3 and P6 differ only in stage 2.** P6's inverse, forward, readout, envprior and stage-1/guided models are byte-identical to A3's.
  - **Untested gaps, none shown to be a defect:**
    - fp16 on the Kaggle T4 was never rehearsed for A3's weights; the rehearsal ran bf16.
    - Serving averages 5 fold boosters and 5 readout heads, which was never validated against the held-out single member that stage 2 was trained on. A3's readout differs from W1's.
    - Hidden spectra take the `enveda-np-examples` forward library embedding, which looks untrained. W1 shares this, and the np eval pool exercises it.
  - The visible-panel parity (A3 .978 on Kaggle vs .980 locally) argues against a large fp16 effect.
- **The inverse timsTOF domain-token defect** (weight-space study item 7) is shared by W1 and A3. Its end-to-end remap is being run separately (`weight_space_20261108/domain_e2e/`).

### 3.2 Which rivals move past the truth

Method: `mechanism.py` and `mechanism_decomp.py`.
- **Inputs:** saved OOF ranked tables of W1, W1E and A3 over all 41.5M eval rows.
- **Decomposition:** for each query, the RR change between two systems is split exactly by the kind of rival that moved past the truth. Exact because RR_B - RR_A = -(n_B - n_A) / ((1 + n_A)(1 + n_B)), and n_B - n_A sums over rival kinds.
- **Rival kinds:** np (COCONUT/LOTUS), pc (PubChem-only), gen_guided (a guided-pass product in no DB), gen_edit.
- **Units:** RR change x 1000 per query. The per-cell totals match the rr-table deltas.

| cell (n) | env prior: W1 -> W1E | mined8x + A3 stage 1 + refit: W1E -> A3 | total A3 - W1 [query SE] |
|---|---|---|---|
| e180 C2 (536) | **-17.4, all from gen_guided rivals** (-17.4) | +4.2 | -13.2 [7.4] |
| pub C1 (136) | -11.6, from NP-member rivals (-12.7) | +10.4 | -1.6 |
| np C2 (113) | +12.7 | -11.8, from PubChem-only rivals (-16.4) | +1.0 |
| pub C2 (779) | -6.0 | +5.4 | -0.6 |
| np C3 (97) | +45.6, NP members pushed below the truth | -14.2, guided rivals | +32 |
| pub C3 (585) | +22.2 | +4.1 | +27 [6.1] |

Per-cell SEs for the env step: e180 C2 -.0174 ± .0072; pub C1 -.011 ± .007; pub C3 +.022 ± .005; np C3 +.046 ± .018.

**Mechanism 1: the env prior turns NP-likeness into a monotone reward.**
- **On synthetic truths it promotes NP-flavoured generated products.**
  - e180 truths have env_ratio -0.89. The guided products that overtake them have -0.66 to -0.48: still synthetic, but more NP-typical.
  - Guided products are one-edit neighbours of the top stage-1 candidates, and NP-like seeds dominate those seeds. So they inherit NP environments the truth lacks.
  - The env prior's whole e180 C2 cost (-.017) comes from these products overtaking the truth.
  - On pub C1 the same monotone reward lifts NP-DB members over library truths.
- **Why the training data never shows the cost.** Every training and selection query is NP-like:
  - np/pub truths have env_ratio about +0.8 to +1.1, and the cleared "non-NP" truths too.
  - e180, the only synthetic population, has training weight 0 and headline weight 0.
  - So the prior is all upside offline, concentrated in eval C3 (+.02 to +.05), where the truths are deleted COCONUT/PubChem entries in dense NP families.
- **Why it fails on test.** The probe-implied population has a large obscure non-member block, the population where the reward points the wrong way.
- **The rehearsal strata agree.** W1 > A3 > P6, with both pairwise CIs excluding 0, holds exactly on e180 x C2, pubchem_only, in_coconut false and low NP-likeness (`strata_tables.md`).

**Mechanism 2: generated products beat DB truths, a weaker form of P6's failure.**
- On e180 C2, every A3-vs-W1 loss is gen_guided rivals: -11.9 of -13.2.
- Training puts C3 at .39 of the weight (`CLASS_MIX`), against the probe-implied .04-.17 reachable no-DB truths. Every feature that helps a generated product therefore pays off far more in training than on the test.
- The weight-space study measured the same lever: LB-mix weights in stage 2 move e180 C2 from .762 to .841 and cut guided-only top-1 products from 20.1% to 6.5%.

**Mechanism 3: the mined8x inverse and A3's stage 1 are not harmful on the suspect population.**

| comparison | e180 C2 | pub C1 | np C1 | np C2 |
|---|---|---|---|---|
| mined8x vs frag, stage 1 | +.032 ± .008 | -.022 ± .010 | | -.011 |
| mined8x vs frag, stage 2 | +.011 ± .006 | -.019 | | -.037 ± .019 |
| A3 stage 1 vs W1 stage 1 | +.018 ± .010 | -.018 | -.051 ± .023 | |

- On e180 C2 the inverse swap helps.
- It costs on C1 and on enveda-np-examples C2. These are small cells (n 40-136) with weight that cannot be identified from the LB.
- It cannot be the source of a deficit on e180-like truths. It is a possible source if the hidden set has more C1 or np-like members than the probes require.

**Checked and not supported:**
- **Leave-one-out leakage through near-duplicate library/analog structures.** Eval C2 RR does not rise with the truth's library coverage above nn_lib .6: pub C2 .761 / .770 / .759 for .6-.8 / .8-.95 / > .95, and e180 C2 is flat as well. Library near-duplicates do not inflate eval scores.
- **Popularity shortcuts as an A3 - W1 factor.** The log_pc features are in both stages.
  - A3 - W1 is -.016 on popular members (prior RR >= .5, n 420) and +.009 to +.015 on obscure and mid members. That is noise level.
  - Popularity does, however, explain most of the absolute eval-to-LB gap. On the np pool, `prior` alone scores .49 against .12 on the LB, so the np eval pool is not test-like on popularity.

**How the -.029 adds up.** These figures are a reading, not a fit.
- Env prior: about -.017 times the e180-like share (.2-.5 by the probes and strata), giving -.004 to -.009. Plus -.011 times the C1 share, minus whatever eval-C3 gain fails to transfer.
- Eval C3 gains on simulated novelty probably transfer poorly. Across all 12 LB systems, C3 gets a coefficient of only +.1 against C2's 1.1-1.5 once C2 is in the regression. Within the guided family (W1, A3, P6), the C2/U-adjusted remainder falls as eval C3 rises. That is 3 points, so it is suggestive only.
- Expected total: about -.01 to -.02. The rest is noise, inside 1 SD.

## 4. Fixes the mechanisms imply

These rank by what holds across populations, not by fit to the public LB.

1. **Train stage 1/2 on real non-member truths.**
   - Change: put e180 (synthetic, PubChem-only, timsTOF) into `TRAIN_POOLS`, and replace or shrink the popular-clearing `NON_NP_SHARE` construction.
   - Why: trees then learn when NP-likeness and generated products are evidence and when they are not, conditionally on the spectrum. This does not reweight onto the LB.
   - Evidence: RFX2, trained with e180, has e180 C2 .893 against W1 .840 (+.053 ± .009) and is best on every strata cell above. RFX2 is also route-free and loses C3 heavily, so a clean LightGBM arm is needed.
   - Arm: W1's stack, single fit, `--train-pools np=1 pub=1 e180=1`, about 16-30 CPU-min split by folds.
   - Expected offline effect: e180 C2 +.03 to +.05, np/pub C3 -.01 to -.03.
2. **Drop the env prior, or make it conditional.**
   - Default: ship without it, i.e. the W1 stage-2 feature set. Its offline benefit is basis-dependent and C3-only, and its cost lands on the population the probes and strata point to.
   - If kept: train it only together with fix 1, so its interaction with non-NP truths is learned.
3. **Class prior for generated products.**
   - Train with a class mix whose C3 share matches the probe-implied reachable-novel share (about .1-.2, not .39). P1 measured LB-mix weights at +.013 on the LB-mix OOF.
   - Or leave the mix to the label-shift adaptation built by the other agent, which estimates the truths' class prior at serving.
   - Either way, stop selecting on a headline that gives e180 zero weight.
4. **Serving gaps** (cheap, not causal so far):
   - a fp16 parity run of the A3/P6 weights against the stored T4 placeholder output;
   - a 5-fold-mean vs held-out-member parity check on `panel/stage2_rows.parquet`.

**LB probes that test the mechanisms.** Each is one factor from W1, paired SD about .013.

| probe | change from W1 | pre-registered prediction | mechanism wrong if | mechanism right if |
|---|---|---|---|---|
| β | W1 + env prior (W1E single fit). Needs `casmi.rank --rerank --model-out` on W1's inputs + `envprior` | about -.005 to -.015 | > W1 + .01 | < W1 - .02 |
| ε | W1 + e180 in training (fix 1) | +.005 to +.025 | – | – |

β is the cleanest single test, but its predicted effect is near the noise floor, so ε is the more useful submission. Neither a β nor an ε result inside ±.025 should be read as decisive.

RFX2 (submission 58169834) was pre-registered before scoring (`PREREG_58169834.md`): point .461, 90% interval .42-.50. The addendum's mechanism direction predicts RFX2 > A3 (.455).

## 5. Fix 1 build: W1's stack, Stage 2 refit with e180 in training

**Setup.**
- Inputs are W1's own:
  - guided Stage-1 OOF table (`data/eval_v2g/ranked_v3_frag_hn_nosid.parquet`), whose seed picker and guided pool stay unchanged;
  - the inverse, forward and readout score tables, the folds, `--hard-neg 500 --hard-by joint_mean`, and 600 rounds.
- Only Stage 2 changes. Stage 1 stays because its recall@500 is at least .97 in every pool x class cell (e180 C2 .992), so Stage 1 is not where e180 truths are lost.
- Fit parity: W1 was fit from the deleted `.worktrees/omni` with 8 threads (1 per fold); the arms used 20 (4 per fold), and there is no W1 receipt. The thread count changes leaf values. Single-fit vs bag differences are at most .006 per cell, the same size as rule 4's tolerance.
- e180 is identifiable from query shape (mass, candidate count, formula count: CV AUC .86 vs pub). An e180-conditional prior can therefore be learned, and it transfers only if the hidden non-NP queries look like e180.
- Feature parity: current `main` features scored with W1's production boosters reproduce `ranked_v3frag_g_s2.parquet` exactly (max|diff| 0 over 41.5M rows). The arms therefore differ from W1 only in their fit settings.
- Leakage check: the 1000 e180 truths are 1000 distinct molecules, and no truth key is shared across pools. Query folds therefore cannot leak a molecule.

**Arms.** Script: `scripts/e180fix/s2.sh`. One CPU job each; outputs in `data/tmp/e180fix_20261109/`.

| arm | pools | non-NP clearing | env prior | factorized |
|---|---|---|---|---|
| e180n | np, pub, e180 | 0 | no | no |
| e180c | np, pub, e180 | .22 | no | no |
| e180n_env | np, pub, e180 | 0 | yes | no |
| e180c_env | np, pub, e180 | .22 | yes | no |
| e180n_fac | np, pub, e180 | 0 | no | yes |
| e180n_env_fac | np, pub, e180 | 0 | yes | yes |
| w1n (control: clearing dropped, no e180) | np, pub | 0 | no | no |

"Factorized" is the new `casmi.rank --factorize` setting. It uses LightGBM `interaction_constraints` to fit spectral-evidence features and prior/membership/env features in separate trees, with the query-shape features in both. The score is then a spectral term plus a prior term.

**Decision rules, written 2026-11-09 before any arm was scored.** Provenance: this doc is untracked and was last modified after scoring. `s2.sh` and `jobs.txt`, both from before scoring, support the timing but do not prove it. Differences are paired, OOF, against W1, with 90% query-bootstrap intervals. "Target cells" are e180 x C2, C2 x PubChem-only and C2 x low NP-likeness. "NP cells" are NP members in np/pub C1+C2, np C1/C2/C3, and C3 np+pub.
1. Fix 1 is release-worthy only if all three hold:
   - the e180 x C2 interval lies above 0;
   - no NP cell loses more than .015 on its point estimate;
   - the NP-member cell's interval does not lie below -.01.
2. Clearing:
   - Keep .22 (e180c) only if it beats e180n on NP members by more than .01 without losing more than .005 on e180 x C2.
   - Otherwise drop it. Real non-NP truths (e180) replace the cleared copies.
3. Env prior:
   - Kept only if adding it (e180n_env - e180n) leaves e180 x C2 with a point estimate of at least -.005 and an interval including 0.
   - Otherwise the release has no env prior, which also matches what the W1 kernel can serve as is.
4. Factorized:
   - It replaces its unfactorized twin only if it is within .005 of it on both the target cells and the NP cells.
   - It is preferred for structural reasons: a clean prior/spectral split for test-time prior adaptation.
5. Order: among arms that pass, choose by the target cells first, then by the NP cells. Never choose by the overall eval mean, which gives e180 its eval share rather than its probe-implied share.

**C3 seed exclusion (Gemini lead 2).**
- `c3_seed_exclusions` drops only seeds that contain the truth: detach-edit derivatives, plus tautomer records. Seeds the truth contains (attach-edit congeners) stay.
- That asymmetry is defensible for genuinely novel NPs, whose known smaller congeners (an aglycone, a des-methyl parent) do exist.
- It does make C3 reachability population-dependent. Share of C3 truths absent from the candidate list: np .01, pub .23, e180 .76.
- `scripts/e180fix/evaluate.py` splits C3 by the truth's route (attach, move, redox, detach, database, guided-only, absent). The question is whether the env prior's C3 gain sits on attach-congener truths.
- A full bidirectional re-simulation needs regeneration plus GPU rescoring. It is not run here.

**Serving audit re-confirmed (Gemini lead 4: "A3/P6 served data/library + MassBank").** This claim is wrong. Evidence:
- The A3 release dataset's shipped source (`data/kaggle/casmi-a3-lgbm-20261108/src/casmi/data/`) has no `library.py`, and its `submit.py` never references `data/library` or MassBank.
- Its base assets ship `data/corpus` only. The corpus `meta.parquet` is sha256-identical between `casmi-poe-assets-20261107` and `data/kaggle/assets`.
- The A3 kernel log (`data/tmp/a3_lgbm_release_20261108/output/casmi-a3-lgbm-run-20261108.log`) builds its analog index from 1,508,717 positive and 549,257 negative spectra. Those are subsets of the corpus's 1,603,413 and 581,363, not a library superset. The RF-PoE kernel log shows the same counts.
- Current `main`'s `casmi.submit` does serve `casmi.data.library` (corpus + MassBank extras). A release built from `main` today would therefore differ from W1 in its reference library. Any fix-1 release should reuse W1's overlay source rather than `main`'s.
- No W1 kernel log is stored locally. W1's side rests on its overlay manifest (`data: []`) plus the shared base assets.

**Results** (`data/tmp/e180fix_20261109/cells.md`, `per_query.parquet`; OOF, paired vs W1, 90% query-bootstrap intervals).

| cell (n) | e180n | e180c | e180n_env | e180c_env | e180n_fac | e180n_env_fac | w1n |
|---|---|---|---|---|---|---|---|
| e180 x C2 (536) | +.029 | +.039 | +.037 | +.042 | +.038 [+.025, +.051] | +.031 [+.018, +.044] | -.144 |
| C2 x PubChem-only (534) | +.029 | +.038 | +.036 | +.040 | +.038 | +.031 | -.142 |
| C2 x low NP-likeness (487) | +.019 | +.026 | +.028 | +.028 | +.029 | +.022 | -.126 |
| NP members np/pub C1+C2 (999) | +.009 | -.010 | +.012 | -.008 | -.007 [-.017, +.004] | -.006 [-.016, +.004] | +.014 |
| np C1 (40) | -.022 | -.008 | +.005 | +.005 | +.005 | +.017 | +.003 |
| np C2 (113) | +.020 | -.004 | +.028 | -.009 | **-.027 [-.061, +.005]** | **-.021 [-.053, +.012]** | +.020 |
| np C3 (97) | **-.095** | **-.091** | **-.054** | **-.055** | +.027 | +.048 | .000 |
| C3 np+pub (682) | **-.048** | **-.048** | **-.035** | **-.037** | +.022 | +.041 | +.008 |
| pub C2 (778) | +.009 | -.014 | +.010 | -.013 | -.011 [-.023, .000] | -.015 [-.026, -.003] | +.018 |
| e180 C3 (464) | -.008 | -.017 | -.008 | -.015 | -.006 | -.009 | +.030 |
| all (2749) | -.004 | -.012 | +.001 | -.008 | +.009 | +.012 | -.016 |

References on e180 x C2: W1E -.017, A3 -.013, RFX2 +.053. RFX2 also loses -.121 on C3 np+pub.

Recall: every arm shares W1's Stage 1 and pool, so recall is identical across arms. Stage-1 recall@500 is at least .97 in every cell (e180 C2 .992).
The truth is absent from the pool for e180 C2 .028, e180 C3 .76, pub C3 .23 and np C3 .01.
Of the 353 absent e180 C3 truths:
- 264 (75%) have no route within 2 edits, because the edit grammar has no amide/ester/acetal part coupling;
- 63 are reachable only in 2 steps;
- 26 have a 1-step PubChem seed that the guided pass did not pick.
A ranker cannot recover these.

**Mechanisms the arms show** (paired contrasts on the same queries):
- **Clearing was W1's stand-in for non-NP truths.** Removing clearing without adding e180 (w1n) costs e180 x C2 -.144 and gains NP members +.014.
  Once real e180 truths are in training, clearing adds little on the target (e180c - e180n: +.010) and costs NP members -.019 and pub C2 -.023.
- **e180 in an unconstrained booster teaches "generated candidate means low score", and C3 pays.**
  - Queries with no truth in the pool give a ranking objective no positive, so the 353 absent e180 C3 truths add nothing.
  - What e180 adds is 536 C2 queries whose truth is a database row, with generated rivals as negatives. Only 111 e180 C3 queries have a generated truth.
  - This is a hypothesis from the cell pattern, not a measured attribution.
  The unfactorized arms lose -.035 to -.048 on C3 np+pub and -.054 to -.095 on np C3, across every route (attach, move, redox, guided-only).
- **Factorization removes the np/pub C3 cost but not the e180 C3 cost.** e180n_fac - e180n is +.071 on C3 np+pub and +.009 on e180 x C2. The cost is NP members -.016 and np C2 -.048 [-.087, -.011].
  - On e180 C3 truths that are candidates, every e180-trained arm still loses: e180n_fac -.027 [-.063, +.009] vs W1, and -.154 vs w1n.
  - There is no factorized arm without e180. Because the factorized arms also beat w1n on C3, part of the +.071 may be factorization helping C3 on its own.
  - The partition is approximate, so spectral x prior interactions remain possible:
    - `guided_sim` (seed-to-Stage-1 similarity, which is spectrum-derived), `guided` and `guided_kind` sit in the prior block;
    - `ppm`, `abs_ppm`, `formula_isomers` and `formula_share` are shared by both blocks.
  - The partition should be fixed before relying on the split for prior adaptation.
  The reading is that the C3 cost needs a spectral x prior interaction (e.g. "a weak spectral match and a generated candidate"), and the constraint forbids it.
  But np C2 truths also used spectral x membership interactions. This is an inference from where the gains and losses fall, not a measured tree-level attribution.
- **Env prior:**
  - Unfactorized: e180n_env - e180n is +.008 [+.002, +.013] on e180 x C2, and the C3 loss is smaller (+.014).
  - Factorized: e180n_env_fac - e180n_fac is -.008 [-.015, -.000] on e180 x C2 and +.018 on C3.
  - The env prior's sign on the target depends on the constraint. That is why the pre-registered rule must be applied per family.

**Decision against the pre-registered rules.**
1. **No arm passes rule 1.**
   - All four unfactorized arms fail on np C3 and C3 np+pub (losses of .035 to .095).
   - Both factorized arms pass the e180 x C2 interval and the NP-member interval, but fail the .015 point bound on np C2:
     - e180n_fac -.027 [-.061, +.005], n=113;
     - e180n_env_fac -.021.
   - Their intervals include 0, but the rule is on the point estimate. The rule is not relaxed here.
   - Both factorized arms fail only on np C2, and e180n_env_fac is closer to the bound.
2. **Clearing: drop it.** e180c is worse than e180n on NP members (-.019), the opposite of the keep condition.
3. **Env prior: not kept.**
   - Read literally, rule 3 fails: e180n_env - e180n is +.008 [+.002, +.013], an interval that excludes 0. The rule meant "not harmful", and the env prior is not harmful there.
   - The factorized contrast, which the rule did not specify, gives -.008 [-.015, -.000], a harmful result.
   - Not serving env also matches W1's kernel, which has no env support.
4. **Factorized vs its twin:** the factorized arm is not within .005 of e180n on the target and NP cells. It is +.009 on e180 x C2, -.016 on NP members and +.071 on C3.
   Rule 4 as written therefore does not let it replace its twin. But the twin fails rule 1 outright, so the twin is not a candidate either.
5. **Best candidate if a release is wanted anyway: e180n_fac.**
   - It and e180n_env_fac fail only on np C2. Rule 5's order (the target cells first: .038 vs .031) picks e180n_fac.
   - Its gains: target +.038, C3 np+pub +.022, pub C1 +.026.
   - Its costs: np C2 -.027, pub C2 -.011, NP members -.007.
   - This choice is a judgement made after scoring, and is labelled as such.

**LB pre-registration** (`data/tmp/e180fix_20261109/PREREG_e180n_fac.md`, written 2026-11-09 22:24 UTC, before any submission):
- Judge bases on W1's .484: Kc .485, K8 .483, K0 .487, Kr .489.
- Probe-population mix (e180 .30-.60, novel NP .04-.17): +.007 [+.001, +.013], .491.
- Point **.487**, 90% interval **.44-.53**. This combines the paired public noise (about ±.021) with the judge's LOO RMSE (.025 for Kc, .037-.041 for the other bases).
- Anchored on A3's .455 instead, the judge gives .447-.459. Every judge basis puts A3 at or above W1, yet A3 is .029 below W1 on the LB, so the judge does not see the gap fix 1 targets.
- **The instrument disagrees with the cell-rule choice:**
  - Kc prefers e180n (.500) and e180n_env (.505) to e180n_fac (.485).
  - e180n_env beats e180n_fac on four of the five bases.
  - The choice follows the pre-registered cell rules, not the judge.
- The expected gain is below the paired public-LB noise (SD about .0128). One submission cannot confirm it.
- Under every basis fix 1 alone is not a significant LB gain. The bigger levers are recall: 75% of absent e180 C3 truths need part coupling, and v13 reach is 9%.

**Serving.** The candidate is a drop-in replacement for W1's Stage-2 boosters:
- copy `data/tmp/e180fix_20261109/models/ranker_e180n_fac/fold{0..4}.txt` over `data/kaggle/casmi-overlay-v10-guided/data/models/ranker_s2/fold{0..4}.txt`;
- the feature-name lists are identical (141 features), with 600 trees each;
- `interaction_constraints` is only a training parameter, so prediction needs no code change;
- nothing else in the overlay changes;
- current `main` features reproduce W1's boosters exactly (0 of 141 features differ over 1.37M rows).
The env arms cannot be served by W1's kernel as is.

The serving-parity checks (`data/tmp/serving_parity_20261109/RESULTS.md`) find neither fp16 nor fold-mean serving can move the LB by more than .01 in the harmful direction:
- fp16 vs bf16: visible MRR identical, masked +.002;
- fold mean vs held-out member on e180: A3 +.001, W1 +.003.

## 5b. Fix 1, next levers: corrected factorization, its no-e180 control, shared membership, query shape kept out of the prior

This section is pre-registered: it was written and committed before any of these arms was fitted or scored.
Everything else is unchanged from §5:
- inputs and shortlist;
- no clearing and no env prior;
- 600 rounds and 20 threads (4 per fold);
- one job per arm, fitted serially;
- scoring by `scripts/e180fix/evaluate.py`;
- the decision rules of §5, word for word, applied to every arm here.

**Corrected partition** (`casmi.rank.factorized_constraints`; §5's partition leaked):
- **Spectral block:** the `SPECTRAL` prefixes, plus:
  - `guided_sim`, the guided seed's similarity to the query's top Stage-1 candidates, so spectrum-derived. It was in the prior block.
  - `ppm` and `abs_ppm`, the measured precursor's mass error for the candidate's formula: evidence from the measurement. They were shared.
- **Prior block:** everything else, including:
  - `formula_isomers` and `formula_share` (how populated the candidate's formula is among known and generated structures), which were shared;
  - `guided`, `guided_kind` and `guided_routes` (generation provenance).
- **Query shape:** only the query-constant `query_mass`, `n_cands` and `n_formulas`. A ranking objective reads them only through interactions, so `--factor-shape` places them:
  - `both`: context for both blocks, as in §5;
  - `spectral`: the prior cannot condition on what the query looks like;
  - `none`: LightGBM never splits on features in no constraint set. This was checked on 4.7.0, and the booster keeps the 141-feature contract.
- **Membership** (`--factor-shared`): `in_pubchem`, `in_coconut`, `in_lotus`, `in_library` and `generated`.

**Arms** (all e180-trained unless stated):

| arm | train pools | shared | query shape | question |
|---|---|---|---|---|
| fx | np, pub, e180 | none | both | the corrected partition |
| fx_noe | np, pub | none | both | no-e180 control: fx - fx_noe is the e180 effect; fx_noe - w1n is the factorization effect |
| fxm | np, pub, e180 | membership | both | does sharing membership recover np C2 (fac - e180n was -.048)? |
| fx_shs | np, pub, e180 | none | spectral | the prior cannot learn "e180-shaped query, so trust PubChem-only" |
| fx_sh0 | np, pub, e180 | none | none | no block conditions on query shape, so any e180 gain must come per candidate |
| fxm_sh0 | np, pub, e180 | membership | none | the stack of the two |

**Transfer-risk measurement, before fitting.** In e180n_fac (§5 partition), the query-shape features carry about 1.3% of the gain of prior-only trees. `ppm` and `abs_ppm` carry 4.4%.
A gain share does not measure a population-conditional effect. Whether that small share carries the e180 gain is what fx vs fx_shs/fx_sh0 measures.

**Not run, and why:**
- A monotone constraint, e.g. on `in_pubchem` or `generated` in the prior. No measured mechanism says which sign a population-free prior should have, and the C2/C3 trade-off has opposite signs by class.
- Dropping shape features from training altogether: `none` does the same while keeping W1's serving contract.

**Readout.**
- Every arm vs W1, with the same cells and intervals as §5.
- The contrasts fx - fx_noe, fx_noe - w1n, fxm - fx, fx_sh0 - fx, fx_shs - fx and fxm_sh0 - fx.
- If an arm passes rule 1, rule 5 picks among the passing arms. Any passing arm with shape `none` or `spectral` is preferred over an equal one with `both` (rule 5 tie-break: lower transfer risk), "equal" meaning within .005 on the target and NP cells.

**§5b results** (`data/tmp/e180fix_20261109/cells.md`, re-evaluated with all 13 arms; the §5 arms' figures are unchanged. Paired vs W1, 90% intervals.)

| cell (n) | fx | fx_noe | fxm | fx_shs | fx_sh0 | fxm_sh0 |
|---|---|---|---|---|---|---|
| e180 x C2 (536) | +.038 [+.024, +.051] | -.196 | +.039 | +.041 | +.038 | +.041 |
| NP members np/pub C1+C2 (999) | -.013 [-.023, -.004] | +.008 | -.005 | -.010 | -.011 | -.005 |
| np C2 (113) | **-.043** | -.008 | **-.024** | **-.042** | **-.043** | **-.019** |
| np C3 (97) | +.031 | +.043 | **-.107** | +.028 | +.020 | **-.108** |
| C3 np+pub (682) | +.021 | +.033 | **-.051** | +.021 | +.020 | **-.053** |
| pub C2 (778) | -.018 | +.010 | -.011 | -.015 | -.014 | -.011 |
| e180 C3 (464) | -.013 | -.010 | -.020 | -.014 | -.011 | -.020 |

**Decision: no arm passes rule 1.**
- fx, fx_shs and fx_sh0 fail on np C2 (-.042 to -.043).
- fx_noe fails the target cell (-.196).
- fxm and fxm_sh0 fail on np C2 (-.024, -.019) and on C3 (-.051 to -.108).

**What the contrasts measure** (paired, 90% intervals):
- **The e180 effect within the factorized model (fx - fx_noe):**
  - e180 x C2 +.234 [+.211, +.256];
  - NP members -.022 [-.030, -.014], np C2 -.036 [-.066, -.007], pub C2 -.028;
  - C3 -.012.
  Training on real non-NP truths is a large gain where the truth is a PubChem-only database row. It costs about .02-.04 where the truth is an NP member, because the prior block learns that PubChem-only rows can be true.
- **The factorization effect without e180 (fx_noe - w1n):** e180 x C2 -.052, C3 +.025, np C2 -.028.
- **Sharing membership (fxm - fx):** C3 -.072 [-.084, -.060], np C2 +.019 [-.003, +.045], NP members +.008.
  - Spectral x membership interactions are what cost C3, and the same interactions help np C2. This confirms §5's inference by a direct intervention.
- **Query shape (fx_shs - fx, fx_sh0 - fx):** every cell within ±.004.
  - The e180 gain does not route through query-shape conditioning.
  - The transfer risk raised by the AUC .86 identifiability is not borne out: with shape in no block, the gain stays (+.038).
- **The corrected partition vs §5's (fx - e180n_fac):** e180 x C2 -.001, np C2 -.016 [-.035, +.001], NP members -.007.
  - The leaked features (`guided_sim` in the prior block, `ppm`/`formula_*` shared) helped np C2 slightly.

## 5c. Round 2, one arm: share database membership but not `generated` (pre-registered, committed before fitting)

**Why this arm:**
- fxm shared five features: `in_pubchem`, `in_coconut`, `in_lotus`, `in_library` and `generated`. It recovered np C2 but lost C3.
- C3 truths are generated candidates. np C2 truths are database rows that compete with other database rows and with generated rivals.
- The hypothesis: the C3 cost comes from spectral x `generated` interactions ("a generated candidate with a merely good spectral match is false"), and the np C2 help comes from spectral x database-membership interactions.

**Arm fxdb:** as fx (np/pub/e180, corrected partition, query shape in both blocks), with `in_pubchem`, `in_coconut`, `in_lotus` and `in_library` shared, and `generated` in the prior block only.

**Prediction:**
- C3 np+pub within .01 of fx (+.021);
- np C2 between fx (-.043) and fxm (-.024);
- e180 x C2 about +.038.
Falsified if C3 np+pub < +.005, i.e. if the C3 cost does not come from `generated`.

**Rules:** §5's, unchanged. This arm is motivated by §5b's results on the same OOF queries, so a pass here is a post-hoc selection among about 13 arms. It would be reported as such, and the margin on np C2 would be read against that.

**§5c result: the prediction is falsified.** fxdb behaves like fxm in every cell (all within ±.004):
- vs W1: C3 np+pub -.051, np C3 -.109, np C2 -.020, e180 x C2 +.038;
- vs fx: C3 -.072, np C2 +.023.

Why the split could not work: `generated` and database membership are nearly complementary on the pool.
- 15.7M rows are generated with no database flag;
- 21.8M rows have a database flag and are not generated;
- only 4.0M rows are exceptions.
Sharing the database flags therefore hands the spectral block most of what `generated` says. The cost sits in spectral x (generated/membership) interactions, and this feature set cannot separate the np C2 help from the C3 cost.
fxdb fails rule 1. **No arm of the 14 passes.**

What would separate them: a feature that distinguishes "database row competing with database rows" from "generated vs database" within a query (e.g. a per-query share of generated candidates above the candidate). Untested.

## 5d. RAG coverage against W1's actual errors, and job memory

**RAG relations coverage does not separate the truth from W1's error rivals** (`scripts/e180fix/rag_errors.py`, `data/tmp/e180fix_20261109/rag_errors.parquet`).
- Setup: 3,898 measured rows over 689 queries where W1 ranks a measurable key above the truth.
- Pair accuracy (truth above rival, ties .5) against error rivals:

| cell | pairs | cov_same | cov_shifted | cov_reach |
|---|---|---|---|---|
| e180 C2 | 215 | .43 | .59 | .54 |
| pub C2 | 452 | .50 | .52 | .47 |
| pub C3 | 796 | .52 | .50 | .50 |
| np C3 | 134 | .45 | .46 | .43 |

- Controls (rivals just below the truth) are about the same.
- Coverage carries no usable signal on the errors that matter, so it is not added as a Stage-2 feature. The leakage question does not arise.

**Memory.** systemd-oomd killed mlqd three times between 14:59 and 15:14. Peaks are now measured with `scripts/peakmem.py` (whole process tree, PSS and RSS, plus the getrusage maximum) and recorded in `data/tmp/e180fix_20261109/peakmem.jsonl` and `jobs.txt`.
- **rag_errors.py, rewritten.**
  - Before: 8 forkserver workers, each rebuilding the relations state and the 733k-row listed-reference exclusion, with a Python list of spectra per row. This was part of the load that took the service to about 31 GB plus 31 GB swap; it has no clean per-job measurement.
  - After: the neighbour table is cut to the measured rows before exclusion, so it is exact per row. Only the used columns are read. The stores and the pool are mmap'd, and the work is flat numpy arrays inherited by forked workers, with tasks as index ranges. The worker count is sized from one worker's measured private memory and MemAvailable.
  - Measured: whole job 3.6 GB PSS with 12 workers, 13 s for 3,898 rows. Per-worker private dirty memory is 58-251 MB. Results are identical with 1 and 2 workers.
  - Threads were measured too: 105 rows/s on 4 threads vs 373 rows/s on 2 processes. The work is Python loops plus a numba kernel without `nogil`, so threads are GIL-bound.
- **s2.sh / casmi.rank --rerank.**
  - Peak 13.8 GB PSS, 3.7 s after start. Training holds 4.4-6.8 GB.
  - The stage profile (`scripts/e180fix/rank_mem_profile.py`) puts the peak at `read_rows(pool, columns, rows)`, the gather of the 1.37M shortlisted rows from the 41.5M-row pool. A streamed `with_row_index().filter(is_in)` over all 31 read columns peaks at 11.3 GB.
  - Reading only the row groups that hold the rows, one at a time (`scripts/e180fix/gather_mem_probe.py`), gives a 3.7 GB peak for an identical frame.
  - Next largest items:
    - the 41.5M-row `full` frame (1.7 GB, of which string `ik14` keys are 0.7 GB);
    - `load_scores` reading each score table's 41.5M keys to check alignment.
  - These are rank.py internals, owned by perf-stage, and are handed over through the coordinator.
  - Concurrency: s2 runs 20 LightGBM threads on 24 cores, so it is CPU-bound and stays at max-parallel 1. Memory is not its limit.

## 6. Artifacts

`data/tmp/lb_forensics_20261109/`:
- `rr.parquet` (per query x system);
- `arms_rr.parquet`;
- `mech_flips.parquet` and `mech_query.parquet`;
- `judge*.json` and `weights_*_Kc.npy`;
- `PREREG_58169834.md`.

Fix 1: `data/tmp/e180fix_20261109/` (`cells.md`, `per_query.parquet`, `prereg.json`, `PREREG_e180n_fac.md`, `models/ranker_*`); scripts `scripts/e180fix/`.

Scripts: `scripts/lb_forensics/{build_table,judge,profile,attribution,probe_population,gap_bound,mechanism,mechanism_report,mechanism_decomp,rfx2_predict}.py`.
