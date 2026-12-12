# Optimum v2 (advisor): the absolute optimum, v30 vs v13, v30 vs optimum, and the parallel work list

Written 2026-12-10, independently of `docs/optimum_v2_lead.md`; I did not read that file before writing this one. This supersedes `docs/optimum_spec.md` §0–4 wherever the two disagree.

Evidence tags:
- **[V]** I checked the number against the cited artifact.
- **[R]** Read in code by an anatomy subagent; I spot-checked the key lines.
- **[I]** Inference.

Anatomy sources:
- v13: `kaggle/v13_v8contract/casmi_arm_v13_v8contract.py` and its staged datasets under `data/kaggle/`.
- v30: `data/tmp/v30_set_attention_20261210/dataset/`, with the serve script byte-identical to `.worktrees/v6-makefast-p2/scripts/kaggle/run_v27_bayesian_serve.py` @ ffe794ffb.

## 0. Board facts every comparison must respect

These are measured on the board, not modelled.

**Scores:**

| System | Score |
|---|---|
| v13 | .529 |
| v8 | .526 |
| v7-fix | .518 |
| v28 | .431 |
| prior-only | .173 / .178 |
| zero-LGBM v22.1 | .293 |
| top of the board | about .578 |

**Probes:**
- **Non-member credit is .074 absolute on v7-fix (14.3% of its .518)** (probe 59109045, `docs/lead.md:49`) [V].
  - Rows that are not PubChem/COCONUT/LOTUS members earn real board points in this system family.
  - The probe's mask lumps c2 writes, guided edits and unguided edits together, so it can't credit any one of them.
  - There is no such probe for v13 or v30.
- **Board credit is 76.5% NP-headed** (58645536).
- **Removing popularity features costs .016** (v7-nopop).

**Population:**
- The hidden test set is botanical extracts on timsTOF.
- e180 is a synthetic med-chem library, and its literature prior is anti-correlated with the truth. Pairwise truth-vs-rival win rate on pc_lit is .41 on e180, against .52–.996 on NP strata.

**Calibration:**
- No offline system-level metric has reproduced the board order across 5 or more systems with LOO RMSE below .03.
- The cell weights fitted to the board (.208/.435/.088/.27) have 3 DOF, with c3 = .27 as an input.

## 1. The absolute optimum

Bayes-optimal MRR@25 means ranking metric_keys by their posterior marginal. Everything below is how to approximate that posterior as well as physics, data and a 2×T4 budget allow.

    score(key) = logsumexp over s in key, s in Cand(q), of [ log p(bag | s) + log pi(s | q) ]
    with Cand(q) = DB(q) ∪ Gen(q), and p(truth not in Cand) explicitly modelled

### 1.1 Input: use every bit of the bag
- **Scans.** Every scan is used and none is double-counted.
  - A stepped-CE scan is the linear superposition of single-CE spectra (cos .9998 under in-sample NNLS [V], `t198/read3`).
  - So when the bag also holds single scans at the same CEs, the same adduct and the same polarity, the stepped scan's marginal information is near zero. That is true of 25% of test bags (100/400) [V, lead].
  - Each scan's weight in the likelihood is its effective information, fitted out of fold, not uniform.
- **Recalibration.** A per-batch mass offset and per-bag latents are marginalised out: ppm offset, CE shift, and a breakdown-curve shift.
- **Information content.** All adducts and both polarities are scored jointly. Fragment 13C isotopes (7.4% of test TIC) are part of the likelihood, not noise.

### 1.2 Candidates: the truth must be reachable with calibrated mass
- **DB.** Use the whole window: about 15k rows at ±10 ppm on the batch-recalibrated mass, PubChem ∪ COCONUT ∪ LOTUS ∪ curated-missing.
  - A cheap scorer (retrieval plus prior) cuts the list where cumulative posterior mass reaches about 99.5%, not at a fixed K.
- **Generated (C3).** The union of three proposers:
  1. Guided edits from spectrally retrieved references. This is the only route with **board-measured** credit (.074).
  2. Biosynthetic-operator edits from NP seeds: 2-step for close chemistry, the 19 exact 2-step cases in the miss-52 taxonomy.
  3. An out-of-fold spectrum-conditioned writer, or de novo, for far chemistry.
- **Proposal recall** is measured only under series deletion: the truth and its congeners removed (c3_nhood70 / c3_far_lt70). Single-structure deletion leaves analogs in the index.
- **Every feature on a generated row** must pass a leak audit: P(non-null | C3 truth) = P(non-null | C3 decoy). The has_iso leak below shows why.

### 1.3 Likelihood: a calibrated product of experts
- **Experts:**
  - forward models (marked point process over peaks: fragment, rearrangement, noise; a missing peak scored against a detection floor);
  - inverse/retrieval (spectrum→fingerprint);
  - a C1 replicate kernel;
  - isotope, ppm and neutral-loss checks.
- **Weighting.** Each expert is calibrated out of fold, and the weights depend on regime: instrument, CE type, polarity, NP vs med-chem, heavy vs light. One temperature was already disproven: the forward weight is .99 in one regime and .40 in another (v36).
- **Hard-ranking cases.** The forward model needs the hard-to-rank cases inside the training distribution:
  - heavy (550 Da and up) and CHO-only (their hit@1 is .092 / .090);
  - status==1 2-cut fragments;
  - stepped-CE mixtures predicted as mixtures, not as the mean CE.
- **Physically signed evidence enters with a shape constraint.** Examples are C1 cosine, ppm, isotope fit and leaving-group neutral losses. Where a cell has no training data, the learner otherwise inverts the sign, as the s_c1 inversion did (−5.14 nats).

### 1.4 Prior: pi(s | q) = pi(class | q) · pi(s | class, q)
- **pi(class | q)** covers C1 / DB-high-lit / DB-low-lit / generated. It is conditioned on query novelty, meaning how far the best library and DB evidence falls from a match. It is not a global constant.
- **pi(s | DB)** uses signals that survive low literature: COCONUT/LOTUS membership, organism count and taxon (Viridiplantae), NPClassifier pathway, synonyms, patents. Literature counts are used too, but tempered per regime.
  - The e180 anti-correlation means a learner fed e180 at 32% of training weight learns the wrong sign. Use either monotone constraints or regime-conditioned tempering.
- **pi(s | Gen)** is a learned prior over unseen chemistry: plausibility of the edit, a biosynthetic operator prior, NP-likeness. It puts generated rows on the same scale as DB rows. It is not the generator's own frequency (P6 lost .408 vs .484).

### 1.5 Decision
- **Aggregation.** logsumexp within a metric_key, not max. Stereo variants and tautomers that share a key pool their mass.
- **Training.** Train listwise **including absent-truth queries**, with an explicit "truth not in slate" outcome. The set's posterior mass is then calibrated, and the share of generated rows becomes a learned function of novelty.
  - The oracle p_absent headroom is +.065 on Gate-1 (T161) [V earlier].
- **Calibration** is fitted on the board-cell mixture, integrated over the posterior of the cell weights rather than the point fit. The rule is to ship only what is positive across most of that mass, the test that killed board_w refit at 60–65% positive [V, lead].

### 1.6 Serving
- **Serve equals eval exactly.** The test is a real end-to-end diff with top-25 overlap of 0.99 or more on every slice, including pub_heavy550.
- **Reliability.** Zero fallbacks on real T4, with the runtime fitting 2,000 queries with margin. Fail-closed receipts.
- **Provenance.** No artifact may carry training exposure to the visible test scans unless it is masked in eval.

## 2. v30 vs v13, component by component

v30 should beat v13 everywhere. It doesn't. Gate numbers are from the CE-fair gate in `v3_40f_noc1_b1fixed_oof_report.json` → `ce_plus_fair_gate.per_system_strata` [V]. The shipped monoC1 head is within .002 of noc1 on every slice [V, agent].

| Component | v13 | v30 | Better | Evidence |
|---|---|---|---|---|
| Peak handling | 512 peaks, ≤ precursor + 2, base-normalised; up to 16 scans for E2E/TC, all for forward | 512 peaks; forward 128/scan, C1 32, Spec2FP 128×8 | ≈ | — |
| Mass / ppm | median neutral mass, ±10 ppm, no batch offset | batch ppm offset (median of ModCos ≥ .85 matches, clip ±8), **but the retrieval window and the curated-missing lookup ignore the offset** (serve:1647-1650, :2504), ±20 ppm | v30 in concept, v13 on window width | the lead predicted ±10 ppm worth +.003–.008; not done |
| Isotope / ppm evidence | ppm and abs_ppm features; **no isotope** | M+1/M+2 Student-t, ppm Student-t | **v30 (isotopes)** | — |
| Formula-level and generated-row features | formula_share / literature / np / library, n_formulas; guided_sim, guided_routes, seed literature, seed np_likeness, edit_kind | none (generated rows get zeroed priors plus a route flag) | **v13** | this is v13's version of pi(s \| Gen) and pi(formula) |
| DB coverage | no truncation: about 15k rows per query ranked by LightGBM, then physics on top about 85 | 256 slots (formula-DP half + Spec2FP half) from ±20 ppm, plus curated-missing | **v13 at the retrieval stage** [I]; v30 has wider physics coverage per slot | the present-C2 CE-fair gate is v30 .892 vs v13 .878, so v30's slates are not losing present truths on these panels |
| C1 | no hard route; library entropy features plus TC-RAG donors | compact_c1 (1.33M spectra) + monoC1 (+80·max(0, s − .98)) applied at serve on the noc1 weights | **tie** on CE-fair c1_48q (v13 .959 vs noc1 .961; 38 queries, about one rank apart) | the shipped monoC1 has no CE-fair gate run; its .929 is the non-CE-fair panel and not comparable |
| Likelihood experts | **5 physics engines** (E2E v10.2, E2E-v2, TreeCross-v7b+RAG, TC-v3, a 3-forward family blend) + inverse v3_frag + Omni-kin2 + forward v2 | **1 forward** (v7.5/v7.6 soup) + SpecDelta v2/v3 + Spec2FP + analog + iso + ppm | **v13 on breadth**; v30 on present NP/pub | np250 v30 .990 vs v13 .980; pub .785 vs .756; **e180 C2 v13 .938 vs v30 .920** |
| Prior features | pc_lit, patents, synonyms, n_cids, **organism counts**, in_* flags, np_likeness, **NPClassifier pathways 0..6** | in_np_db, in_curated, n_curated, lit, syn, cid (np_likeness computed but not fed) | **v13** | organism/pathway/patents are missing from v30; they are exactly the low-lit NP signals |
| Combiner | LightGBM lambdarank (184 features; **in-sample on W1**) → c2 fusion → OOF decision layer (Arm1 within-formula + **Arm2 member/hypothesis mixture with π(q) using e2e_p_absent**) | set-attention 2-layer d=64, 60-model ensemble, OOF, **absent-truth queries dropped from training**, b_c3 = 0 | **mixed**: v30 is cleaner OOF; **v13 has an explicit absent/novelty decision (π(q)) and v30 has none** | C2 theft v30 2.47% vs v29 .49%; flood: 62.8% of np_lowlit DB queries have a C3 decoy in top-5 (−.024) [V] |
| C3 proposal | guided edits (top-5 refs × 11 edits × k=20 over 91M) + catalogue edits + c2 writer (no hold-out) + slot-fill + a C3-specific decision layer (Arm2) | ADM (≤ 48, biosynthetic-op masses) + BRICS (44) + curated-missing (flagged DB) | **v13 by a wide margin offline; the size of that margin on the board is uncertain** | see the C3 detail below |
| Key aggregation | first row per metric_key (max) | max per metric_key | tie; **both below optimum** | — |
| Serving | proven: two board scores, 2×T4, H2 one-shot 833 s, fail-closed | not yet run on T4; serve-vs-eval top-25 overlap .884 (**.72 on pub_heavy550**); projected 37.7 min on 2×T4 for 400 bags | **v13** | `serve_eval_diff_30q_report.json` [V earlier] |
| Training hygiene | S2o and c2 in-sample on W1 | OOF everywhere checked; C3-row priors zeroed and tested | **v30** | — |

**C3 detail** (`data/tmp/v13_baselines_20261209/report.json` → `timstof_nhood`, including its `mask_semantics_audit`) [V]:

*v13 C3 by condition:*

| Condition | Shipped | c2 off, writes removed |
|---|---|---|
| CE-fair gate, np_c3 (97 queries) | .766 | — |
| c3_nhood70, np, writer-unexposed (97) | .795 | .803 |
| c3_nhood70, e180, writer-unexposed (463) | .608 | .207 |
| c3_nhood70, H2-EnvedaExt (110, unseen) | .007 | .000 |

- **c2 adds nothing on NP C3.** The c2-off row barely moves (.795 → .803).
- **On e180 the writer carries the whole result** (.608 → .207). Those queries are writer-unexposed, so this is real out-of-sample value on synthetic chemistry.
- **v13's NP C3 is an upper bound.** Its edit hypotheses were generated *before* nhood70 removed the Tanimoto ≥ .70 seeds, so congener seeds that should be gone still fed the generator. On the clean H2-EnvedaExt set it falls to .000.
- **The real question is what the board's C3 queries look like.** If their congeners are in the DB, which is the regime where edits work, v13's NP C3 credit is real. The .074 non-member credit on v7-fix says that regime holds for a meaningful share of the board.
- **v30's C3 never benefits from congener seeds** (its eval deletes properly), so the .766 vs .419 gap is *not* like-for-like.
- **Decisive measurement:** run v30's slate with v13's edit generator added on the *same* single-deletion panel, and again under nhood70 with seeds masked, so both systems are judged under the same two regimes.

**Where v30 is worse than v13, each a concrete fix:**
1. C3 proposal: no guided or catalogue edit route, and no pi(s | Gen) features (guided_sim, seed literature, edit_kind).
2. No absent/novelty decision layer.
3. Fewer independent likelihood experts; e180 C2 is −.018.
4. Missing organism, pathway and patent priors.
5. Unproven serving, with a serve-vs-eval gap on heavy/pub.

**Board-level prediction.** The lead's own LOO calibration fits put v30 at .494–.516 against v13's .503–.589 [V, report]. The tool is the same one that underpredicted v28, so treat the band as ±.04. I predict v30 at **.49 [.44, .53]**, below v13. The point of submitting it is calibration, not improvement.

## 3. v30 vs the optimum: every suboptimal component

The gap sizes in this table are mostly [I]. Each row names the test that settles it.

| # | Component | v30 now | Optimum | Gap (board, [I]) | Decisive cheap test |
|---|---|---|---|---|---|
| 1 | C3 proposal | ADM + BRICS, about 90 rows | + guided and catalogue edits (the family that earned .074 non-member credit on v7-fix) + pi(s \| Gen) features + 2-step biosynthetic on NP seeds + an OOF writer for far or e180-like chemistry | **+.02–.05** | add v13's guided-edit rows to v30 slates; C3 pool recall and MRR on c3_nhood70 / c3_far, set-attention re-fit OOF |
| 2 | Absent/novelty decision | none; absent queries dropped; b_c3 = 0 | listwise training with a "not in slate" outcome; pi(class \| novelty) | **+.02–.05** (oracle headroom .065) | train with absent queries plus a null logit; theft, flood and comb C3 on the same OOF folds |
| 3 | Likelihood breadth | 1 forward + SpecDelta | close the physics gaps that the v13 engines reveal, inside our own forward model (no serve-time ensembles) | **+.01–.03**, e180 and pub first | per-slice comparison of v13 engine scores vs ll_fwd on the same OOF slates (CPU, cached) |
| 4 | Forward on heavy / CHO-only | hit@1 .092 / .090 | status==1 2-cut fragments, CE mixtures, 13C | +.02–.04 (lead: T183 bucket B × capture) | F1 / T191 pre-registered read |
| 5 | Low-lit NP prior | 6 prior features | organism count, Viridiplantae, NPClassifier pathway, patents, regime-tempered lit; monotone where signed | +.01–.03 | add v13's prior columns to the 44f set (they exist in the S2o feature store); np_lowlit OOF |
| 6 | Shape constraints | only C1 monotone | monotone on ppm, iso, membership, leaving-group losses; lit tempered by regime | +.005–.02 | alpha_lit read (pending), then a joint monotone fit |
| 7 | Key aggregation | max | logsumexp | +.002–.0065 (measured on v10) | swap at serve and in eval, one-line diff |
| 8 | Scan weighting | forward sums scans | effective-information weights, exact-cover dedup | +.002–.008 (lead's estimate) | OOF per-scan weights on cached slates |
| 9 | Stepped-CE modelling | mean CE | predicted mixture | ? (lead: +.005–.015 on stepped scans) | LOLO population weights vs mean CE on truth-decoy margin (asked) |
| 10 | Serve == eval | .884 top-25 overlap, .72 pub_heavy550 | ≥ .99 everywhere | unknown, possibly the whole v28-style shortfall | per-feature diff on pub_heavy550 (s_ret p99 7.9, ppm max 32) |
| 11 | Retrieval window | ±20 ppm, offset not applied | ±10 ppm on recalibrated mass, mass-cut by posterior | +.003–.008 | already scoped |
| 12 | Leak hygiene | v30 OK; t198 morgan_iso had a leak | automated audit gate | protects against false ships | P(non-null \| C3 truth) vs decoy for every feature on generated rows |

## 4. The parallel work list

Ranked by expected board value × confidence ÷ cost. Each item runs independently; GPU work goes on the 5090 or the AMD host.

1. **Transplant v13's board-proven parts into v30's OOF head.**
   - **(a)** Guided-edit C3 route, plus pi(s | Gen) features (edit_kind, seed similarity, seed curated).
   - **(b)** Prior columns: organism, pathway, patents.
   - **(c)** Use the v13 engines only as measuring sticks, slice by slice against our forward model. They are not serve-time columns: the user's no-ensemble rule rules that out (conceded to the lead).
   - These are measured components with known T4 cost, not research bets. **The rule from now on: no v31 ships unless every row of §2 is ≥ v13.**
2. **Absent-aware listwise training** with a null logit and novelty features. The largest unexploited headroom.
3. **Judge v13's and v30's C3 under the same two regimes:** single deletion (congeners kept) and nhood70 with seeds masked before generation. The c2-off comparator already exists, and on NP it shows c2 isn't the issue. Seed masking is. In parallel, a v30 non-member mask probe on the board, after the calibration read, would measure v30's non-member credit directly, as 59109045 did for v7-fix. That costs one submission and replaces an inference with a board fact.
4. **Forward v8** (T191): heavy, CHO-only, status==1, mixtures.
5. **Serve-eval parity on pub_heavy550.** Find the s_ret and ppm feature drift.
6. Cheap ones, all CPU:
   - logsumexp aggregation;
   - window ±10 ppm on the recalibrated mass;
   - alpha_lit tempering;
   - leaving-group 4-part read;
   - per-scan weights.
7. **C3 far/nhood generator decision** after the c3_nhood70 taxonomy.

**Dropped or settled:**
- board_w refit;
- np_likeness as a gain (null at sa4x);
- the morgan_iso 49f variant (leak);
- the transductive prior (≈ 0);
- fine-tuning third-party weights (user rule);
- scaling without new ideas (user rule).
