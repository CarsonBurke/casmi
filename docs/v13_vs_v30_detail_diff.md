# v13 vs v30: a detail-level comparison of mechanisms (code, constants, ideas)

Written 2026-12-10 by the advisor. Companion to `docs/optimum_v2_advisor.md`.

**The premise, from the user:** "If we're doing everything, in detail, significantly better than v13, then we should have a significantly better score." So every detail where v30 is worse than v13, or only equal, is a concrete fix. This document records those details row by row. Score breakdowns are secondary.

**Status:** subsystems 1 and 5 are complete. Subsystems 2 (DB retrieval/C1), 3 (C3 generation) and 4 (evidence models) are still being produced by read-only code-diff agents; add their rows here when they land.

**Path shorthand:**

| Code | Path |
|---|---|
| O | `data/kaggle/casmi-overlay-s2o-nbl-mk-em1-fast-safe-fix/src/casmi/` (v13 Stage A, served tree) |
| Wr | the writer `src/casmi` |
| B | `data/kaggle/casmi-v13-v8contract/src/casmi/` (v13 Stage B) |
| K | `kaggle/v13_v8contract/casmi_arm_v13_v8contract.py` |
| S | `.worktrees/v6-makefast-p2/scripts/kaggle/run_v27_bayesian_serve.py` (v30 serve) |
| SA | `.worktrees/v6-makefast-p2/src/casmi/bayesian/set_attention_serve.py` |
| V | `.worktrees/v6-makefast-p2/src/casmi/` |

Tags: **[R]** = read in code; **[I]** = inferred.

---

## A. The ranker vs the optimum we defined (advisor analysis)

The optimum ranks keys by the posterior marginal. It is a product of experts, calibrated per regime, with sign-constrained physical features, a per-query mixture between DB and generated candidates, and a regime-correct prior.

**v30's ranker** is a set-attention model:
- 2 Pre-LN layers, d = 64, about 70k parameters, an ensemble of 60.
- It takes 44 scalar features per candidate, of which 39 are live.

It falls short of the optimum in these ways:

1. **The scalar bottleneck.** Each evidence model reaches the ranker as one number per candidate (ll_fwd summed over scans, s_ret, s_specdelta, s_analog, iso, ppm), plus per-query gaps, z-scores and ranks. Lost along the way:
   - which observed peaks each candidate explains;
   - per-scan, per-adduct and per-CE agreement;
   - fragment-level contradictions.

   The ranker cannot reason "A explains the 312 peak, B can't". This is the largest *structural* gap. Per-peak evidence models have been tried many times before. See §C for the failure autopsy, which a new attempt must satisfy.
2. **No per-query DB/C3 mixture.** v30 uses a scalar `b_c3`, and it is averaged per fold and not used in scoring (SA:830). v13 Arm2 fits π(q) = σ(query features including e2e_p_absent and margins). Scoring then uses log π + log p_H for hypotheses and log(1−π) + log p_M for members (B v8_unify/decision.py:2830-3160).
   - **Correction:** an extra "null / absent" logit *alone* cannot change MRR. A softmax over the slate keeps its order when another outcome is added.
   - Absent-truth queries also carry no ranking gradient, because every order gives RR = 0. Both v13 and v30 correctly exclude them.
   - What matters is the per-query π(q) that shifts generated rows against DB rows.
3. **The training mix miscalibrates the prior** (likely the largest single *fixable* item).
   - Share of truths in COCONUT/LOTUS: eval panel 79%, extra pack 27%, enveda 0%.
   - Share with lit = 0: eval 35%, extra 75%.
   - Pooled, about 55% of DB training truths are non-NP, all with uniform weights (`a_train=None`; eval_set_attention_v2.py:310, eval_set_attention_v3_4x.py:292,313).
   - The test is about 88% NP. The model learns in_np_db odds of about 1.4–3.4, against roughly 4.4 implied by the test.
   - v13 instead:
     - importance-weighted by coverage × popularity cell (O eval/report.py:103-130);
     - excluded e180 from its ranker pools ("costs 0.024", report.py:61);
     - added cleared-NP counterfactual copies at non_np_share .22 (O rank.py:20,425).
4. **Missing prior information:**
   - organism counts (COCONUT, LOTUS, seed);
   - separate in_coconut and in_lotus flags;
   - NPClassifier pathway_0..6 and patents;
   - np_likeness, which is computed in serve (S:~2905) but not fed;
   - relative prior features (a prior composite's gap, pct and fgap; O rank.py:160);
   - a monotone prior head.
5. **No formula-group or within-formula features.** v13 has n_formulas, formula_isomers, formula_share, formula_np and formula_lit, plus per-(query, formula) gap/pct/fgap/fmax_gap/fmean (O rank.py:152-174). v30's gap, z and rank features are per query only (SA:315-356).
   - Attention averages; it doesn't count. The model therefore can't learn dilution by n_f, and large formulas skew the softmax.
6. **Sign constraints only on C1.** The C1 hinge (+80·max(0, s_c1 − .98)) was fit to identical values in all 5 folds, which suggests it sits at a grid boundary.
7. **Key aggregation.** Both use max per metric_key. The ideal is logsumexp over *distinct structures* that share a key (stereoisomers), after removing exact tautomer duplicates. Summing duplicates double-counts one hypothesis.
8. **Little training data.** About 2.5k queries per fold.
9. **Bugs in v30:**
   - **(a)** The top-25 backfill comes from `_CURATED_FALLBACK_SMILES`, not from ranks 26+ (S:3011, 1885).
   - **(b)** Training drops non-finite ll_fwd rows (eval_set_attention_v3_4x.py:548), but serving imputes the query minimum (SA:217).
   - **(c)** Serving scores duplicate metric_key rows inside the attention set; training deduplicates them.
   - **(d)** s_analog: training uses mode_b, serving uses the balanced pub+e180 score (S:2867). Possible drift.

**Retrieval (truth in slate)**, measured on `serving_matched_v29_20261210` with 1,012 queries [V]:

| Slice | Truth in slate |
|---|---|
| Present, all | 97.0% |
| np250 | 100% |
| low-lit NP | 98.7% |
| heavy / non-[M+H]+ | 97.7% |
| e180 | 99.4% |
| **pub** | **90.1%** |
| **C3** | **75.2%** |

So on present truths the loss is mostly ordering. Loss mechanisms to remove:
- the prior is used twice (it orders half the 256 slots and feeds the ranker again);
- formula pre-selection is a hard cut;
- Spec2FP is a lossy step;
- C3 caps are fixed (48 ADM / 44 BRICS) and the list is truncated at 512.

**Information bottlenecks:**
- peak caps (forward 128/scan, C1 32, Spec2FP 128 × 8);
- base-peak normalisation (absolute intensity and SNR are lost);
- stepped CE reduced to its mean for formula-DP and Spec2FP;
- one scalar per expert;
- C1 features zeroed in favour of a single hinge;
- 6 prior scalars;
- generated rows zeroed (no pi(s | Gen)).

## 5. Prior, ranker and decision (agent table, [R] unless noted)

| # | Detail | v13 | v30 | Better | Fix for v30 |
|---|---|---|---|---|---|
| 1 | Literature | log1p (O rank.py:140) | log1p(clip 1e4), zeroed on C3 (SA:270) | = | — |
| 2 | Patents | log_pc_patents | missing | v13 | add |
| 3 | Synonyms, CIDs | yes | yes | = | — |
| 4 | Organism counts | coconut / lotus / seed (O:73) | missing | **v13** | add log1p counts (zeroed on C3) |
| 5 | DB flags | separate in_pubchem / in_coconut / in_lotus / in_library | merged in_np_db, in_curated, n_curated | v13 | split coconut and lotus |
| 6 | NP-likeness | np_likeness, seed_np_likeness | computed, not fed | v13 | feed it for all rows |
| 7 | Pathway | pathway_0..6 | missing | v13 | add |
| 8 | Relative prior | prior composite with gap/pct/fgap | none | v13 | add |
| 9 | Formula-group features | n_formulas, formula_isomers, formula_share, formula_lit, formula_np, formula_library (O:152-157) | none | **v13** | add |
| 10 | Within-formula relative features | per-(q, f) _gap/_pct/_fgap/_fmax_gap/_fmean (O:170-174) | per-query only (SA:315-356) | **v13** | add fgap and fmax_gap for ll_fwd, s_ret, s_specdelta |
| 11 | Softmax over unequal isomer counts | lambdarank pairwise; Arm1 within-formula (B decision.py:1747) | single softmax, no n_f | v13 | rows 9–10, plus a same-formula attention bias |
| 12 | Learner | LGBM lambdarank, 300 rounds, 31 leaves, MAP@25 | set transformer d64 L2, AdamW, softmax CE | v30 in principle | keep; fix the inputs |
| 13 | Labels | binary, multiple true tautomers allowed | single index after unique(q, mk) | = | — |
| 14 | Training pools | np + pub; **e180 excluded** (report.py:61) | 1,012 eval (e180 300) + 2,190 extra (enveda 800) | **v13** | drop or reweight enveda |
| 15 | Prior calibration of training truths | class mix .16/.45/.39 + importance weights by coverage × popularity (report.py:103-130) | about 55% non-NP DB truths, uniform weights | **v13** | importance-weight to NP .88 / lit0 .68 |
| 16 | Non-NP robustness | cleared-NP copies at .22 (rank.py:20,425) | implicit via enveda | v13 | cleared copies at about .12 |
| 17 | Absent-truth queries | excluded | excluded | = (correct) | — |
| 18 | Negatives | ≤ 2,000 random + hard_neg | full slate | v30 | — |
| 19 | OOF / ensembling | 5 family folds | 5 × 4 × 3 = 60, geometric mean | v30 | — |
| 21 | Non-finite ll_fwd | — | dropped in training, imputed in serve | **bug** | same floor in both |
| 22 | s_analog / in_np at serve | — | different definitions train vs serve (S:2867, 2898) [I] | drift risk | parity test |
| 23 | Cross-formula vs within-formula decision | S2o order + Arm1 within-formula refit, bounded and sign-constrained | one joint model | trade-off | rows 9–10 or a factorised head |
| 24 | DB vs C3 mixture | per-query π(q) sigmoid incl. p_absent; channel temperatures; monotone envelope (decision.py:2830-3160) | scalar b_c3, unused in scoring (SA:830) | **v13** | per-query π(q) head on inner OOF |
| 25 | p_absent | used in π(q) | not used | v13 | feed it |
| 26 | Monotonicity | Arm1/Arm2 bounded, signed | only the C1 hinge | v13 | softplus-weighted additive prior head |
| 27 | C1 bonus form | in-model library features | hinge τ .98 / w 80; evals covered linear +3/+5·s_c1 (T40:212) [I] | risk | evaluate the exact hinge OOF |
| 28 | Temperature | fitted channel τ (decision.py:3386) | none | v13 | post-hoc temperature |
| 29 | Key aggregation | max per mk (replay.py:109-127) | max per mk (S:3006) | = | logsumexp over distinct stereo structures |
| 30 | Duplicate rows | — | all scored at serve, deduped in training | small bug | dedupe before scoring |
| 32 | Top-25 backfill | widens past the head limit (replay.py:133) | generic fallback SMILES (S:3011, 1885) | **bug** | backfill from ordered_mks[25:] |
| 33 | Query context | n_cands, query_mass, ppm | forbidden (SA:44) | mixed | allow formula-level counts |

## 1. Input, mass, adduct and CE (agent table)

**Public test facts** [V, agent]:
- 400 bags, 1,213 scans, all timsTOF.
- Adducts: [M+H]+ 959, [M-H]- 193, [M+CH2O2-H]- 31, [M+Na]+ 22, [M+NH4]+ 4, [M+K]+ 2, [M+Cl]- 2.
- 298 scans are stepped; 108 bags mix adducts; 34 bags have no [M+H]+.
- **0 of 400 bags have scans that disagree by more than 10 ppm** in neutral mass (p99 3.7 ppm).

| # | Detail | v13 | v30 | Better | Fix for v30 |
|---|---|---|---|---|---|
| 1 | Bag mass when scans disagree | median, but Stage-B C1 retrieves around **every distinct per-scan mass** and unions the results (B serve_c1_matcher.py:686-745) | one median (S:453), one window; only a warning above 10 ppm | v13 (insurance; moot on the public test) | cluster per-scan masses and retrieve each cluster |
| 2 | Window | ±10 ppm, hard cut | ±20 ppm + Student-t ppm likelihood | v30 | keep |
| 3 | Batch recalibration | none | median offset from analog hits ≥ .85, clip ±8 (S:3278-3392); library m/z stands in for theory; σ discarded | v30 in principle | use the theoretical m/z from the reference structure; feed σ into log_p_ppm |
| 4 | ppm across scans | — | mean over scans | v30 | keep |
| 5 | Unparseable adduct | row dropped | falls back by polarity and still feeds the median and forward | mixed | use fallback scans only when no scan parses |
| 6 | Adduct vocabulary | strict grammar, 22 adducts | big alias table | v30 | keep |
| 7 | [M+2H]2+ in forward | dropped | mapped to the [M+H]+ id with a 2+ precursor (physically wrong) | v13 | drop charge ≠ ±1 scans when others exist |
| 9 | Primary-adduct tiebreak | — | lexical | — | prefer protonated, then summed intensity |
| 10 | **Upper m/z bound** | removes peaks > precursor + 2.0 **for every model** (O data/corpus.py:34) | **none** for forward/spec2fp/iso; the forward corpus was trained with +2.0 cleaning → **train/serve skew**; 22% of scans keep such peaks in their top 128 | **v13** | `raw_mzs <= pmz + 2.0` in `sanitize_scan`, before the cap |
| 11 | Filter vs cap order | filter, then top-512 | top-512, then filter | v13 | covered by row 10 |
| 18 | **C1 exact-match adduct** | same adduct + Δprecursor, or Δneutral mass (B serve_c1_matcher.py:290-306) | precursor ±20 ppm + **polarity only**; the index has no adduct (V retrieval/compact_c1.py:283-305); wrong-mass hits get injected (S:2464) | **v13** | store the adduct; match on neutral mass |
| 19 | **Analog-search scans** | **all scans** per polarity, max per reference (Wr analogs.py:280-311) | **one "richest" scan** per polarity (S:944-955), usually the noisiest high-CE scan | **v13** | query every scan (≤ 9), max per reference |
| 20 | Specdelta / spec2fp scans | B: ≤ 32 stratified by polarity/adduct/CE | specdelta: richest scan; spec2fp: linspace ≤ 8 | v13 | stratify |
| 21 | **Forward scan aggregation** | sum **and** mean; inverse keeps mean **and** max | sum only, over mixed adducts | **v13** | add max and per-adduct-kind means |
| 22 | CE parsing fallback | — | drops negative tokens ("-60,-40,-20" → nothing) (S:273-296) | small bug | abs() |
| 23 | Stepped CE into spec2fp | — | mean/100: 20/40/60 looks like 40 | — | n_ce / min / max (retrain) |
| 26 | Precursor isotope | — | raw peaks, fixed transmission .80/.75 | v30 | learn transmission per m/z bin |
| 27 | Schema hardening / dedup | thorough; dedups spectrum_id (K:964-1048) | none; duplicate rows double-count in the forward sum | v13 | dedup identical scans |
| 29 | Modcos NL shift across adducts | — | Δprecursor without adduct correction | = | shift by Δneutral mass |

**Top input fixes:**
1. Analog search on all scans.
2. Adduct-aware C1.
3. Max and per-adduct companions to the forward sum.
4. The precursor + 2.0 m/z cut (train/serve skew).
5. Clustered-mass retrieval as insurance.

---

## C. Why previous unified / per-peak rankers failed (autopsy, about 270 records; agent, spot-checked)

**The bottom line:** no learned unified, per-peak or cross-candidate ranker has ever beaten the LightGBM stack, offline on board-tracking panels or on the board itself.
- **As columns inside the stack**, neural models did reach the board: E2E v10.2, E2E-v2-ZeroCE, the joint-inverse tower and the per-peak readout.
- **As replacements, every one lost:**

  | Release | Board score |
  |---|---|
  | v10.6 | .492 |
  | v15.9 | .495 |
  | v28 | .431 |
  | v22.1 | .293 |
  | v15.8 | .121 |
  | v22fs | .000 |

**Failure modes, by approximate number of attempts killed:**
1. **Prior or shortcut collapse (about 45).** Shortcuts include NP-likeness, complexity, formula singletons, 1/N_frags, corpus-vs-DB source and the Peak→Atom prior. The anti-prior fix then costs standalone accuracy.
2. **Redundancy (about 25).** The model doesn't beat its own inputs: SpecUni heads copied existing engines, and the v10 posterior ≈ ll_fwd.
3. **Gating on panels that don't track the board, or against predecessors.** This covers about 50 SpecUni records; four times, H2 +.03 became a board change of −.01 to −.034.
4. **Training slate unlike the serving slate (about 15).** Examples: cands = 20, K16 or K ≤ 25 at train vs 128–335 at serve; easy catalogue negatives.
5. **Absent-truth and C3 mishandling (about 12, and the costliest on the board).** Examples: the v10.6 pi_bias, v28, v22.1.
6. **Serving differs from eval, or fails silently (about 15, including 7 blank or zero submissions).**
7. **Too little supervised data (about 8).** Roughly 2.7k W1 queries, and 810 queries per fold.
8. **In-sample channel inputs (about 6).** Examples: v9 Head-A, the libopen2 ll_fwd, r2_32k.
9. **Leaks found late (about 10).**
10. **Abandoned before any ranking read (about 25).**

**Why .518–.529 works:**
- An s2 LGBM that holds the prior and the relative-rank features.
- Neural models only as SwapGuard-clean spectral residual columns.
- A decision layer of at most 29 parameters: monotone, family-OOF, reordering within formula, plus π(q) from p_absent.
- C3 balance preserved: pi_p50 ≈ .2, w_c2 ≈ 1.85.
- Zero fallbacks.

**Requirements for the next per-peak ranker (checklist):**

| # | Requirement | Prevents |
|---|---|---|
| R1 | Factor the score as log L(bag\|s) (prior-free, SwapGuard-gated during training) + log π(s\|q) from a separate head, with no prior gradient into the per-peak trunk | mode 1 |
| R2 | Invariance gates: perm on wrong spectra, shuffled slate order, formula-group-size ablation, complexity-matched rivals, source balance | mode 1 variants |
| R3 | Beat its own inputs per stratum, and v13 per stratum as a **measuring stick**. (The agent suggested feeding v13's OOF score as a skip input. That would be a serve-time legacy ensemble, which the user's rule forbids. The equivalent is a floor built from our own retrained channels.) Watch the residual scale | mode 2 |
| R4 | Every input OOF at the model's fold; check in-sample margin vs OOS margin (≤ 1.2×) | mode 8 |
| R5 | Training slates come from the **serving builder** (same K 256–335, DB+C3 mix, denoise, caps); rivals are truth-near and complexity-matched | mode 4 |
| R6 | Train with absent-truth queries via a per-query π(q) DB/C3 mixture (a null logit alone does nothing; see §A.2). Learn π(s\|Gen). Gate on theft and flood rates and on c3_nhood70 with seeds masked | mode 5 |
| R7 | Pretrain the per-peak likelihood on 300k+ library owners; the cross-candidate decision has ≤ 100 parameters on about 2.7k queries, or show the learning curve (25/50/100%) hasn't flattened | mode 7 |
| R8 | Promotion: paired per-query CI vs v13_shipped on board-tracking cells (EnvNP_DB, NP500/timsTOF-nhood, C3 at a ≈ .27). H1/H2 never decide. Show the gate can fail | mode 3 |
| R9 | Serve == eval: top-25 overlap ≥ .99 on every slice (including pub_heavy550), fail-closed fallback counter, pinned image, real-T4 rehearsal | mode 6 |
| R10 | Leak audit: P(non-null \| truth) = P(non-null \| decoy) per class; V4/H2 alias closure | mode 9 |
| R11 | One owner and one line; each stage gives a board-panel ranking read; a written stop rule, honoured | mode 10 |
| R12 | Keep v13's channel balance (pi_p50, w_c2, hyp@1); one board probe with an interval written down beforehand | v10.6, v12, v15.9 |

**Inherent limits:**
- Little board-like labelled data, so the decision layer must stay low in degrees of freedom.
- Offline panels can't certify gains under about .03.
- The prior is necessary: physics alone reaches an NP oracle hit@1 of only .16–.51.

**The realistic win condition:** a prior-free, OOF, SwapGuard-clean per-peak *likelihood* that improves C2 on NP and pub (the oracle shows +.12 to +.26 headroom), sitting inside a low-DOF, regime-weighted product with our prior and C3 machinery. It is judged by its marginal effect there, not as a monolithic replacement.

**How this maps onto sections 1–5:** many of the cheap, high-value wins are not a new ranker at all. They are the fixes v13 already had and v30 dropped:
- latent CE and the domain EM (§4);
- C1 priors and calibration (§2);
- learned Stage-1 slot selection (§2);
- the training-mix importance weights and formula features (§5);
- all-scan analogs and the pmz + 2 cut (§1).

The per-peak model's natural slot is the comparative residual over per-peak log-densities (§4 rows 4/18/19), built under R1–R12.

## 2. DB retrieval, C1/library matching and analog search (agent; key rows checked against code by the advisor)

**Findings that change the picture:**
- **v13's neural C1 matcher never ran.** `run_v8_stage.py:358-395` never passes `--c1-ckpt`. v13's C1 evidence is therefore the Stage-1 entropy library features only.
- **v30's C1 only acts above cosine .98.** Verified at SA:832, SA:1088-1101 and S:2490-2493. The C1 features are zeroed (`zero_c1_features`), so a match with cosine .65-.98 contributes nothing beyond injection into the pool.

| # | Detail | v13 | v30 | Fix |
|---|---|---|---|---|
| 5/6 | Window and offset | ±10 ppm | ±20 ppm with a .004 Da floor. The batch offset is used by C1 and the DP but **not by the DB window**. The offset is estimated against e180 refs (same bias) | centre at nm/(1+offset); calibrate on theoretical m/z; add a ppm term to slot ordering |
| 8/11/12 | Slot selection | LGBM over every window row (median 6.4k light / 509 heavy) | 256 slots. Half A: curated by (n_cur, a1), then non-curated within DP formulas. Half B: Spec2FP + prior. **Neither half uses ppm or the formula posterior** | learned Stage-1 scorer over the whole window; K grows with window size |
| 9 | DP elements | — | `gf_slice[:, :10]` scores Si/B/Se/Na/K/As formulas as if those atoms were absent (S:1699, verified) | pass all 16 elements or exclude those formulas |
| 13 | Tautomer duplicates | merged over the top 100 | duplicates use up DB slots before the metric_key merge | dedupe before counting slots |
| 15 | Library lookup | **by structure**: all same-mode high-res spectra of each candidate, any adduct | by precursor, same adduct only | match by neutral mass across adducts |
| 16 | Similarity | entropy, 1:1, max(.01 Da, 10 ppm), with and without the precursor, max/mean over scans | sqrt cosine, top 32 peaks, .02 Da | entropy at .01 Da |
| 18 | C1 in the ranker | learned LGBM features (lib_sim_max/mean, frag, n) | inject top 8 at ≥ .65 + 80·max(0, s−.98) | calibrated monotone C1 log-odds, or turn the C1 features back on |
| 19 | **Priors of injected C1 rows** | — | pc_lit, synonyms, n_cids **hard-coded to 0** (S:2490-2493, verified) → true C1 hits are pushed down | look up a1 via the ik14 → row map |
| 21/22 | Analog search | Flash entropy hybrid (fragments + neutral losses), full 2.18M corpus, every scan; sim⁴ weighting + max(sim·Tani) | 352k refs, richest scan only, linear sim-weighted mean | all scans, larger reference set, sim⁴ + max |
| 4 | Unparseable adduct | dropped | falls back to ±1.007; an Na alias shifts the median by about 22 Da | exclude such scans from the median |

**Slot competition** (CPU simulation, Half A only):
- Curated truths: inside Half A 100% of the time when heavy, 92% when light.
- **PubChem-only truths: only 15% (heavy) and 2% (light)** fall inside Half A. Their recall depends on Spec2FP's top 128, which has no mass or formula term. This matches the 90.1% pub recall.

## 4. Evidence models (agent; key rows checked against code by the advisor)

**The headline:** v30's forward soup uses **the same `ForwardPhysicsV5` architecture and config as v13's Fwd6b** (d256, 6 layers, cascade DAG, latent-CE capable; the agent read the checkpoint configs). The gap is in serving, nuisance marginalization, comparative heads and training mix, not in the backbone.

| # | Detail | v13 | v30 | Fix |
|---|---|---|---|---|
| 8 | Latent CE | query-shared anchored posterior over {native, 15, 30, 45, 65} eV, also on CE-present scans; real timsTOF NPs shift by about +6.5 eV; **EnvNP +.0147, significant** (latent-ce-zeroce.md:117) | `apply_latent_ce` only fires when `has_ce == 0` (physics_v5.py:2358, verified). Every test scan has CE, so it never fires | port `infer_anchored_latent_ce_bag`; later, train with CE jitter and grid marginalization |
| 9 | Fragmentation domain | EM over {timstof, qtof, orbitrap} chemistry domain, measurement domain fixed; **EnvNP stepped +.050, significant** (forward-tta_v1.md) | fixed `domain = instrument` | split chemistry and measurement domain; marginalize chemistry at serve |
| 10 | Query δppm | empirical-Bayes grid, W1 +.0016 | learned offset only; batch-offset σ discarded | feed in the batch offset and σ |
| 13 | **Heavy-molecule fragment store** | — | v7 contrastive trained with `Heavy3CutMolStore` (3 cuts on status==1); serve calls plain `build_store` (serve_scorer.py:1012, verified) → heavy candidates get 2-cut sets the fine-tune never saw | use Heavy3CutMolStore at serve |
| 11 | Spec2FP unknown adduct | — | maps to id 0 (spec2fp_window.py:87, verified; the agent says id 0 = [M+2Na-H]+) | UNK id |
| 12 | Precursor isotope charge | — | z is always 1 (iso:303-305) | carry the charge through |
| 4/18/19 | Comparative and peak-pair structure | E2E/TreeCross: Δm RoPE between peaks, same-formula comparative attention, peak → atom cross-attention | per-candidate pointwise likelihood; comparison only via the scalar set-attention afterwards | rival-aware residual over per-peak log-densities; Δm peak-pair bias |
| 20 | Library inside the model | E2E donor readout (only about 800 steps trained) | separate SpecDelta | peak-aligned donors as extra keys, with copy quarantine |
| 17 | Scan aggregation | softmax scan weights × eff_n = S/(1+S/8); √N_eff measured +.0025 | sum | saturating weights |
| 23 | Contrastive mix | — | e180 multiplier .4 → **.4–1.5% effective share**; 20% of bags are fwd5-generated NP spectra (self-distillation) | upweight real timsTOF NP; cap the distilled share |
| 25 | Negatives | TreeCross 1–2-edit regio switches | same-formula Tanimoto-hard + model-hard | add edit-switch negatives |
| 14 | Rearrangements | off | off (`rearrangement_terms=0`) | try RDA/McLafferty items (flavonoids) |
| 28 | Train/serve parity | E2E p_max 160 train vs 256 serve | SpecDelta analog-sim trained on SpecEmbed cosine, served as modcos blend; 8 vs 16 analogs; SpecDelta turns NaN into 0 | parity fixes; fail closed |

v30 is ahead on data hygiene, on the explicit heavy/CHO/negative-mode upweights and on fp16 safety.

**Top 5:**
1. Latent CE on CE-present scans.
2. Chemistry-domain marginalization plus δppm.
3. Rival-aware comparative residual.
4. Δm peak-pair bias.
5. In-model library donors.

**First, the cheap fixes:** the heavy store (row 13) and the e180 weighting (row 23).

## 3. C3 generation (Track 201 read-only code diff, [R])

| # | Detail | v13 | v30 | Better | Fix for v31 |
|---|---|---|---|---|---|
| 1 | Seed selection | 3 sources: NP-catalogue edits over all COCONUT/LOTUS in `q_mass - edit ± 10 ppm` (O `generate/pipeline.py:69-86`); spectrum-guided DB edits over whole ~100M DB ranked by max Morgan-2048 Tanimoto to top-5 Stage-1 refs, `guided_k=20` (O `guided.py:54-60,151-181`); `c2` neural writer on top-1 formula (Wr `aligned/serve.py:181-184,206-253`). | ADM draws only from ~100k spectral library (`analog_refs_v2`: `pub[:12]`, `e180[:4]`, `Spec2FP-v4` op-mass-locked `k=32`, S:767-815,1204-1208,2533-2570); BRICS uses 8 modcos + 8 Spec2FP donors + top-8 Pass-1 DB (`3641`); curated-missing mass lookup (`1515-1520`); `move_regio` OFF (`2360,4021`). **Bug at S:727:** `uniq_mass = pmz ± proton` mis-centers non-`[M+H]+/[M-H]-` donors. | Mixed: v13 has ~1000× wider whole-DB seed coverage; v30 has sharper direct spectral targeting | Add whole-DB `Spec2FP-v4` op-mass-locked seed query over `isomers-index` + `isomers-morgan2`; fix S:727 to exact neutral mass; enable `move_regio` on top-5 Pass-1 DB seeds |
| 2 | Edit operators / mass deltas | `edits.py:34-54,204-210`: 38 ops (14 `±` groups incl. `malonyl`, 4 redox, 6 `Δm=0` `move:*`); `guided.py:48-51` uses 11 ops (no `detach`). | ADM (`analog_delta_m.py:112-240`): 44 signed `±` ops (adds `±H2O`, `C2H4`, `CO`, `CO2`, `NH`, `CH3N`, `feruloyl`, `benzoyl`, epox, `CH2`; drops `malonyl` and all `Δm=0` `move:*`). BRICS (`brics_synthon_c3.py:113-133,862-929`): 2-synthon recombination. `move:*` disabled by default. | v30 on non-isomeric edits + BRICS modular swaps; v13 on `Δm=0` `move:*` & `malonyl` | Add `malonyl` (`C3H2O3`) to ADM; enable `--enable-move-regioisomers` seeded from Pass-1 top-5 DB (`ll_fwd + iso + ppm`) |
| 3 | Active routes | NP-catalogue edits + guided DB edits + `c2` writer (512 draws, top-50 inserts within 100); 0 BRICS, 0 curated-missing. | Curated-missing (`is_c3=0.0`, S:1495) + ADM + Pass-2 BRICS; 0 guided DB edits, 0 writer, 0 `move`. | Complementary | Keep v30's 3 routes + whole-DB `Spec2FP-v4` ADM seeds + `move:*` (and `C3-Beam-2Step` where needed) |
| 4 | Formula / mass handling | Rigid `±10 ppm` (bug in `guided.py:161-162`: tol scales with `target`, not `query_mass`); writer locked to single top-1 formula. | Adduct-aware median neutral mass (`432-462`), `0.005 Da` floor, `charge_adj_mass`; BRICS uses exact `FormulaTuple` over Pass-1 top-2 formulas (`2021-2083`). **Bug at S:1288-1296:** ADM is NOT passed `candidate_formulas`, so ADM matches by `Δm` only (isobaric noise at high mass). | **v30** (cleaner & physics-grounded) | Pass `ppm_offset`-corrected target mass & top-K `sirius_formula_dp`/Pass-1 formulas into ADM (`S:1288`); allow BRICS to fall back to `sirius_formula_dp` when DB pool is empty |
| 5 | Budgets & dedup | Unbounded edit pools → top-500 shortlist → top-50 writer inserts; tautomer `metric_key` dedup only at final `slot_fill` (`serve.py:436-458`). | `max_candidates=512`, `max_db=256`; ADM uncapped → hybrid `14+34=48` via `Spec2FP-v4` (`1293-1338`); BRICS `384→64` (`44+20`, `2079-2106`); unified `seen_mk` dedup across routes. **Subtlety at S:2625-2626:** `cands[:512]` truncates by insertion order, so large curated-missing windows can silently clip ADM. | **v30** | Reserve explicit C3 slots (or cap curated-missing via `s_ret`) so `2625-2626` never clips ADM; check `ik14`/`adm_mk_to_idx` overlap after `mk_fn` canonicalization |
| 6 | Generated-row features `pi(s \| Gen)` | Stage-1/2 (`rank.py:74-105`, `pool.py:53-85`): `generated`, `guided`, `edit_kind`, `guided_kind`, `n_routes`, `guided_routes`, `seed_np_likeness`, `seed_organisms`, `seed_literature`, `guided_sim`; `slot_fill` adds `sampled_gap`, `log_w_rank`, `pmi_gap`. | Only `is_c3`, `c3_route_adm`, `c3_route_brics` (all DB priors zeroed, SA:266-284). **Waste at S:1351-1368 & 2155-2172:** ADM already computes `seed_sim`, `op.prior_weight`, `site_bonus`, `n_supporting_seeds` (`analog_delta_m.py:1033-1070`) and BRICS computes synthon log-freq, core retention, peak/NL support (`brics_synthon_c3.py:926`), but `S` discards ALL of them! | **v13** on `pi(s \| Gen)`; **v30** on cross-channel relative physics features (`gap_db`, `gap_c3`, `z_db`) | Retain & feed leak-audited `c3_seed_sim`, `c3_n_support`, `c3_op_prior`, `c3_route_move` into `SetAttention` (zeroed on DB rows) |
| 7 | C3 scoring & integration | Asymmetric 3-tier: NP/guided edits scored by 5 Stage-B engines, **but `written` rows are NEVER scored by Stage-1/2 or Stage-B physics** (`score_written_hyp_phys: false`, `model_bundle.json:60`), bridged by 6-feature `Arm2` heuristic (`decision.py:3148-3200`). | 100% symmetric Pass-1/Pass-2 physics scoring (`ForwardPhysicsV5` + `Spec2FP-v4` + `SpecDelta v2+v3` + `s_analog` + `iso` + `ppm`) for ALL DB + ADM + BRICS rows (`3549-3795`), jointly ranked by `SetAttentionEnsemble` (missing per-query `pi(q)` mixture). | **v30** (decisively cleaner architecture) | Keep 100% symmetric physics scoring across all C3 routes + add per-query `pi(q)` DB-vs-C3 mixture head & `pi(s \| Gen)` features |
