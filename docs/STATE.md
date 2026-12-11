# STATE: the only working memory (advisor and lead)

Read this file on every resume, and nothing else by default. **Rewrite it in place, never append. Keep it under 80 lines.**
- When a queue item is done, delete it. Its trace is the commit.
- When a correction recurs, it becomes a Rule below. Cite the rule's number; don't re-explain it.
- Everything else (records, ideas, the long docs, transcripts, the advisor log) is a cold archive: search it with `casmi.records find`, never read it wholesale.
- Detail for queue items: docs/v13_vs_v30_detail_diff.md (§ numbers below).

## Baseline & Primary Gate (committed `be0c9536`, `19dc4cd5b`, `3a2dacc4a`)
- **Board:** v13 .529 (top ~.578, pubnb .531), v8 .526, v7-fix .518, v15.9 .495, **v31_f010 (`59690969`) .494**, **v31_f035 (`59690972`) .488** (keep `f=0.10`), v28 .431, v30 .406. Quota `2026-12-11 UTC`: **3/5 left**.
- **Pre-registered ZERO-FIT primary gate:** **`BoardClassMix_v13cond = 0.85 * MRR(v13_C1 ∪ v13_C2) + 0.15 * MRR(v13_C3 | v13_cond)`** (`eval_f=0.00`) + **`BoardClassMix_exact = 0.85 * C1C2 + 0.15 * C3_238`** (10/10 on `6_clean`, `LOO RMSE=.0186`), strictly anchored to **`v31_anchor (35660) = 0.7336 / 0.7447 <-> LB 0.494`**. Mandatory physics guardrail: `v13_C2(zp)` / `C2(t=0)`.
- **Global Optimum (`JointForwardPairformerV33` — NO frozen hand-offs, NO hardcoded gates):**
  1. Generative pretrain of `Forward-v10` on **100% of clean spectra** (`1.55M` scans, H2 + `eval_1012` + `extra_2148` excluded, `0` `ik14`/`skel` overlap).
  2. **ONE end-to-end differentiable model:** `Forward-v10` runs LIVE inside `BilateralPairformerV33` (bilateral `P_obs ∪ P_pred_absent`, learned detection head, `h_post(c,p)` live posterior fragment states, `M=8` pure-similarity `reflib_v2` AF3 template cross-attention with `q_unif` sketches, candidate-axis attention over the full union, dual-stream context-gated head with continuous `c1_*` & zero C3 `np_likeness`), trained listwise with hybrid bitwise-identical `K_grad / K_nograd` + L2-SP + aux NLL. Detached `E-v33-v1` (on 2-fold OOF `Forward-v10`) is our baseline & "detached Forward" ablation arm.

## Active Pipeline (`2026-12-11 12:15 MST`)
- **`v32_zeroshot + --disable-alt-hyps` STAGED & QUEUED FOR GATE 2 -> SUBMIT (`3.561 GB`, `.worktrees/v6-makefast-p2` `407936f6`):**
  - Re-anchored LB prereg: **`0.511–0.519 [0.503, 0.529]`** (`BCM_v13cond 0.7590`, `BCM_exact 0.7703`, `+0.0254` vs `35660`; pure-parity fix `IsoRefine` outside 608 cap + `e_ensemble.pt` `pearson_r=1.0000000`, `v32_factorised_params_f010.json` SHA-verified).
  - **`mlq 35788` (`v32-gate2-replay`, `--after-success 35758`, ~3m GPU):** Check 1 (`python -I`), Check 2d (10-bag heavy stress), Check 2e (30q `Serve==Eval >= 0.99`, exact `casmi_v32_full.py` flags) -> push & submit on Kaggle immediately after PASS.
- **Track 245 AF3 Template Probe — CLEAR PASS (`docs/experiments/2026-12-11_v33_t245-af3-template-probe.md`):**
  - Pre-spec primary `mixed_sym_both`: `+21` flips (`+0.0096 [+0.0018,+0.0164]` dMRR, perm `+0`). Post-hoc serving-pure shifted-analog (`c1_share=0, |dM|>=0.05 Da`): **`+35` flips (`+0.0175 [+0.0050,+0.0276]` dMRR, Perm AUC `0.5006`)**; both Tanimoto bins `>=0.6` (`0.720`) & `0.4-0.6` (`0.692`) strictly positive; `q_unif` matches Forward-v8 posterior (`0.6816` vs `0.6781` -> `<15m` CPU `reflib_v2` sketch cache!).
- **GPU Chain (`.worktrees/v33-forward-v10` `35a2dcc7`, fused Triton + fold-filtered `foldB`):**
  - `35705` (`foldA-s1`) DONE (`nll_obs=-0.38`, `explained=0.80`, `0` overlap).
  - `35758` (`foldA-s2`, 800 steps, `step_ms=2.03s`, `wait_ms=0.1ms`) RUNNING -> `35788` (`v32` Gate 2, ~3m) -> `35776` (`foldB-s1` on half-batch `epoch_v3_clean_b4_foldB`, ~14m) -> `35777` (`foldB-s2`, ~24m) -> **`35789` (`fwd-v10-full-alldata-s1`, 100% clean spectra, `eval_1012`+`extra_2148` excluded)**!
- **Code Built / Building in Parallel (ZERO GPU wait):**
  - **DONE (`29aaafd7`, `.worktrees/v33-e-pairformer`, `17/17` tests):** Frozen `BilateralPairformerV33` spec v1 + `bilateral_packer.py` + NorMuon/WSD/EMA `train_e_v33.py` (all 12 Rule-8 arms).
  - **Track 247 (`5bed6ba2`):** `eval_forward_v10_oof.py` + `build_reflib_v2_v10_sketches.py` (`q_unif` `<15m` CPU) + `score_and_pack_v33_bilateral.py` (pure-sim `M=8`, `--export-pass1-ll-parquet`, C3 `curated_missing` leak guard).
  - **Track 248 (`b6bc6e4c`, `.worktrees/v33-joint-e2e`):** `JointForwardPairformerV33` (end-to-end differentiable Forward-v10 LIVE inside `BilateralPairformerV33`, bitwise `K_grad==K_nograd`, `h_post(c,p)`, joint swap + train-truth rival bias gates).
  - **Colleague `136b6f7a` + `pt80k` (`35635..35637`):** Streaming context-token table (`35761`) + union generators (`35764..35771`) + final 80k slate chunk.

## Settled (reopen only with new evidence)
- **Additive `reflib_v2 c1_log_lr` (w=1) & `c1_min_cos=0.98` gate:** Falsified (`-0.036` all_1012; 0.98 gate zeroed 572k rows). Feed continuous `c1_*` as learned Stream B / context inputs.
- **Panel fine-tuning on full-`v8` `extra_2148` (`35640`/`35678`) & linear Part-5 C3 add-ons (`35704`):** Falsified (`-0.014..-0.016 BCM`; `-0.0059 BCM`). Ship zero-shot OOF `E` for `v32`; learn union arbitration in `v33`.
- **Unpenalized alt-hyps (`38/38` FP thefts, `-0.0205 pub`):** Disabled (`--disable-alt-hyps`).
- **Track 240 standalone scalars / Top-7 `FragHead` (35% coverage, untested at high coverage) / `E+Motif` / `A1,A4,A5,B8` / blind serve EM / `Forward-v9` / `IonizeBayesNet` / `QueryNet v1`:** Dropped/killed.

## Rules (each one was a repeated correction)
1. Every result reports paired family-cluster bootstrap CIs on **all** of np250, np_lowlit, np_highlit, heavy550, pub, e180 and c3, never a chosen subset.
2. Register the prediction before the result.
3. Channel inputs are OOF at the model's fold; the in-sample/OOS margin ratio must be ≤ 1.2.
4. Serve == eval: top-25 overlap ≥ .99 on every slice.
5. A new feature must pass an AUC check (truth vs decoy, seeds masked vs unmasked) + permuted/same-precursor swap AUROC ≤ .52 before use.
6. Judge against v13 per cell (`BoardClassMix_v13cond` + `v13_C2(zp)` primary). H1/H2 never decide.
7. No final-selection talk, no LB hacks, no fusion with public notebooks.
8. No marginal-first sequencing: build the full version, then ablate. A ~.007 gain is not news.
9. Never hardcode thresholds/windows/gates when a learned function or continuous input works; cover true hyperparameters in the Rule-8 ablation batch.
