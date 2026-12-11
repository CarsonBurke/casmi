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
  2. **ONE end-to-end differentiable model:** `Forward-v10` runs LIVE inside `BilateralPairformerV33` (`P_obs ∪ P_pred_absent`, learned detection head, live `h_post(c,p)`, `M=8` pure-sim `reflib_v2` AF3 template cross-attention, candidate-axis union attention, dual-stream context-gated head with continuous `c1_*`, zero C3 `np_likeness`), hybrid bitwise-identical `K_grad/K_nograd`, decoupled L2-SP (`w=2.0`) + aux NLL. Post-Arm-A v33-v2 adds paired-exchange `L_exchange` on acquisition-matched close isomers, fragment co-occurrence ablation, and `nested-slate-posterior` adaptive C3 budget (`docs/ideas/nested-slate-posterior.md`).

## Active Pipeline (`2026-12-11 13:52 MST`)
- **`v32_zeroshot + --disable-alt-hyps` STAGED & QUEUED FOR GATE 2 -> SUBMIT (`.worktrees/v6-makefast-p2` `4d3042ec`, `3.562 GB`):**
  - Re-anchored LB prereg: **`0.511–0.519 [0.503, 0.529]`** (`BCM_v13cond 0.7590`, `BCM_exact 0.7703`, `+0.0254` vs `35660`). Fixed lazy `casmi.kernels.*` imports in `casmi_src.zip` (302 files, 0 legacy).
  - **`35838` (`v32-gate2-replay`, `7G`/`4G`)** queued behind `35834` -> push & submit on Kaggle immediately after PASS.
- **Persistent `data/cache/reflib_v2_v10_sketches/` Store BUILT (`34ce2cab`, `4.6 GiB` mmap, `1.33M` spectra, `78.5%` matched, fold-invariant `q_unif`).** Track 245 AF3 template probe PASSED (`+35` flips, `+0.0175 [+0.0050,+0.0276]` dMRR, Perm AUC `0.5006`).
- **GPU Chain (`.worktrees/v33-forward-v10` `95ecfc33` + `.worktrees/v33-joint-e2e` `e35da79a`, 45/45 tests, colleague GO `2bb305e0`):**
  - `foldA` DONE (`35705` s1 + `35758` s2). `foldB-s1` DONE (`35811`, 22m via `--no-checkpoint-cascade`).
  - **`35834` (`foldB-s2`, `checkpoint_cascade=True` fixed)** RUNNING (step 200+/800, `26.4G` VRAM, `step_ms=2.0s`) -> **`35835` (`eval_forward_v10_oof`)** -> **`35836` (`pack_panel_v13cond`)** -> **`35849` (`fwd-v10-full-alldata-s1`, `--no-checkpoint-cascade`, `--after-success 35836,35848`)**.
  - **Pretrain Joint Bags & Smoke (`e35da79a`, 28× faster `featurise.ensure` + threaded templates):** `eval_1012_v13cond` DONE (`35820`); **`35846` (`v33-bags-pre25k` + colleague 368-part `context_tokens/base`)** -> `35847` (`split-fold1`) -> **`35848` (`v33-joint-bf16-smoke` 200 steps + `audit_hybrid_vs_full_gradient_parity` on 16 real bags + serve latency profile)** -> launches Arm A + matched Arm A-frozen + Arm A-no-hpost + Arm A-shuf-tpl + Arm A-is50 (`foldB/s1` equal-volume overlap test) + Arm B' / Arm B!
- **Data & Diagnostics:** `pt80k` assemble DONE (`35636`), final `pt80k-c1-c7` (`35637`) running; colleague `approx_pack128` union negatives DONE & guided C3 trace PASSED (`121/121` clean); colleague `rvo-v32/v13-stages` (`35844/35845`) running crossed reach-vs-order audit. Track 250 recall audit found 13/18 `v13` C2 edge was `roster/v2` oracle-`pmz` artifact (test is 100% 4-dec timsTOF), while 85/102 misses are C3 reachability (`v13` `c2-served` writer hit 43 of them) + 3 small LB DB wins (`+0.0064` C2: `metric_key` canon, calibrated `iso_m2_hal`/`na_h_swap`, `35 ppm`).

## Settled (reopen only with new evidence)
- **Additive `reflib_v2 c1_log_lr` (w=1) & `c1_min_cos=0.98` gate:** Falsified (`-0.036` all_1012; 0.98 gate zeroed 572k rows). Feed continuous `c1_*` as learned Stream B / context inputs.
- **Panel fine-tuning on full-`v8` `extra_2148` (`35640`/`35678`) & linear Part-5 C3 add-ons (`35704`):** Falsified (`-0.014..-0.016 BCM`; `-0.0059 BCM`). Ship zero-shot OOF `E` for `v32`; learn union arbitration in `v33`.
- **Unpenalized alt-hyps (`38/38` FP thefts, `-0.0205 pub`):** Disabled for `v32`; retain calibrated `iso_m2_hal`/`na_h_swap` in `v33`.
- **SpecProtenix M1a (broadcast PDE target, not in `v33`) / Track 240 scalars / Top-7 `FragHead` (35% cov) / `E+Motif` / `A1,A4,A5,B8` / blind serve EM / `Forward-v9` / `IonizeBayesNet` / `QueryNet v1`:** Dropped/killed.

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
