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

## Active Pipeline (`2026-12-11 16:15 MST`)
- **`v32` PARKED (not submitted):** `35873` (`v32-gate2-replay`) failed Rule 4 (`mean_ov25=.687`: `e180 .54`, `pub .688`, `np .832`) + Check 2d (`proj_2000_2xT4=615m`), and re-anchored prereg (`.511–.519`) is below `v13 .529`. Track 251 (`v33` serve) is the submission path.
- **`v33` Serve Driver COMMITTED & E2E VERIFIED (`.worktrees/v33-serve @ b729a7bf`, 31/31 tests):**
  - Isolated Contracts **PASS** (`303` files, `0` legacy, `rule5_c3_np_zero=True`, `s9_t4_guard=True`). Bundle: `3.62 GB` core (`2.31 GB` zip) + `4.88 GB` static mmap sketches (`0.96 GB` zip) = `8.49 GB / 3.27 GB` zip.
  - **40q raw `test.parquet` E2E (`35890`, BF16): PASS** — `40/40` valid25, `0` fallbacks, **`proj_1000q_2xT4 = 92.0 min` (conservative `143.9m` vs 540m limit)**, `peak_rss=6.48 GB`, `peak_vram=4.15 GiB`.
  - **10q Heavy Stress (`565–1,047 Da`) native T4 FP16 (`35904`, `--strict-no-failsafe`): PASS** — `10/10` valid25, `0` fallbacks, **`0` FP32 fallbacks** (zero NaNs/overflows under native FP16), `peak_vram=4.10 GiB`.
  - **Rule-4 30q (`35895`):** `same_slate_ov25=0.9853` (`max_diff=0.069` on untrained epoch-0 ckpt); `raw_e2e_ov25=0.540` (`np250 .444`, `e180 .568`, `pub .608`) proven to come from Pass-2 seeding (`v10` vs legacy `v8`, 68.8% of top-25 rows; `v33` serve beat `eval_1012` on truth@25 `22/30` vs `20/30`). Hard submit gate: unify ONE slate builder so `raw_e2e_ov25 >= 0.99` on all 3 groups on Arm A `best.pt`.
- **Pre-Arm-A Fixes, Make-Fast & Data ALL LANDED (`.worktrees/v33-joint-e2e @ 292e3618`, 88/88 tests):**
  - `Forward-v10` 2-fold OOF DONE (`foldA` `35705`/`35758`, `foldB` `35811`/`35834`). Persistent `reflib_v2_v10_sketches/` (`4.6 GiB`), `pt80k` (`35636`/`35637`), colleague `context_tokens/{base,80k}` (`1,072/1,072`, C1 copy-rule refreshed `35897–35900`), and `approx_pack128` union negatives (`121/121` guided C3 trace clean) ALL DONE.
  - All 5 pre-Arm-A fixes + 3 make-fast wins committed (`a2b95314`..`292e3618`): `edges_cap` retry (`0/40` overflows), §2.1 channel- & energy-conditioned `h_post`/`cuts`, §2.2 decoupled `p_occ` + truth-only aux BCE, §2.3 per-scan template `dpmz` (`27.0%` of `test.parquet` & `34.7%` of `eval_1012` are multi-precursor), unified adduct-aware `is_query_copy_mask` (C1 templates refreshed `35892`), geometric `RaggedShape` bucketing (kills per-batch `fragment_mlp` Triton recompiles), GPU-native `_match_absent_queries` (`587ms -> 5ms`), and normalized `lp_det` absent discovery (`69ms -> 8ms`).
  - **`35913` (`v33-joint-bf16-smoke-v5`) RUNNING** (200 steps + `hybrid_grad_parity` + serve latency profile) -> registers calibrated Arm A wall-time prediction -> launches **Arm A (`fold1`, `foldA/s1`, 0 unsafe flags) + matched Arm A-frozen (`--freeze-forward`)** + panel eval (`2590276b`, incl. `v13_shared_c3_order`, `C2+C3`, `single/multi_pmz`, C1-no-tpl). Hold `alldata-s1` until Arm A + serve align.
- **Reach-vs-Order Audit (`data/tmp/reach_vs_order_20261211/`):** Members (`C1+C2`) gap to `v13` was oracle-`pmz` artifact (`v32` leads `+.0099` on raw precursors). Masked-C3 `.0200` BCM gap = `68%` order (`+.0137`, `P=.93`) + `32%` reach (`+.0063`, `88/238` legitimate de novo writer truths, `0` leaks, nearest Tan `.33`). Drives post-Arm-A Pillar A (105k test-matched multi-adduct bags + top-k fragment alternatives + `L_exchange` + auxiliary site/edit head) + Pillar B (de novo formula-conditioned writer on 1.55M scans + 6,199 misses).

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
