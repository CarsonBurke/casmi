# STATE: the only working memory (advisor and lead)

Read this file on every resume, and nothing else by default. **Rewrite it in place, never append. Keep it under 80 lines.**
- When a queue item is done, delete it. Its trace is the commit.
- When a correction recurs, it becomes a Rule below. Cite the rule's number; don't re-explain it.
- Everything else (records, ideas, the long docs, transcripts, the advisor log) is a cold archive: search it with `casmi.records find`, never read it wholesale.
- Detail for queue items: docs/v13_vs_v30_detail_diff.md (§ numbers below).

## Baseline & Primary Gate (committed `be0c9536`, `19dc4cd5b`)
- **Board:** v13 .529 (top ~.578, pubnb .531), v8 .526, v7-fix .518, v15.9 .495, **v31_f010 (`59690969`) .494** (`+0.088` vs v30, `+0.063` vs v28, `-0.035` vs v13), **v31_f035 (`59690972`) .488** (keep `f=0.10`), v28 .431, v30 .406. Quota `2026-12-11 UTC`: **3/5 left**.
- **Pre-registered ZERO-FIT primary gate (`E` grid + Part 6 LOCO):**
  - **`BoardClassMix_v13cond = 0.85 * MRR(v13_C1 ∪ v13_C2) + 0.15 * MRR(v13_C3 | v13_cond)`** (`eval_f=0.00`) + **`BoardClassMix_exact = 0.85 * C1C2 + 0.15 * C3_238`**: **10/10** on `6_clean` (`rho=1.000`, `LOO RMSE=.0186`).
  - **EXACT like-for-like anchor in the `eval_1012_v13cond + extra_2148` Part-5 frame (`v31_anchor`, `mlq 35660`, `f=0.10`):** **`BCM_v13cond = 0.7336`**, **`BCM_exact = 0.7447`** (`C1C2 .7758` [`C1 .9255 / C2 .7630`], `C3 .4946` [`C3_238 .5680 / C3_167 .3900`], `pub .6348`, `lowlit .5158`, `C2(t=0) .6214`) -> **strictly anchored to `LB = 0.494`**. (Matches advisor `56c52efa`'s `d=-2` prediction `.7340` to `0.0004`; supersedes stale `.7069` zero-extra anchor.)
  - **Mandatory pure-physics guardrail:** `v13_C2(zp)` / `C2(t=0)` (`score - log_pi`). All 7 Rule-1 cells reported with paired family-cluster bootstrap CIs.
- **Optimum:** `score(key) = logsumexp_{distinct s in key} [log L_E(bag|s) + log pi(s|q) + detached pi(q)]`, where `E` is ONE prior-free per-peak evidence network reading all physics channels and `pi` is a separate low-DOF monotone prior head.

## Build: v32 (Zero-Shot OOF `E` + `--disable-alt-hyps` + Reflib v2) -> v33 (`Forward-v10`)
- **Re-anchored `v32` LB prediction (`docs/experiments/2026-12-11_v32_full-5fold-eval-and-anchor.md`, anchored to `35660 = .7336 / .494`):**
  - **`v32_zeroshot + drop_alt` (`35666`, `arm_64L2_100pct_d16_nofrag`):** **`BCM_v13cond = 0.7563 (+0.0226 [+0.0075,+0.0375])`**, **`BCM_exact = 0.7675 (+0.0229 [+0.0072,+0.0380])`**, `C1C2 = 0.8054` (`C2 = 0.7956 [+0.0326]`), `pub = 0.6819 (+0.0471)`, `np_lowlit = 0.5774 (+0.0616)`, `e180 = 0.7830 (+0.0248)`, `C2(t=0) = 0.6441 (+0.0227)` -> **re-anchored `LB = 0.511–0.517 [0.475, 0.555]`** (`+0.017–0.023` over `v31_f010 = 0.494`; still `~0.012–0.018` below `v13 = 0.529`).
- **Two Critical Bugs Caught Before Shipping (`35661/35662/35666`):**
  1. **Alt-precursor-hypothesis theft (`26/26` wrong `pub`, `38/38` wrong overall):** Reverted 30-DOF Part-5 omits `hyp_*` penalties, so `71.7k` `is_alt_precursor_hyp` rows stole `-0.0205` MRR on `pub` (`-0.0071` overall) for `2/1012` truths. **Fix:** `--disable-alt-hyps` (`+0.0058–0.0077 BCM`).
  2. **Unregularized 10-ep `lr=5e-4` fine-tune (`35640/35662`) forgot 25.5k OOF pretraining:** Regressed `-0.0139 BCM`, `-0.0357 pub`, `-0.0626 np_lowlit` vs zero-shot `35666` (`0.7366` vs `0.7505`) because `extra_2148` is scored by full `v8` and `35640` had no L2-SP anchor. **Fix:** ship zero-shot `E` (+ optional `log_p_ppm`/`log_p_iso` in Part 5 or L2-SP-anchored gentle fine-tune if strictly `> 0.7563`!).
- **Board C3 Share & `b_c3_prior_shift` Audit (Track 244, `t244_board_c3_em_20261211/report.json`):**
  - Local `test.parquet` is a verbatim `enveda-180` train placeholder (`1,213/1,213` scans, `0% >= 550 Da`) -> offline EM cannot read hidden board C3 share.
  - Part-5 actual training C3 share is **`30.28%` raw (`23.19%` reachable)** on `eval_1012 + extra_2148` (NOT `7.5%`). Blind serve-time Saerens EM on `full_9f` fails under NP covariate shift (`-0.226` bias).
  - Explicit **`b_c3_prior_shift = 0.0`** (`v32_factorised_params_f010.json`, `--b-c3-prior-shift 0.0`, `v31_prior_head_and_loco.py`) is **minimax-optimal (`0.0000` regret at BOTH `15%` and `30%` board C3 share**: `BCM_15 = 0.7563`, `BCM_30 = 0.7071`)**.
- **In Flight & Ready to Launch:**
  1. **Quick `v32` check & Kaggle submit (`3/5` slots open):** Test zero-shot `E` + `log_p_ppm`/`log_p_iso` / L2-SP-anchored gentle fine-tune (`drop_alt`), stage winning `v32` (with `07d85d35` `isorefine_serve` closure + `30-DOF` + `max_candidates=608` fixes), pass Gate 2 (`Serve==Eval >= 0.99`), and submit on Kaggle.
  2. **IMMEDIATELY LAUNCH `v33 Forward-v10` 2-fold OOF (`b52c5425` in `.worktrees/v33-forward-v10`):** `ITEMS=64` (22 NL/rearrangement lanes, `(C,H,N,O)` formula-gated), local-only 12-bit FG reactivity (colleague `764316ae`: `68.7%` of `.162` isomer losses are positional isomers!), `22.37M`, `4-CE`, `L_peak_contrast` (no `L_swapguard`, keep `0.85–0.99` regioisomers), 6-ch per-`(c,p)` posterior attribution. All unit/Triton tests passed; `launch_v10_oof2fold.sh` ready (`~5.0 GPU-h`).
  3. **Background Priority 1 CPU (`35627..35637`):** `80k` real family-disjoint owner Stage-1 slates + `reflib_v2` C1 features (`data/tmp/pretrain_slates_80k_20261211/`) ready for `Forward-v10` OOF scoring -> **`E-v33`**.

## Settled (reopen only with new evidence)
- **Unregularized 10-ep `lr=5e-4` panel fine-tuning on full-`v8` `extra_2148` (`35640`):** Forgot 25.5k OOF pretraining (`-0.0139 BCM / -0.0357 pub / -0.0626 lowlit` vs zero-shot `35666`). Any panel fine-tune MUST preserve OOF calibration (L2-SP anchor or frozen-E adapter) and beat `0.7563 BCM` / `0.6819 pub`.
- **Alt-precursor-hypothesis candidates without `hyp_*` penalties:** `38/38` false-positive rank-1 thefts (`26/26` on `pub`, `-0.0205` MRR). Disabled (`--disable-alt-hyps`).
- **`35569` (`128L4 lr=4e-4` 10ep nofrag):** Held per advisor `56c52efa`; deferred to `v33`.
- **Track 240 CPU Residual-AUC (`t240_v33_residual_auc_20261211/report.json`):** NO-GO on standalone `v33-(b1)` WL-SpecDelta (`.4536`, manifold leak `.5902`) & `v33-(a)` 6-ch hand-crafted cleavage. Positive leak-free signals (`h2o_loss_norm .579`, `nl_cons_comp_cent .566`) moved into `Forward-v10`.
- **`DecoySubtractedFragHead` (Top-7):** Dropped from `v32` (`35%` peak coverage); provenance UNTESTED at adequate coverage.
- **KILL `E + Motif` (`T216` Rule 5 FAIL `.8155`); REVERT `A1/A4/A5/B8` (`T225` 0/5 FAIL); KILL blind serve-time Saerens EM on `full_9f` (`T244` `-0.226` bias); KILL `Forward-v9`, `IonizeBayesNet`, `QueryNet v1`.**

## Rules (each one was a repeated correction)
1. Every result reports paired family-cluster bootstrap CIs on **all** of np250, np_lowlit, np_highlit, heavy550, pub, e180 and c3, never a chosen subset.
2. Register the prediction before the result.
3. Channel inputs are OOF at the model's fold; the in-sample/OOS margin ratio must be ≤ 1.2.
4. Serve == eval: top-25 overlap ≥ .99 on every slice.
5. A new feature must pass an AUC check (truth vs decoy, seeds masked vs unmasked) + permuted/same-precursor swap AUROC ≤ .52 before use.
6. Judge against v13 per cell (`BoardClassMix_v13cond` + `v13_C2(zp)` primary). H1/H2 never decide.
7. No final-selection talk, no LB hacks, no fusion with public notebooks.
8. No marginal-first sequencing: build the full version, then ablate. A ~.007 gain is not news.
