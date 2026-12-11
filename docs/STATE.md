# STATE: the only working memory (advisor and lead)

Read this file on every resume, and nothing else by default. **Rewrite it in place, never append. Keep it under 80 lines.**
- When a queue item is done, delete it. Its trace is the commit.
- When a correction recurs, it becomes a Rule below. Cite the rule's number; don't re-explain it.
- Everything else (records, ideas, the long docs, transcripts, the advisor log) is a cold archive: search it with `casmi.records find`, never read it wholesale.
- Detail for queue items: docs/v13_vs_v30_detail_diff.md (§ numbers below).

## Baseline & Primary Gate (committed `be0c9536`, `19dc4cd5b`, `3a2dacc4a`)
- **Board:** v13 .529 (top ~.578, pubnb .531), v8 .526, v7-fix .518, v15.9 .495, **v31_f010 (`59690969`) .494** (`+0.088` vs v30, `+0.063` vs v28, `-0.035` vs v13), **v31_f035 (`59690972`) .488** (keep `f=0.10`), v28 .431, v30 .406. Quota `2026-12-11 UTC`: **3/5 left**.
- **Pre-registered ZERO-FIT primary gate (`E` grid + Part 6 LOCO):**
  - **`BoardClassMix_v13cond = 0.85 * MRR(v13_C1 ∪ v13_C2) + 0.15 * MRR(v13_C3 | v13_cond)`** (`eval_f=0.00`) + **`BoardClassMix_exact = 0.85 * C1C2 + 0.15 * C3_238`**: **10/10** on `6_clean` (`rho=1.000`, `LOO RMSE=.0186`).
  - **EXACT like-for-like anchor (`v31_anchor`, `mlq 35660`, `eval_1012_v13cond + extra_2148`, `f=0.10`):** **`BCM_v13cond = 0.7336`**, **`BCM_exact = 0.7447`** (`C1C2 .7758` [`C1 .9255 / C2 .7630`], `C3 .4946` [`C3_238 .5680 / C3_167 .3900`], `pub .6348`, `lowlit .5158`, `C2(t=0) .6214`) -> **strictly anchored to `LB = 0.494`**.
  - **Mandatory pure-physics guardrail:** `v13_C2(zp)` / `C2(t=0)` (`score - log_pi`). All 7 Rule-1 cells reported with paired family-cluster bootstrap CIs.
- **Optimum:** `score(key) = logsumexp_{distinct s in key} [log L_E(bag|s) + log pi(s|q) + detached pi(q)]`, where `E` is ONE prior-free per-peak evidence network reading physics + query-retrieved spectral-library template alignments and `pi` is a low-DOF monotone prior head.

## Active: Ship `v32_zeroshot` -> Build `v33` (`Forward-v10` + AF3 Template-Aligned `E-v33` on 80k)
- **`v32_zeroshot + --disable-alt-hyps` LOCKED FOR SUBMIT (`docs/experiments/2026-12-11_v32_c2-decomp-and-c3-arbitration.md`, `mlq 35704`):**
  - Exact `E1_IDXS`-OFF Part-5 refit + `--drop-alt-hyps` + canonical `metric_key(smiles)` (`arm1_mkey`, matching Kaggle serve B6; `b_c3_prior_shift = 0.0`, zero regret at 15% and 30% C3): **`BCM_v13cond = 0.7590 (+0.0254 [+0.0089,+0.0405] vs 35660)`**, **`BCM_exact = 0.7703 (+0.0256 [+0.0100,+0.0397])`**, **`v13_C2 = 0.7992 (+0.0362)`** (`C2 theft 5.2% = -0.0133`, `DB-only 0.8125`), **`pub = 0.6801 (+0.0453 [+0.0129,+0.0790])`**, **`np_lowlit = 0.5779 (+0.0622)`**, **`e180 = 0.7869 (+0.0287)`**, `C3_238 = 0.5484`.
  - **16 missing `v13_C2` formulas audited (`0` timsTOF DB gaps):** `13/16` are W1 `candidates.py:60-73` `eval_masses` oracle-`pmz` asymmetry on `pub` (`8` raw `pmz` 21–373 ppm + `5` adduct/Br-isotope/in-source-loss), `2/16` are permanent `[M]+` cations (`v13=v32=0`), `1/16` (`w1:68239`) is ALREADY `#1` under raw `ik14=NHXQADGIHQRKNO -> metric_key(smiles)=HASMFBAQDWMFGW`. Vs precursor-matched `v13_nowrites`, `arm1_mkey` reaches exact `C2` parity (`-0.0016`, `+0.0117` DB-only), beats `pub` (`+0.0078`), beats `C3_238` (`+0.0991 [+0.0076,+0.1873]`), and leads `BCM_exact` (`+0.0149`).
  - **Re-anchored LB prediction:** **`0.513–0.519 [0.503, 0.529]`** (`+0.019–0.025` vs `v31_f010 = 0.494`). Stage (`e_ensemble.pt` with `zero_init_untrained_pretrain_cols` + `s_ret_recenter_to=4.76`), pass Gate 2 (`Serve==Eval >= 0.99`), submit (`3/5` slots open).
- **RUNNING ON GPU (`35705..35708`, `.worktrees/v33-forward-v10` `a49dce2e`):** **Clean `v33 Forward-v10` 2-fold OOF** on `forward_v6_libopen2_epoch_v3_clean_b4` (`1,547,387` clean scans, `0` contradictory duplicates, `ITEMS=64`, local-only 36-dim FG, `22.5M`, `4-CE` stepped MLP, `L_peak_contrast`, `edge_mult=2.5`, per-energy pooled checkpointing + `--checkpoint-cascade`, `~5.0 GPU-h`).
- **RUNNING ON CPU IN PARALLEL:**
  1. **Track 245 (subagent `94b4cab6`):** Conservative CPU probe of AF3 **Fragment-Level Peak-Shift Template Alignment** (posterior-weighted `Forward-v8` fragment sketches + `reflib_v2` `eval_exclusions`, neutral `dpmz` + offset set, ALL ~850 same-formula pairs, permuted-template control, asymmetric gate keeping learned `(c,p) <-> template` cross-attention alive for `E-v33`).
  2. **Priority-1 CPU `pt80k` (`35632..35637`):** `80k` real family-disjoint owner Stage-1 slates + `reflib_v2` C1 features (`data/tmp/pretrain_slates_80k_20261211/`) -> ready for `Forward-v10` OOF scoring + `E-v33` listwise full-union (DB+C3) training with per-step cosine + warmup + separated WD + EMA (+ NorMuon).

## Settled (reopen only with new evidence)
- **Panel fine-tuning on full-`v8` `extra_2148` (`35640` 10ep & `35671->35678` 3ep masked L2-SP):** Both regressed vs zero-shot (`-0.0139` and `-0.0162 BCM`, `-0.020..-0.036 pub`). Ship zero-shot OOF `E` for `v32`.
- **Linear Part-5 C3-arbitration add-ons (`c3_excess_*`, `sf_db_*`, `drop_guided`, `35704`):** Strictly falsified (`-0.0059 [-0.0115,-0.0015] BCM`, loses across entire `d_c3` Pareto curve). Remaining `-0.0133` C3 theft is zero-shot `E`'s `1.51x` off-dist `delta_E` bias (drops to `1.02x` with C3 negatives in training -> fixed in `E-v33`).
- **Alt-precursor-hypothesis candidates without `hyp_*` penalties:** `38/38` false-positive rank-1 thefts (`-0.0205 pub`). Disabled (`--disable-alt-hyps`).
- **Track 240 standalone `v33-(a)/(b1)` hand-crafted scalars:** NO-GO; positive leak-free signals moved into `Forward-v10`; learned template cross-attention lives in `E-v33`.
- **`DecoySubtractedFragHead` (Top-7):** Dropped from `v32` (`35%` peak coverage); provenance UNTESTED at adequate coverage.
- **KILL `E + Motif` (`T216` FAIL `.8155`); REVERT `A1/A4/A5/B8` (`T225` 0/5 FAIL); KILL blind serve-time Saerens EM (`T244` `-0.226` bias); KILL `Forward-v9`, `IonizeBayesNet`, `QueryNet v1`.**

## Rules (each one was a repeated correction)
1. Every result reports paired family-cluster bootstrap CIs on **all** of np250, np_lowlit, np_highlit, heavy550, pub, e180 and c3, never a chosen subset.
2. Register the prediction before the result.
3. Channel inputs are OOF at the model's fold; the in-sample/OOS margin ratio must be ≤ 1.2.
4. Serve == eval: top-25 overlap ≥ .99 on every slice.
5. A new feature must pass an AUC check (truth vs decoy, seeds masked vs unmasked) + permuted/same-precursor swap AUROC ≤ .52 before use.
6. Judge against v13 per cell (`BoardClassMix_v13cond` + `v13_C2(zp)` primary). H1/H2 never decide.
7. No final-selection talk, no LB hacks, no fusion with public notebooks.
8. No marginal-first sequencing: build the full version, then ablate. A ~.007 gain is not news.
