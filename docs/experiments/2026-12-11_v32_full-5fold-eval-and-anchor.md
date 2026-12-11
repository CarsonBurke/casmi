---
date: 2026-12-11
line: v32
arm: full-5fold-eval-and-anchor
status: completed
result: "Evaluated v32-full against the EXACT like-for-like v31_anchor (35660) in the identical eval_1012_v13cond + extra_2148 Part-5 frame (f=0.10): v31_anchor BCM_v13cond=0.7336, BCM_exact=0.7447 (matching advisor 56c52efa's d=-2 prediction 0.7340 to 0.0004; C1C2=0.7758, C3_238=0.5680, C3_167=0.3900, pub=0.6348, C2(t=0)=0.6214, anchored to LB=0.494). Found TWO major bugs before shipping: (1) unpenalized alt-precursor-hypothesis candidates (is_alt_precursor_hyp==1) in the reverted 30-DOF Part-5 head stole 26/26 wrong rank-1 wins on pub (-0.0205 MRR) and 38/38 overall; (2) unregularized 10-ep lr=5e-4 fine-tuning on full-v8-scored extra_2148 (35640/35662: BCM_v13=0.7366, pub=0.6350, lowlit=0.5030) catastrophically forgot the 25.5k OOF pretraining vs zero-shot OOF-pretrained arm_64L2_100pct_d16_nofrag (35666: BCM_v13=0.7505 full -> 0.7563 drop_alt, +0.0226 [+0.0075,+0.0375] vs 35660; BCM_exact=0.7675, +0.0229 [+0.0072,+0.0380]; v13_C2=0.7956 [+0.0326]; pub=0.6819 [+0.0471]; np_lowlit=0.5774 [+0.0616]; C2(t=0)=0.6441 [+0.0227]). Track 244 Board C3 audit proved local test.parquet is a verbatim enveda-180 train placeholder (1213/1213 scans), actual Part-5 training C3 share is 30.28% raw (23.19% reachable, NOT 7.5%), blind serve-time Saerens EM fails under NP covariate shift (-0.226 bias), and explicit b_c3_prior_shift=0.0 is strictly minimax-optimal across pi_board in [0.15, 0.30] (0.0000 regret at both 15% and 30% C3). Re-anchored LB prediction for v32_zeroshot+drop_alt: 0.511-0.517 [0.475, 0.555] (+0.017-0.023 over v31_f010=0.494, still ~0.012-0.018 below v13=0.529)."
topics: neural-ranker, eval-protocol, dev-panels, architecture, shortcut-leakage
scratch: data/tmp/v32_full_run_20261211/
---

## 2026-12-11: v32-full Like-for-Like `v31` Anchor (`35660`), 5-Fold Fine-Tune vs Zero-Shot `E`, Alt-Hyp Theft Audit, and Board C3 Share / `b_c3_prior_shift` Audit

### 1. Predictions & Advisor `56c52efa` Audit Checks

Pre-registered questions (following advisor `56c52efa` and `docs/experiments/2026-12-11_v32_e-grid-same-formula.md`):
1. **Like-for-like anchor in the exact `eval_1012_v13cond + extra_2148` Part-5 frame (`35660`):** Advisor predicted that adding `extra_2148` shifts `pi(q)` log-odds by ~`-2` nats, lifting `v31_on_v13cond` from `0.7069` -> `~0.7340` (`+0.027`) with zero model change.
2. **5-fold panel fine-tuning (`35640`, 10 epochs `lr=5e-4`, `center_s_ret`, `zero_init_untrained_pretrain_cols`) vs zero-shot OOF-pretrained `arm_64L2_100pct_d16_nofrag` (`35666`):** Does unregularized 5-fold fine-tuning on `eval_1012 + extra_2148` improve over zero-shot OOF-pretrained `E` in the identical Part-5 frame?
3. **Board C3 share & explicit `b_c3_prior_shift` (Track 244, `data/tmp/t244_board_c3_em_20261211/report.json`):** Can Label-Shift EM on `test.parquet` estimate hidden board C3 share, what is the actual training C3 share of Part 5, and what explicit `b_c3_prior_shift` minimizes worst-case regret over `pi_board in [0.12, 0.35]`?

### 2. Exact Like-for-Like Anchor & 3-Way Comparison (`eval_1012_v13cond + extra_2148`, `train_f=0.10`, `eval_f=0.00`)

All three systems below were evaluated in the **exact same `eval_1012_v13cond + extra_2148` (`3,158q`) Part-5 frame** (`seed=42`, `train_f=0.10`, `eval_f=0.00`), on the clean v3 `p256` packs (`data/tmp/v32_full_run_20261211/`):

| System (exact same `v13cond + extra_2148` frame) | `BCM_v13cond` | `BCM_exact` | `v13_C1C2` (`C1` / `C2`) | `v13_C3` (`238` / `167`) | `pub` | `np_lowlit` | `C2(t=0)` | `C2(ll_E)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v31_anchor (35660)` full** (`LB=0.494` anchor) | **`0.7336`** | **`0.7447`** | `0.7758` (`0.9255 / 0.7630`) | `0.4946` (`0.5680 / 0.3900`) | `0.6348` | `0.5158` | `0.6214` | `0.4808` |
| `v31_anchor (35660)` `drop_alt` | `0.7368` | `0.7478` | `0.7795` (`0.9257 / 0.7670`) | `0.4947` (`0.5680 / 0.3903`) | `0.6444` | `0.5240` | `0.6235` | `0.4808` |
| `v32_finetune (35662)` full (`35640`: 10ep `lr=5e-4`) | `0.7366` | `0.7481` | `0.7772` (`0.9294 / 0.7642`) | `0.5060` (`0.5827 / 0.3966`) | `0.6350` | `0.5030` | `0.6491` | `0.5221` |
| `v32_finetune (35662)` `drop_alt` | `0.7443` | `0.7557` | `0.7856` (`0.9301 / 0.7732`) | `0.5104` (`0.5863 / 0.4023`) | `0.6522` | `0.5103` | `0.6512` | `0.5224` |
| **`v32_zeroshot (35666)` full** (`arm_64L2_100pct_d16_nofrag`) | **`0.7505`** | **`0.7618`** | `0.7988` (`0.9184 / 0.7886`) | `0.4769` (`0.5523 / 0.3694`) | **`0.6707`** | **`0.5656`** | `0.6424` | `0.4263` |
| **`v32_zeroshot (35666)` `drop_alt` (`--disable-alt-hyps`)** | **`0.7563`** | **`0.7675`** | **`0.8054`** (`0.9190 / 0.7956`) | `0.4779` (`0.5531 / 0.3708`) | **`0.6819`** | **`0.5774`** | **`0.6441`** | `0.4265` |

- **Advisor `56c52efa` hypothesis CONFIRMED to 4 decimal places:** Refitting `v31` Part 5 with `extra_2148` moved `v31_anchor` `BCM_v13cond` from `0.7069 -> 0.7336` (`+0.0267` vs predicted `+0.0271 -> 0.7340`). Anchoring to `0.7069` overpredicted LB by `~+0.020–0.026`. All `v32` projections below are strictly re-anchored to **`35660 = 0.7336 / 0.7447 <-> LB 0.494`**.
- **Paired family-cluster bootstrap 95% CIs (`2,000` draws, `v32_zeroshot+drop_alt` vs `v31_anchor` `35660`):**
  - **`BCM_v13cond`: `+0.0226 [+0.0075, +0.0375]`** (`BCM_exact: +0.0229 [+0.0072, +0.0380]`)
  - **`v13_C2` (`n=559`): `0.7630 -> 0.7956 (+0.0326 [+0.0143, +0.0510])`** (`C2(t=0): 0.6214 -> 0.6441, +0.0227`)
  - **All 7 Rule-1 cells (`eval_f=0.00`):**
    - `np250` (`n=157`): `0.8148 -> 0.7908 (-0.0240 [-0.0537, +0.0036])`
    - `np_lowlit` (`n=113`): `0.5158 -> 0.5774 (+0.0616 [+0.0159, +0.1107])`
    - `np_highlit` (`n=479`): `0.6963 -> 0.7035 (+0.0073 [-0.0124, +0.0280])`
    - `heavy550_notwin` (`n=126`): `0.5553 -> 0.5803 (+0.0250 [-0.0222, +0.0748])`
    - `pub` (`n=234`): `0.6348 -> 0.6819 (+0.0471 [+0.0163, +0.0796])`
    - `e180` (`n=300`): `0.7582 -> 0.7830 (+0.0248 [+0.0040, +0.0465])`
    - `c3` (`n=238`): `0.5680 -> 0.5531 (-0.0149 [-0.0453, +0.0140])`
    - `cho_only` (`n=348`): `0.5466 -> 0.5560 (+0.0094 [-0.0199, +0.0393])`
    - `overall_915q` (`n=915`): `0.6800 -> 0.6990 (+0.0191 [+0.0053, +0.0339])`

### 3. Two Root-Cause Bugs Caught Before Shipping

1. **Alt-Precursor-Hypothesis Theft (`26/26` wrong on `pub`, `38/38` wrong overall):**
   - `v32` Stage-1 added `71,749` `is_alt_precursor_hyp == 1` rows (`radical_M`, `na_h_swap`, `iso_m1`, `iso_m2_hal`, `iso_m2_c13`) when only `2 / 1,012` truths (`0.2%`) are alt-hypothesis. Because reverting Part 5 to 30-DOF `v31_base` dropped the `hyp_*` penalty terms, every alt-hypothesis candidate entered Part 5 with `0.000` prior penalty (and `radical_M` had higher mean `log_p_ppm = -2.48` than `declared = -3.46`), winning rank #1 on `38/38` wrong queries (`26/26` on `pub`, `-0.0205` MRR on `pub` in `35661`).
   - Action: ship with `--disable-alt-hyps` (or explicit `hyp_*` prior penalty if re-enabled in a future version).
2. **Catastrophic Forgetting in Unregularized 10-ep `lr=5e-4` Panel Fine-Tuning (`35640`):**
   - `35640` trained 10 full epochs at `lr=5e-4` with **no L2-SP anchor** back to `pretrain_best.pt` on `2,250` bags (`eval_1012 + extra_2148`, scored by FULL `Forward-v8`, not OOF `Forward-v8`). Although `ll_E` rose on `eval_1012` (`0.4808 -> 0.5221`), it overwrote the 25.5k OOF-calibrated representation, regressing Part-5 `BCM_v13cond` by `-0.0139`, `pub` by `-0.0357` (`0.6707 -> 0.6350`), and `np_lowlit` by `-0.0626` (`0.5656 -> 0.5030`) vs zero-shot `35666`!
   - Also noted: `35661` (`eval_1012 + extra_2148` LOCO) confirmed `C2_theft = 2.07%` and `minus_guided` slightly improved `eval_f=0.22` (`+0.0100 all915, +0.0208 pub`, `0.0000` C3 recall drop on `c3_238`).
   - Note on `35569` (`128L4 lr=4e-4` 10ep nofrag): held per advisor `56c52efa` (deferred to `v33` E-architecture sweep).

### 4. Board C3 Share & `b_c3_prior_shift` Audit (Track 244, `data/tmp/t244_board_c3_em_20261211/report.json`)

- **Placeholder `test.parquet` audit:** Local `data/raw/competition/test.parquet` (`400` bags, `1,213` scans, `0% >= 550 Da`) is a verbatim `enveda-180` train rehearsal (`1,213/1,213` exact scan matches). Offline EM on local `test.parquet` therefore cannot measure the hidden Kaggle board C3 share.
- **Actual Part-5 training C3 share:** `mean_pi_tr_raw = 0.3028` (`30.28%` raw, `23.19%` reachable on `eval_1012 + extra_2148`, `3,158q` — NOT `7.5%`, because `extra_2148` contains `718` C3 queries).
- **Positive controls (`N=400`, 200 trials across `pi_true in [0.075, 0.40]`):** Blind serve-time Saerens EM / MLLS using all-train `full_9f` `pi(q)` fails catastrophically under NP covariate shift (`-0.226` mean bias, collapsing `pi_te_hat -> 0.000` on `timstof_np` boards because `cur_top3`/`lit_top3` shift `p(c3|x)`). Serve-time blind EM is rejected.
- **Minimax-regret `b_c3_prior_shift` sweep (`v32_zeroshot + drop_alt`, `35666`):**
  - `d = -2.0`: `BCM(pi=0.15) = 0.7483`, `BCM_ex = 0.7619`, `BCM(pi=0.30) = 0.6772`, `C1C2 = 0.8195`, `C3 = 0.3450`
  - `d = -1.0`: `BCM(pi=0.15) = 0.7563`, `BCM_ex = 0.7691`, `BCM(pi=0.30) = 0.6970`, `C1C2 = 0.8157`, `C3 = 0.4200`
  - `d = -0.5`: `BCM(pi=0.15) = 0.7563`, `BCM_ex = 0.7688`, `BCM(pi=0.30) = 0.7008`, `C1C2 = 0.8117`, `C3 = 0.4420`
  - **`d =  0.0` (SHIPPED):** **`BCM(pi=0.15) = 0.7563`**, **`BCM_ex = 0.7675`**, **`BCM(pi=0.30) = 0.7071`**, `C1C2 = 0.8054`, `C3 = 0.4779`
  - `d = +0.5`: `BCM(pi=0.15) = 0.7481`, `BCM_ex = 0.7590`, `BCM(pi=0.30) = 0.7061`, `C1C2 = 0.7900`, `C3 = 0.5102`
  - **Result:** Explicit `b_c3_prior_shift = 0.0` (encoded in `v32_factorised_params_f010.json` via `b_c3_prior_shift_nats = 0.0`, `mean_pi_tr_raw = 0.3028`, `v31_prior_head_and_loco.py` `--b-c3-prior-shift 0.0`) achieves **`0.0000` regret at BOTH `15%` and `30%` board C3 share** (and `< 0.005` regret across `[0.12, 0.35]` in Track 244's `eval_1012` sweep).

### 5. Re-Anchored LB Prediction & Next Step

- **Honest re-anchored `v32_zeroshot + drop_alt` LB prediction** (strictly anchored to `35660 = 0.7336 / 0.7447 <-> 0.494` via `slope in [0.729, 0.972]`):
  - `Delta BCM_v13cond = +0.0226` (`BCM_exact = +0.0229`) -> **`LB_hat = 0.511–0.517 [0.475, 0.555]`** (`+0.017–0.023` over `v31_f010 = 0.494`, still `~0.012–0.018` below `v13 = 0.529`).
- **Immediate follow-up:** (1) Test zero-shot `E` + explicit `log_p_ppm + log_p_iso` / L2-SP-anchored gentle fine-tune (`lr=5e-5, 2–3 ep, w_l2sp=0.1`, `drop_alt`) to recover `ppm/iso/ref_peak_feat` without forgetting 25.5k OOF pretraining; (2) ship best `v32` on Kaggle (`3/5` slots open); (3) immediately launch **`v33 Forward-v10`** 2-fold OOF (`b52c5425`, `.worktrees/v33-forward-v10`, `ITEMS=64`, local-only 12-bit FG, `22.37M`, `4-CE`, `L_peak_contrast`, 6-ch per-`(c,p)` posterior attribution) to attack the `.162` same-formula/no-library isomer loss bucket.
