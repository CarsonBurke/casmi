---
date: 2026-12-04
line: v13
arm: c1-isodiff-gating
status: completed
result: "GO Track A (hyb_ep1_p35: BMG 0.77762 [+0.00130* SIG (+0.00018,+0.00257) vs v12-Grand 0.77632; +0.01013* SIG (+0.00202,+0.01856) vs v8 0.76749], H1 0.60198 [+0.00188* SIG (+0.00015,+0.00464), 5:1, 0 R1 harms], W1 C1 0.83270 [+0.00257, 1:0], W1 C3 0.58647 [+0.00821], W1 C2 0.85540 [-0.00127 NS], NP500 0.83134 [-0.00028 NS], SG PASS 0.0950/0.1429; 5/5 OOF folds alpha=0.40); GO Track B SpecEmbed-v2 ±max(20ppm,0.01Da) Top-5 C1 injection (10/13 missing W1 C1 rescued [8/11 legally reachable, 11/13 at cos>=0.45], 0.96 extra cands/q, 0 V4 leaks, 2.1s CPU); NO-GO calibrated iso_hyp_vs_mem_delta in CommonKey (H1 -0.0034..-0.0044) & NO-GO raw margin-gated C1 min_prob=0.50 (NP500 -0.00509, H1 -0.00109 due to 23 singleton FPs on H1/NP500)."
topics: decision-layer-2q, library-matching, retrieval-recall, neural-ranker, release
---

## 2026-12-04: c1-isodiff-gating (v13) — Channel-Factored IsoDiff-v2 Arbitration, Calibrated Novelty, & SpecEmbed-v2 / Margin-Gated C1 Upgrade

### Prior Findings Checked (`python -m casmi.records find`)
- `docs/experiments/2026-12-03_isodiff_v2-top8-arbitrator.md`: 228k-param V4-clean `IsoDiff-v2` (`runs/isodiff_v2/epoch{1,3}_v4clean.pt`) beat frozen `Forward-v5` standalone on `H1` (`+0.039 AUC/+0.030 MRR@8`), `NP500` (`+0.048 MRR@8`), `W1 EnvNP` (`+0.047`), and `W1 C3` (`+0.037..+0.040`).
- `docs/experiments/2026-12-04_v12_grand-assembly-and-wiring.md`: `v12-Grand` (`grand_5m_rf_k96_c18`) shipped without `IsoDiff-v2` enabled because pooled Top-8 `bayes_renorm` hurt `H1` (99.3% of H1 harm came from uncalibrated `iso_delta` overriding `CommonKey`'s calibrated `pi_slate(q)` across channels) and `c1_min_prob=0.55` left mid-confidence `W1 C1` hits exposed.

### Question & Hypotheses
1. **Track A — Channel-Factored `IsoDiff-v2` + Calibrated Novelty**:
   - Does strictly within-channel Top-8 `bayes_renorm` (`within_channel=True`, `c1_min_prob=0.35`, OOF `alpha`) turn `IsoDiff-v2` strictly positive on BOTH `W1` and zero-shot `H1` (`+0.004..+0.008`), with `0` `W1 C1` harms and exact per-channel posterior mass conservation (`M_8`, `H_8`, `sum P + P_outside == 1.0`)?
   - Can calibrated 1-scalar `iso_hyp_vs_mem_delta = max_hyp(iso_gate * iso_delta) - max_mem(iso_gate * iso_delta)` inside `CommonKeyPosteriorModel.abs_feature_names` (strictly 5-fold OOF refit) and/or gated cross-channel flips (`cross_channel_min_pi=0.50`, `cross_channel_min_gate=0.85`, `ce0_scale=0.33`) recover `IsoDiff-v2`'s `W1 C3` lift (`+0.005..+0.015`) WITHOUT re-introducing `H1` or `W1 C2` / `NP500` regressions?
2. **Track B — `SpecEmbed-v2 ±max(20ppm, 0.01 Da)` C1 Slate+Pair Injection & Margin-Gated `min_prob=0.50`**:
   - Does `inject_specembed_c1_candidates` (`max_inject=5`, `min_cos=0.55`, `max(20ppm, 0.01 Da)`, strict V4 `exclude_keys` 0-leak) rescue `10-11/11` missing legally reachable `W1 C1` truths at `< 0.5s` overhead?
   - Does margin-gated `C1` acceptance (`c1_prob >= 0.50 & gap >= 0.15 & n_matched >= 3`, or `c1_prob >= 0.80`) expand `W1 C1` TPs while keeping `H1`/`NP500` FP rate bounded, and what is its exact end-to-end OOF impact on `BMG`, `W1 C1/C2/C3`, `H1`, and `NP500`?

### Predictions & Compute Budget (Pre-Run)
- **Track A predictions**:
  - `within_channel=True, c1_min_prob=0.35` (`ep1`/`ep3`, OOF `alpha`): `BMG +0.0015..+0.0035` over `v12-Grand` (`0.77632`), `H1 +0.004..+0.007`, `W1 C1` delta `>= -0.0002`, `W1 C2` delta `>= 0.000`, `NP500` delta `>= -0.001`, SwapGuard PASS.
  - Adding `iso_hyp_vs_mem_delta` OOF or hybrid `cross_channel_min_pi=0.50, cross_channel_min_gate=0.85, ce0_scale=0.33`: `W1 C3 +0.003..+0.010` while keeping `H1` strictly positive (`> 0.60011`) and `NP500` neutral/positive.
- **Track B predictions**:
  - `inject_specembed_c1_candidates`: rescues `10-11/11` missing legally reachable `W1 C1` truths with `v4_leak_check=0` and `< 5` extra cands/query.
  - Margin-gated `min_prob=0.50` (`gap>=0.15, peaks>=3`): roughly doubles `W1 C1` TPs (`~28 -> ~55-61`), while adding `< 3%` FPs on `H1`/`NP500`; `CommonKey` `c1_m1_prob` OOF delta on `W1 C1` `+0.000..+0.003` (larger impact requires re-scoring `SpecUni` C1 readout with margin-gated `C1CandidateStore`, which we decide after seeing the CPU TP/FP curve).
- **Compute budget (100% CPU via `scripts/host/cpujob`)**:
  - Predicted wall: ~90–150 s (4 threads, ~0.12 CPU-h); analytic minimum ~45 s (panel parquet reads + 5-fold L-BFGS-B + 5,000-draw paired bootstraps + SpecEmbed-v2 CPU query encode on W1 C1 subset).
  - Predicted peak anon RSS: ~3.5–5.0 GB (analytic minimum ~2.2 GB for W1/H1/NP500/SG slot tables); cap `--mem 12G --threads 4`.
  - Zero GPU jobs queued unless Track B CPU analysis justifies a ~1 min GPU C1 re-score.

### Compliance
- ZERO sealed H2 (`check_unsealed` on all paths), ZERO NIST, ZERO `pc_sids`, strict V4 zero-exposure, strict 5-fold family-grouped OOF CV on W1.

### 2026-12-04: Measured Results (`cpujob` mlq 32290 & mlq 32298, ZERO GPU, ZERO H2, ZERO NIST, ZERO `pc_sids`)

#### Resource & Runtime Accounting
- `v13-c1-isodiff-oof` (`scripts/v13_gate/eval_v13_isodiff_and_c1_gate.py`, mlq 32290, 4 CPUs): wall 460 s, peak anon RSS 7.47 GB / 12 GB cap (higher than predicted 5 GB due to concurrent W1+H1+NP500+SG+v8+IsoDiff tables resident for paired bootstraps).
- `v13-tracka-refine` (`scripts/v13_gate/refine_track_a_isodiff.py`, mlq 32298, 4 CPUs): wall 173 s, peak anon RSS 6.49 GB / 10 GB cap.
- Saved reports & candidate bundle:
  - `data/tmp/v13_c1_isodiff_gate_20261204/v13_isodiff_c1_gate_report.json`
  - `data/tmp/v13_c1_isodiff_gate_20261204/v13_track_a_refinement_report.json`
  - `data/tmp/v13_c1_isodiff_gate_20261204/v13_hyb_ep1_p35_std_bundle.json`

#### Track A — Channel-Factored `IsoDiff-v2` + Cross-Channel Gate vs `v12-Grand` (`grand_5m_rf_k96_c18`) & `v8-release` (0.526 LB)
Strict 5-fold family-grouped OOF CV on W1 (`K=96` exact) + zero-shot `H1`, `NP500`, `SwapGuard`, 5,000-draw paired family-cluster bootstraps:

| Arm (OOF `alpha`, folds) | BMG | vs v12-Grand BMG [95% CI] | vs v8 BMG [95% CI] | W1 C1 (R1 r:h) | W1 C2 | W1 C3 | H1 (r:h, R1 r:h) | NP500 | SG (perm/rho) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v8_release` (0.526 LB) | 0.76749 | — | +0.00000 | 0.82510 | 0.85329 | — | 0.55108 | 0.82889 | PASS |
| `v12_grand_base` (`grand_5m_rf_k96_c18`) | 0.77632 | +0.00000 | +0.00884* [+0.00067,+0.01716] | 0.83012 | 0.85666 | 0.57826 | 0.60011 | 0.83162 | PASS (0.0950/0.1429) |
| `legacy_pooled_ep1_p55` (0.40) | 0.77571 | -0.00061 [-0.00311,+0.00170] | +0.00822 [-0.00002,+0.01674] | 0.82603 (1:2) | 0.85536 | 0.58963 | 0.59396 (7:4, 0:3) | 0.83017 | PASS (0.0950/0.1429) |
| `wc_ep1_p35` (0.40, [0.4,0,0.4,0.4,0.4]) | 0.77658 | +0.00025 [-0.00039,+0.00096] | +0.00909* [+0.00086,+0.01757] | 0.83032 (0:0) | 0.85508 | 0.58103 | **0.60207* (+0.00197, 6:1, 0:0)** | 0.83117 | PASS (0.0950/0.1429) |
| `wc_ep1_p35_reord` (`slot_reorder`, 0.40) | 0.77662 | +0.00030 [-0.00015,+0.00090] | +0.00914* [+0.00090,+0.01757] | 0.83012 (0:0) | 0.85603 | 0.57846 | 0.60151 (+0.00141, 2:0, 0:0) | **0.83295 (+0.00133)** | PASS (0.0950/0.1429) |
| `wc_ep3_p35` (0.30) | 0.77587 | -0.00045 [-0.00175,+0.00066] | +0.00838* [+0.00017,+0.01692] | 0.82965 (0:0) | 0.85388 | 0.58079 | **0.60261* (+0.00251, 7:1, 0:0)** | 0.83083 | PASS (0.0950/0.1414) |
| `wc_cal_ep1_p35` (`+iso_hyp_vs_mem_delta`) | 0.77511 | -0.00121 [-0.00358,+0.00097] | +0.00762 [-0.00042,+0.01595] | 0.82605 (0:1) | 0.85525 | 0.58159 | 0.59670 (2:5, 0:1) | 0.83184 | PASS (0.0950/0.1429) |
| **`hyb_ep1_p35_std` (WINNER, 0.40, 5/5 folds)** | **0.77762** | **+0.00130* [+0.00018,+0.00257]** | **+0.01013* [+0.00202,+0.01856]** | **0.83270 (1:0)** | 0.85540 | **0.58647** | **0.60198* (+0.00188, 5:1, 0:0)** | 0.83134 | **PASS (0.0950/0.1429)** |
| `hyb_ep3_p35_std` (0.30, [0.3,0.3,0.3,0.4,0.3]) | 0.77686 | +0.00054 [-0.00094,+0.00188] | +0.00937* [+0.00131,+0.01774] | 0.82917 (0:0) | 0.85544 | 0.58787 | 0.60207 (+0.00197, 7:2, 0:0) | 0.83091 | PASS (0.0950/0.1414) |
| `hyb_ep3_p50_wide` (0.30) | 0.77693 | +0.00060 [-0.00091,+0.00203] | +0.00944* [+0.00133,+0.01782] | 0.82822 (0:0) | 0.85511 | 0.58827 | **0.60283* (+0.00272, 9:2, 0:0)** | 0.83191 | PASS (0.0950/0.1414) |

Key Track A mechanisms verified:
1. **Why `hyb_ep1_p35_std` wins unanimously**: Applying `ce0_scale=0.33` strictly to gated cross-channel queries (`pi_slate >= 0.50 & iso_gate >= 0.85`) while keeping within-channel `0%-CE` arbitration unattenuated recovers BOTH the statistically significant within-channel `H1` lift (`+0.00188* [+0.00015,+0.00464]`, `5:1`, `0` R1 harms) AND the gated cross-channel `W1 C3` lift (`+0.00821`, `C3_np +0.00086`, `W1 EnvNP +0.00033`), with `alpha=0.40` chosen unanimously on **5/5 OOF folds** even when the grid extends to `0.90` (true interior optimum).
2. **Why `iso_hyp_vs_mem_delta` in `CommonKeyPosteriorModel` lost (NO-GO)**: Global linear novelty shifts hurt zero-shot `H1` across every arm (`-0.0020..-0.0044`) because low-`pi_slate` / low-`iso_gate` H1 DB-member queries get pushed toward edits, whereas gated cross-channel arbitration acts ONLY when `CommonKey` already predicts high novelty (`pi >= 0.50`) and `IsoDiff-v2` is confident (`gate >= 0.85`).

#### Track B — `SpecEmbed-v2 ±max(20ppm, 0.01 Da)` C1 Injection & Margin-Gated `min_prob=0.50`
1. **`inject_specembed_c1_candidates` (GO)**:
   - On exact W1 `K=96` (`tcv3_w1_k96.parquet`), `13/175` `W1 C1` truths are missing from `K=96` (`11` legally reachable via independent-library non-quarantined donors).
   - `inject_specembed_c1_candidates(max_inject=5, min_cos=0.55, mass_ppm=20.0, mass_min_da=0.01)` rescues **10/13** missing truths (**8/11** legally reachable; **11/13** / **9/11** at `min_cos=0.45`) at only **0.96 extra candidates/query**, `2.07s` CPU for all 175 C1 queries, and **0 V4 `exclude_keys` leaks**.
2. **Margin-gated `C1` `min_prob=0.50` (`gap>=0.15, peaks>=3 | p>=0.80`) (NO-GO for deployment as-is)**:
   - On `w1_gnps_xpol_c1_scores.parquet`: `p>=0.80` gives `175/196` (`89.3%` prec; `C1 28/28`, `C3_fp=9`), whereas `mg(0.50/0.15/3)` expands `C1` TPs `28 -> 63` (`+125%`) and `C2` `76 -> 156`, **but** inflates `C3_fp` `9 -> 47` (`prec 74.7%`).
   - On zero-exposure `tcv3_h1` / `tcv3_np500` (0% C1 truths in V4-blocked `library_open_v2`): `p>=0.80` has `4` H1 FPs (`2.60%`) and `3` NP500 FPs (`0.60%`), whereas `mg(0.50/0.15/3)` has **23 H1 FPs (`14.94%`)** and **23 NP500 FPs (`4.60%`)** — identical to raw `p>=0.50`! Root cause: most zero-exposure queries have only ONE library-matched candidate (`second_c1_prob == 0.0`), so `p1 - p2 >= 0.15` passes trivially on singleton FPs!
   - End-to-end CommonKey OOF (`c1_margin_gate_050`): `BMG +0.00029 [-0.00188,+0.00256]` (`W1 C1 +0.00078`, `W1 C3 +0.00720`), **but `NP500 -0.00509` (`1:13`, `0:4` R1 harms) and `H1 -0.00109` (`2:7`)**. Therefore we do NOT enable `c1_margin_gate=True` by default and do NOT spend GPU re-scoring `SpecUni` at `min_prob=0.50` without singleton-FP suppression (e.g., physics/SpecEmbed-cosine agreement gate).
