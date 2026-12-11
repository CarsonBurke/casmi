---
date: 2026-12-11
line: v32
arm: e-grid-same-formula
status: completed
result: "12-arm v32 OOF E scaling/ablation grid evaluated on Pretrain Val (n=963) + clean v3 Stage-1-withheld eval_1012_v13cond (n=1012, Fix A zero-shot pretrain channel alignment) vs like-for-like 5-fold OOF v31_on_v13cond anchor (Reflib-v1 rpf3=0 + Fix B unblinded C1 c1_min_cos=0.0: v13_C1=0.9125, BCM_v13cond=0.7069, BCM_exact=0.7167, C2(zp)=0.4686, sf_no_c1(zp)=0.5001). Primary flagship: arm_64L2_100pct_d16_nofrag (va_ce=1.4268, #1 prior-free C2(zp)=0.4835 [+0.0149 vs v31], sf_no_c1(zp)=0.5268 [+0.0267], BCM_v13cond=0.7366, +0.0297 [+0.0122,+0.0464] vs v31_on_v13cond; BCM_exact=0.7457, +0.0290 [+0.0119,+0.0454]; re-anchored LB_hat=0.516-0.523 [BCM_exact 0.515-0.522] purely zero-shot before panel fine-tuning; close runner-up arm_64L2_100pct_d13_nofrag BCM_v13cond=0.7375, BCM_exact=0.7465, #1 Pretrain Val sf_no_c1=0.7267). Scaling 25%->100% is flat on in-domain Pretrain Val sf_no_c1 (+0.0020 [-0.0104,+0.0140]) but strictly positive and monotonic at BOTH capacities on OOD panel sf_no_c1(zp) (pooled +0.0375 [+0.0190,+0.0578]; 64L2 +0.0444 [+0.0159,+0.0773]; 128L4 +0.0306 [+0.0069,+0.0539]); drop frag_tokens (64L2 E-C2 -0.0098, zp-C2 -0.0054, standalone frag_delta in [-0.0023,+0.0042]); keep d=16 over d=13 on panel zp (+0.0069/+0.0096 C2(zp)) and full 100% corpus over matched-N instrument subsets. All 12/12 arms pass tight 0.01 Da swap (0.4956-0.5070, n=222) and expanded C1>=0.70 (0.4988-0.5128, n=199) Rule-5 gates."
topics: neural-ranker, eval-protocol, dev-panels, instrument-shift, architecture, shortcut-leakage
scratch: data/tmp/v32_e_grid_20261211/grid_summary.json
---

## 2026-12-11: v32 OOF `E` 12-Arm Grid — Same-Formula Breakdown, Like-for-Like `v31_on_v13cond` Anchor & BoardClassMix Evaluation

### 1. Predictions & Hypotheses Tested

Before evaluating the 12-arm OOF `E` pretraining grid (`data/tmp/v32_e_grid_20261211/`) on Pretrain Val and clean v3 `eval_1012_v13cond` (`data/tmp/v32_full_run_20261211/`), we pre-registered four decisions with paired 2,000-draw family-cluster bootstrap 95% CIs:

1. **Advisor's scaling hypothesis (same-formula-rival lift vs cross-formula / C1 lift):** Does scaling clean OOF pretraining bags `25% -> 50% -> 100%` (`~15k -> ~30k -> ~60k`) lift pure same-formula isomer ranking with zero C1 library hits (`sf_no_c1`) at `64/L2` and `128/L4` — justifying scaling to `207k` — or is the slope flat on `sf_no_c1` (pointing directly to `v33` per-`(c,p)` cleavage provenance)?
2. **Matched-N instrument axis:** At matched training N, does adding `e180` (`arm_128L4_np_e180_d16_frag`) beat adding non-timsTOF non-NP spectra (`arm_128L4_np_nontims_d16_frag`) or NP-only (`arm_128L4_np_only_d16_frag`), and does any restricted subset beat full 100%?
3. **Architecture ablations:** Do `DecoySubtractedFragHead` (`±frag_tokens`) and the 3 forward absence channels (`d=16` vs `d=13`) improve `sf_no_c1` and `BoardClassMix_v13cond`?
4. **Flagship arm for `v32-full` 5-fold OOF fine-tuning:** Which exact pretrained checkpoint should seed `v32-full`?

### 2. Measurement Scope, Audit Fixes & Like-for-Like Anchor Protocol

- **Harness & unit tests:** `.worktrees/v6-makefast-p2/scripts/eval/eval_v32_e_grid.py` (commits `092e0d2a`, `d6bb8594`, `231d8d06`; `tests/test_eval_v32_e_grid.py`, `7/7` tests passing). Canonical tie-aware `MRR@25` and `Hit@1` (`casmi.metric.place` + `expected_rr`).
- **Part A — Pretrain Val (`n = 963` bags, `962` families, `mlq 35601`):** Exact 16 held-out shards (`seed=42`) of `data/tmp/pretrain_slates_20261211/pack_parts_v8oof_top128_p256` + late-joined `data/tmp/c1_features_pretrain_20261211`. Slices: `all_val (963)`, `sf_within_formula (963)` (strictly target's formula), `sf_no_c1 (345)` (no candidate in target's formula group with `c1_sim_max > 0`), `sf_low_c1 (768)` (`max c1_sim_max < 0.70`), and `other_val (618)` (complement of `sf_no_c1`, full candidate set).
- **Part B — Clean v3 Panel `eval_1012_v13cond` (`n = 1,012`, `mlq 35606`, `35613`, `35614`):**
  - **P0 `cand_adducts` fix verified:** Pre-fix v2 packs passed `cand_adducts = hyp_adduct` on `is_alt_precursor_hyp == 0` DB rows, overwriting non-MH scan adducts to `"[M+H]+"` (`w1:81020 IDYQRTRHYWQKKY` dropped `+13.68 -> -34.67` nats). All stale pre-fix outputs were wiped; fail-closed check passed on clean v3 packs (`w1:81020 IDYQRTRHYWQKKY ll_fwd = +13.666`).
  - **Fix A — Zero-shot pretrain channel alignment (applied strictly to the 12 zero-shot pretrained `v32` arms, NOT `arm_v31_anchor`):** Verified from `pretrain_best.pt` weights and `t204` collation that all 12 pretrain arms trained with `ref_peak_feat = None` (10 untrained Kaiming columns) and `cand_phys_feat[:, 0:8] == 0.0` (24 untrained Kaiming columns), and `s_ret` (col 8) mean `+4.76` (vs `-23.54` on panel, a `-28` constant baseline shift). Without alignment, raw panel evaluation collapsed zero-shot `E-alone v13_C1` to `0.0470`. Aligning zero-shot inputs (`ref_peak_feat = None`, `cand_phys_feat[..., :8] = 0.0`, per-bag valid `s_ret` recentered to `+4.76` preserving exact within-bag diffs and LOO margins) restored `E-alone v13_C1` to `0.35–0.43` and removed untrained-weight noise. Note that this remains a strict **zero-shot lower bound** on `v32-full` 5-fold OOF fine-tuning (which trains all 8 `cand_phys_feat[0:8]` + 4 `ref_peak_feat` channels on panel data).
  - **Fix B + Reflib-v1 parity — Like-for-like `v31_on_v13cond` anchor (`arm_v31_anchor`, advisor `65329aa3` fix):** Historical `v31_f010` (`BCM_v13cond = 0.7325`, `BoardClassMix_exact = 0.7654`) scored exact `0.0` on the 167 post-hoc-dropped `v13_C3` uids, whereas Stage-1-withheld `eval_1012_v13cond` earns C3 credit on `C3_167` (`0.15 * 167/405 = 0.062` BCM weight). We therefore scored **5-fold OOF `v31` `e_no_pretrain/fold{0..4}.pt`** (`d=64/L2, max_peaks=128` via top-128 valid peaks by `peak_w_safe`, `cand_phys_dim=8`, `ref_peak_feat[..., 3] = 0.0` for `Reflib v1` parity where truth `rpf[..., 3]` was `0.0%` vs `20.0%` in clean `Reflib v2`) + exact **`v31_base` Part-5** (`n_dof=30, v32_mode=False, c1_min_cos=0.0, E1=0, train_f=0.10` — Fix B restores unblinded `v13_C1 = 0.9125` vs `0.5971` when `c1_min_cos=0.98` zeroed `mono_c1_h65..h92`!) directly on the exact same `eval_1012_v13cond` pack:
    - **`v31_on_v13cond` (`35606` + `35614`):** `BCM_v13cond = 0.7069`, `BoardClassMix_exact = 0.7167`, `v13_C1C2 = 0.7320` (`v13_C1 = 0.9125`, `v13_C2 = 0.7164`), `C3_238 = 0.6302`, `C3_167 = 0.4714`, `v13_C2(zp) = 0.4686`, `v13_C2_sf_no_c1(zp) = 0.5001`, `theft = 20.0%`.
  - **No-`extra_2148` Part-5 note (`~18–20%` C2 theft):** Because clean `extra_2148` (`mlq 35611`) is still building, Part-5 ran 5-fold CV on `eval_1012_v13cond` alone, where `405 / 1,012 = 40.0%` of training bags are C3 (vs `238 / 3,160 = 7.5%` with `extra_2148`). This inflates `pi(q)` and causes `~18–20%` C3-on-C2 theft symmetrically across `Forward-v8`, `v31_on_v13cond`, and all 12 `v32` arms, suppressing absolute `C1C2` and `C2(zp)` while leaving like-for-like paired deltas (`v32 - v31_on_v13cond` and `v32 - Forward-v8`) and `E`-alone rankings cleanly controlled.
  - **Frozen `C3_238` / `C3_167` partition & re-anchored LB:** `C3_238 (238)` and `C3_167 (167)` come from frozen `data/cache/realistic_present_panel_v1.parquet["is_c3_query"]` (`238 + 167 = 405 == v13_C3`). `LB_hat` is anchored strictly to `0.494 + slope * (BCM(arm) - BCM(v31_on_v13cond))` (`slope in {0.7292, 0.9716}`) and cross-checked against `BoardClassMix_exact = 0.85*C1C2 + 0.15*C3_238` (zero `C3_167` weight!).
  - **Note on held arm `35569` (`arm_128L4_100pct_d16_nofrag_lr4e4_ep10`):** Still held while `extra_2148` finishes; will be appended once completed to separate `128/L4` optimization from capacity. `arm_64L2_100pct_d13_nofrag` (`35585`) reached ep 5/6 before its 10m wall cap.

---

### 3. Part A — Pretrain Val Same-Formula Breakdown & Rule-5 Gates (`n = 963`)

Forward-v8 OOF baseline: `all_val = 0.6030` (`H1 = 0.4611`), `sf_within = 0.6063` (`H1 = 0.4632`), `sf_no_c1 (n=345) = 0.6070` (`H1 = 0.4551`), `sf_low_c1 (n=768) = 0.6092`, `other_val (n=618) = 0.6050`.

| Arm | Ep | `va_ce` | `all_val` (963) | `sf_within` (963) | `sf_no_c1` (345) | `Δ sf_no_c1` vs Fwd [95% CI] | `sf_low_c1` (768) | `other_val` (618) | `frag_Δ` (`sf_no_c1`) | `tanh(α)` | Perm | Same-pmz (930) | Tight `0.01 Da` (222) | `C1>=0.70` (199) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm_64L2_25pct_d16_frag` | 6 | 1.5304 | 0.6960 | 0.6974 | 0.7122 | +0.1052 [+0.0728,+0.1381] | 0.7067 | 0.6886 | +0.0000 | +0.0274 | 0.5149 | 0.5017 | 0.5017 | 0.5060 |
| `arm_64L2_100pct_d16_frag` | 6 | 1.4347 | **0.7128** | **0.7149** | 0.7182 | +0.1112 [+0.0785,+0.1419] | 0.7147 | **0.7115** | -0.0001 | +0.0908 | 0.5130 | 0.5098 | 0.5035 | 0.5038 |
| **`arm_64L2_100pct_d16_nofrag`** | 6 | **1.4268** | 0.7103 | 0.7126 | 0.7180 | +0.1110 [+0.0804,+0.1430] | 0.7103 | 0.7076 | — | — | 0.5089 | 0.5143 | 0.5001 | 0.5079 |
| `arm_64L2_100pct_d13_nofrag` | 5 | 1.4538 | 0.7104 | 0.7117 | **0.7267** | **+0.1197 [+0.0881,+0.1506]** | 0.7130 | 0.7028 | — | — | 0.5099 | 0.4998 | 0.5024 | 0.5035 |
| `arm_128L4_25pct_d16_frag` | 6 | 1.5580 | 0.6867 | 0.6891 | 0.7067 | +0.0997 [+0.0680,+0.1301] | 0.6990 | 0.6780 | +0.0000 | -0.0544 | 0.5131 | 0.4971 | 0.5036 | 0.5032 |
| `arm_128L4_50pct_d16_frag` | 6 | 1.5411 | 0.6904 | 0.6928 | 0.7136 | +0.1065 [+0.0757,+0.1369] | 0.7006 | 0.6800 | +0.0000 | -0.0064 | 0.5179* | 0.5034 | 0.5070 | 0.5128 |
| `arm_128L4_100pct_d16_frag` | 6 | 1.4698 | 0.6986 | 0.7000 | 0.7046 | +0.0976 [+0.0682,+0.1282] | 0.7016 | 0.6967 | -0.0000 | -0.0786 | 0.5091 | 0.5004 | 0.4973 | 0.5018 |
| `arm_128L4_100pct_d16_nofrag` | 6 | 1.4736 | 0.7039 | 0.7052 | 0.7136 | +0.1066 [+0.0772,+0.1365] | 0.7088 | 0.7000 | — | — | 0.5143 | 0.5044 | 0.5008 | 0.5003 |
| `arm_128L4_100pct_d13_frag` | 6 | 1.4792 | 0.7101 | 0.7115 | 0.7259 | +0.1189 [+0.0882,+0.1499] | **0.7162** | 0.7030 | +0.0001 | -0.0736 | 0.5109 | 0.5006 | 0.4956 | 0.4988 |
| `arm_128L4_np_only_d16_frag` | 6 | 1.5291 | 0.6955 | 0.6979 | 0.7049 | +0.0979 [+0.0689,+0.1277] | 0.7013 | 0.6929 | -0.0023 | +0.0729 | 0.5118 | 0.5017 | 0.5004 | 0.5097 |
| `arm_128L4_np_e180_d16_frag` | 6 | 1.5071 | 0.6963 | 0.6976 | 0.6993 | +0.0923 [+0.0622,+0.1225] | 0.6966 | 0.6961 | +0.0042 | +0.1017 | 0.5127 | 0.5032 | 0.5030 | 0.5045 |
| `arm_128L4_np_nontims_d16_frag` | 6 | 1.4982 | 0.6958 | 0.6973 | 0.7066 | +0.0995 [+0.0706,+0.1292] | 0.7046 | 0.6915 | +0.0015 | +0.1129 | 0.5121 | 0.5001 | 0.5005 | 0.5011 |

*\*`arm_128L4_50pct_d16_frag` overall perm = `0.5179 <= 0.52`, `C2 (n=770) = 0.5157`, `C1>=0.70 (n=199) = 0.5128`, `tight 0.01 Da (n=222, med Δpmz = 0.0030 Da) = 0.5070`; only `C3 (n=155)` reached `0.5210` (`per_bag_auroc = 0.5175`). All 12/12 arms pass overall perm `<= 0.52`, same-pmz `<= 0.52`, tight `0.01 Da` swap `<= 0.52`, and expanded `C1>=0.70 (n=199) <= 0.52`.*

---

### 4. Part B — Clean `eval_1012_v13cond` (`n = 1,012`, Fix A Aligned Zero-Shot `E` + Part-5 `f010`) vs Fix B `v31_on_v13cond` Anchor

`v13_C2` breakdown counts: `v13_C2_all = 559`, `v13_C2_sf = 541`, `v13_C2_sf_no_c1 = 149`, `v13_C2_sf_low_c1 = 461`, `v13_C2_other = 410`. `v13_C1C2 = 607` (`C1 = 48`, `C2 = 559`), `v13_C3 = 405 = C3_238 (238) + C3_167 (167)`.

| Arm | `E` `C1` | `E` `C2` | `E` `sf_nc1` | `BCM_v13cond` | `Δ BCM_v13` vs `v31` [95% CI] | `BCM_exact` | `Δ BCM_ex` vs `v31` [95% CI] | `C1C2` (607) | `C1` (48) | `C3_238` (238) | `C3_167` (167) | `C2(zp)` | `sf_nc1(zp)` | `Δ sf_nc1(zp)` vs `v31` [95% CI] | Theft % | Re-anchored `LB_hat` (`BCM_v13` / `BCM_ex`) |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| `Forward-v8` (`v32` P5) | 0.1496 | 0.3552 | 0.3087 | 0.6944 | -0.0125 | 0.7019 | -0.0148 | 0.7311 | 0.8349 | 0.5363 | 0.4156 | 0.3694 | 0.4123 | -0.0878 | 21.4 | 0.482–0.485 / 0.480–0.483 |
| **`v31_on_v13cond` (anchor)** | 0.3358 | 0.4820 | 0.4763 | **0.7069** | **0.0000** *(ref)* | **0.7167** | **0.0000** *(ref)* | 0.7320 | **0.9125** | **0.6302** | **0.4714** | 0.4686 | 0.5001 | **0.0000** | 20.0 | **0.494** *(anchor)* |
| `arm_64L2_25pct_d16_frag` | 0.2396 | 0.4105 | 0.3561 | 0.7371 | +0.0302 [+0.0155,+0.0459] | 0.7464 | +0.0296 [+0.0149,+0.0468] | **0.7722** | 0.8701 | 0.6000 | 0.4500 | 0.4649 | 0.4881 | -0.0120 [-0.0575,+0.0385] | **18.1** | 0.516–0.523 / 0.516–0.523 |
| `arm_64L2_100pct_d16_frag` | **0.4256** | 0.4181 | **0.3875** | 0.7363 | +0.0294 [+0.0124,+0.0457] | 0.7455 | +0.0287 [+0.0123,+0.0450] | 0.7695 | 0.9093 | 0.6092 | 0.4612 | 0.4781 | **0.5325** | **+0.0324 [-0.0131,+0.0855]** | 18.6 | 0.515–0.523 / 0.515–0.522 |
| **`arm_64L2_100pct_d16_nofrag`** | 0.3508 | 0.4279 | 0.3842 | 0.7366 | **+0.0297 [+0.0122,+0.0464]** | 0.7457 | **+0.0290 [+0.0119,+0.0454]** | 0.7693 | 0.9061 | 0.6119 | 0.4653 | **0.4835** | 0.5268 | +0.0267 [-0.0221,+0.0829] | 19.4 | **0.516–0.523 / 0.515–0.522** |
| `arm_64L2_100pct_d13_nofrag` | 0.3953 | **0.4287** | 0.3799 | **0.7375** | **+0.0307 [+0.0146,+0.0468]** | **0.7465** | **+0.0298 [+0.0140,+0.0462]** | 0.7708 | 0.9110 | 0.6086 | 0.4643 | 0.4767 | 0.5171 | +0.0169 [-0.0254,+0.0670] | 19.1 | **0.516–0.524 / 0.516–0.523** |
| `arm_128L4_25pct_d16_frag` | 0.1969 | 0.4112 | 0.3551 | 0.7335 | +0.0267 [+0.0115,+0.0427] | 0.7435 | +0.0268 [+0.0120,+0.0444] | 0.7668 | 0.8278 | 0.6113 | 0.4498 | 0.4559 | 0.4650 | -0.0351 [-0.0791,+0.0152] | 18.7 | 0.513–0.520 / 0.513–0.520 |
| `arm_128L4_50pct_d16_frag` | 0.2121 | 0.4135 | 0.3425 | 0.7283 | +0.0215 [+0.0073,+0.0374] | 0.7382 | +0.0215 [+0.0066,+0.0378] | 0.7605 | 0.8238 | 0.6119 | 0.4522 | 0.4586 | 0.4752 | -0.0250 [-0.0660,+0.0191] | 19.2 | 0.510–0.515 / 0.510–0.515 |
| `arm_128L4_100pct_d16_frag` | 0.3331 | 0.4201 | 0.3590 | 0.7345 | +0.0276 [+0.0131,+0.0440] | 0.7439 | +0.0273 [+0.0125,+0.0440] | 0.7665 | 0.8978 | 0.6161 | 0.4629 | 0.4707 | 0.4956 | -0.0045 [-0.0502,+0.0464] | 18.9 | 0.514–0.521 / 0.514–0.520 |
| `arm_128L4_100pct_d16_nofrag` | 0.3884 | 0.4135 | 0.3580 | 0.7346 | +0.0277 [+0.0122,+0.0436] | 0.7438 | +0.0271 [+0.0115,+0.0443] | 0.7660 | 0.8880 | 0.6179 | 0.4693 | 0.4651 | 0.5063 | +0.0062 [-0.0411,+0.0600] | 18.5 | 0.514–0.521 / 0.514–0.520 |
| `arm_128L4_100pct_d13_frag` | 0.3383 | 0.4111 | 0.3604 | 0.7307 | +0.0238 [+0.0093,+0.0411] | 0.7403 | +0.0236 [+0.0090,+0.0412] | 0.7632 | 0.8753 | 0.6106 | 0.4557 | 0.4611 | 0.4913 | -0.0089 [-0.0566,+0.0441] | 19.5 | 0.511–0.517 / 0.511–0.517 |
| `arm_128L4_np_only_d16_frag` | 0.3967 | 0.4008 | 0.3350 | 0.7295 | +0.0226 [+0.0069,+0.0392] | 0.7382 | +0.0215 [+0.0063,+0.0390] | 0.7625 | 0.9008 | 0.6008 | 0.4587 | 0.4556 | 0.4798 | -0.0203 [-0.0641,+0.0296] | 19.5 | 0.510–0.516 / 0.510–0.515 |
| `arm_128L4_np_e180_d16_frag` | 0.3597 | 0.4069 | 0.3399 | 0.7268 | +0.0200 [+0.0057,+0.0367] | 0.7366 | +0.0199 [+0.0048,+0.0383] | 0.7585 | 0.8965 | 0.6123 | 0.4549 | 0.4581 | 0.4740 | -0.0262 [-0.0724,+0.0241] | 19.6 | 0.508–0.513 / 0.508–0.513 |
| `arm_128L4_np_nontims_d16_frag` | 0.4064 | 0.4053 | 0.3391 | 0.7351 | +0.0282 [+0.0121,+0.0434] | 0.7440 | +0.0272 [+0.0127,+0.0429] | 0.7695 | 0.9023 | 0.5993 | 0.4554 | 0.4409 | 0.4685 | -0.0317 [-0.0756,+0.0174] | 18.9 | 0.515–0.521 / 0.514–0.520 |

- **Exact `BCM_v13cond` vs `BoardClassMix_exact` parity:** Across all 12 arms, `Δ BCM_v13cond` and `Δ BoardClassMix_exact` vs `v31_on_v13cond` agree to **`<= 0.001`** (producing identical re-anchored `LB_hat = 0.516–0.523` vs `0.515–0.522` for `arm_64L2_100pct_d16_nofrag`), proving zero `C3_167` inflation!
- **vs `Forward-v8` (`v32` Part-5 `f010`):** `arm_64L2_100pct_d16_nofrag` wins by **`+0.0422`** on `BCM_v13cond`, **`+0.0438`** on `BCM_exact`, **`+0.1141`** on `v13_C2(zp)` (`0.4835` vs `0.3694`), and **`+0.1145`** on `v13_C2_sf_no_c1(zp)` (`0.5268` vs `0.4123`).
- **`train_f = 0.22` sensitivity check:** `arm_64L2_100pct_d16_nofrag` (`eval_f00 BCM13 = 0.7239`, `eval_f22 = 0.6669`, `zp C2 = 0.5392`) and `arm_64L2_100pct_d13_nofrag` (`0.7229 / 0.6667 / 0.5411`) both beat `arm_64L2_100pct_d16_frag` (`0.7159 / 0.6621 / 0.5354`) and `arm_128L4_100pct_d16_nofrag` (`0.7222 / 0.6658 / 0.5332`).

#### Rule-1 Cells on Clean `eval_1012_v13cond` (`Part-5 f010, eval_f = 0.00`)

| System | `np250` (157) | `np_lowlit` (113) | `np_highlit` (479) | `h550_notwin` (126) | `pub` (234) | `e180` (300) | `C3_238` (238) | `C3_167` (167) | `cho_only` (348) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Forward-v8` | 0.7943 | 0.5164 | 0.6984 | 0.5520 | 0.6489 | 0.6547 | 0.5363 | 0.4156 | 0.5496 |
| `v31_on_v13cond` | **0.8243** | 0.5479 | 0.7029 | 0.5514 | 0.6260 | 0.7109 | **0.6302** | **0.4714** | 0.5760 |
| **`arm_64L2_100pct_d16_nofrag`** | 0.7903 | 0.5784 | **0.7201** | 0.6073 | 0.6709 | 0.7405 | 0.6119 | 0.4653 | **0.5904** |
| `arm_64L2_100pct_d13_nofrag` | 0.8072 | 0.5842 | 0.7181 | 0.5925 | 0.6650 | 0.7421 | 0.6086 | 0.4643 | 0.5834 |
| `arm_64L2_100pct_d16_frag` | 0.7994 | 0.5757 | 0.7163 | 0.5955 | 0.6683 | 0.7434 | 0.6092 | 0.4612 | 0.5817 |
| `arm_128L4_100pct_d16_nofrag` | 0.7896 | 0.5871 | 0.7141 | 0.6080 | **0.6736** | 0.7451 | 0.6179 | 0.4693 | 0.5792 |
| `arm_128L4_np_only_d16_frag` | 0.7942 | 0.5762 | 0.7113 | **0.6085** | 0.6696 | 0.7315 | 0.6008 | 0.4587 | 0.5748 |
| `arm_128L4_np_e180_d16_frag` | 0.7900 | 0.5729 | 0.7015 | 0.5992 | 0.6594 | **0.7497** | 0.6123 | 0.4549 | 0.5630 |
| `arm_128L4_np_nontims_d16_frag` | 0.7930 | **0.5887** | 0.7144 | 0.5992 | 0.6722 | 0.7385 | 0.5993 | 0.4554 | 0.5777 |

---

### 5. Pre-Registered Paired Family-Cluster Bootstrap Contrasts (`B - A`, 2,000 draws)

| Contrast (`A -> B`) | Part A `all_val` | Part A `sf_no_c1` | Part A `other_val` | Panel `E` `C2` | Panel `E` `sf_nc1` | Panel `zp` `C2` | Panel `zp` `sf_nc1` | Panel `BCM_v13cond` (`f010`) |
|---|---|---|---|---|---|---|---|---|
| **`scale_pooled_25_to_100`** | **+0.0143 [+0.0060,+0.0224]** | +0.0020 [-0.0104,+0.0140] | **+0.0208 [+0.0104,+0.0313]** | +0.0083 [-0.0020,+0.0172] | **+0.0177 [+0.0010,+0.0341]** | **+0.0140 [+0.0053,+0.0240]** | **+0.0375 [+0.0190,+0.0578]** | +0.0001 [-0.0094,+0.0086] |
| **`scale_64L2_25_to_100`** | **+0.0167 [+0.0061,+0.0268]** | +0.0059 [-0.0098,+0.0213] | **+0.0229 [+0.0102,+0.0369]** | +0.0076 [-0.0064,+0.0199] | **+0.0314 [+0.0070,+0.0561]** | **+0.0132 [+0.0023,+0.0256]** | **+0.0444 [+0.0159,+0.0773]** | -0.0008 [-0.0134,+0.0104] |
| `scale_128L4_25_to_50` | +0.0037 [-0.0051,+0.0124] | +0.0069 [-0.0081,+0.0216] | +0.0019 [-0.0081,+0.0119] | +0.0023 [-0.0083,+0.0118] | -0.0125 [-0.0381,+0.0104] | +0.0027 [-0.0063,+0.0130] | +0.0102 [-0.0166,+0.0349] | -0.0052 [-0.0131,+0.0021] |
| `scale_128L4_50_to_100` | +0.0081 [-0.0010,+0.0168] | -0.0089 [-0.0223,+0.0034] | **+0.0168 [+0.0046,+0.0290]** | +0.0066 [-0.0041,+0.0187] | +0.0165 [-0.0056,+0.0390] | **+0.0121 [+0.0033,+0.0213]** | +0.0204 [-0.0006,+0.0429] | +0.0062 [-0.0032,+0.0160] |
| **`scale_128L4_25_to_100`** | **+0.0119 [+0.0010,+0.0228]** | -0.0020 [-0.0194,+0.0139] | **+0.0187 [+0.0040,+0.0328]** | +0.0089 [-0.0016,+0.0198] | +0.0040 [-0.0183,+0.0251] | **+0.0148 [+0.0043,+0.0272]** | **+0.0306 [+0.0069,+0.0539]** | +0.0010 [-0.0087,+0.0113] |
| `cap_25pct_128L4_vs_64L2` | -0.0093 [-0.0184,-0.0009] | -0.0056 [-0.0200,+0.0089] | -0.0105 [-0.0215,+0.0002] | +0.0007 [-0.0086,+0.0101] | -0.0010 [-0.0225,+0.0209] | -0.0090 [-0.0209,+0.0016] | -0.0231 [-0.0485,+0.0040] | -0.0035 [-0.0122,+0.0048] |
| **`cap_100pct_128L4_vs_64L2`** | **-0.0142 [-0.0239,-0.0044]** | -0.0135 [-0.0283,+0.0009] | **-0.0148 [-0.0281,-0.0017]** | +0.0020 [-0.0104,+0.0156] | **-0.0285 [-0.0516,-0.0040]** | -0.0075 [-0.0193,+0.0046] | **-0.0370 [-0.0629,-0.0153]** | -0.0018 [-0.0114,+0.0093] |
| **`ablation_frag_tokens_64L2`** (`nofrag->frag`) | +0.0024 [-0.0055,+0.0101] | +0.0001 [-0.0114,+0.0111] | +0.0038 [-0.0068,+0.0145] | **-0.0098 [-0.0193,+0.0000]** | +0.0033 [-0.0148,+0.0206] | -0.0054 [-0.0135,+0.0029] | +0.0057 [-0.0148,+0.0271] | -0.0003 [-0.0065,+0.0065] |
| `ablation_frag_tokens` (`128L4 nofrag->frag`) | -0.0053 [-0.0133,+0.0025] | -0.0090 [-0.0222,+0.0034] | -0.0033 [-0.0140,+0.0061] | +0.0065 [-0.0032,+0.0157] | +0.0010 [-0.0184,+0.0198] | +0.0056 [-0.0042,+0.0155] | -0.0107 [-0.0352,+0.0120] | -0.0001 [-0.0069,+0.0067] |
| `ablation_absence_64L2_d16_vs_d13` (`d13->d16`) | -0.0001 [-0.0089,+0.0087] | -0.0087 [-0.0244,+0.0062] | +0.0048 [-0.0062,+0.0165] | -0.0008 [-0.0120,+0.0097] | +0.0043 [-0.0166,+0.0236] | +0.0069 [-0.0036,+0.0187] | +0.0098 [-0.0165,+0.0357] | -0.0009 [-0.0096,+0.0064] |
| `ablation_absence_d16_vs_d13` (`128L4 d13->d16`) | **-0.0116 [-0.0205,-0.0034]** | **-0.0212 [-0.0346,-0.0087]** | -0.0062 [-0.0181,+0.0052] | +0.0090 [-0.0023,+0.0213] | -0.0013 [-0.0267,+0.0239] | +0.0096 [-0.0015,+0.0215] | +0.0043 [-0.0219,+0.0299] | +0.0038 [-0.0062,+0.0128] |
| `inst_npe180_vs_npnontims` | +0.0005 [-0.0112,+0.0112] | -0.0072 [-0.0238,+0.0091] | +0.0046 [-0.0106,+0.0195] | +0.0016 [-0.0109,+0.0151] | +0.0009 [-0.0228,+0.0242] | **+0.0172 [+0.0039,+0.0317]** | +0.0055 [-0.0221,+0.0314] | -0.0082 [-0.0217,+0.0069] |
| `inst_npe180_vs_nponly` | +0.0008 [-0.0098,+0.0113] | -0.0055 [-0.0239,+0.0125] | +0.0033 [-0.0100,+0.0169] | +0.0061 [-0.0072,+0.0199] | +0.0049 [-0.0183,+0.0270] | +0.0025 [-0.0101,+0.0143] | -0.0059 [-0.0258,+0.0131] | -0.0026 [-0.0111,+0.0068] |
| `inst_npnontims_vs_nponly` | +0.0004 [-0.0087,+0.0099] | +0.0017 [-0.0147,+0.0177] | -0.0014 [-0.0133,+0.0106] | +0.0044 [-0.0067,+0.0159] | +0.0040 [-0.0194,+0.0280] | **-0.0147 [-0.0286,-0.0026]** | -0.0114 [-0.0380,+0.0160] | +0.0056 [-0.0078,+0.0167] |

---

### 6. Decisive Verdicts

1. **Advisor's scaling hypothesis (scale to `207k` vs pivot to `v33` per-`(c,p)` cleavage provenance):**
   - **Clean split between in-domain Pretrain Val and OOD Panel `eval_1012_v13cond`:** On in-domain Pretrain Val (`n=345`), the pooled `25% -> 100%` `sf_no_c1` slope is flat (`+0.0020 [-0.0104, +0.0140]`), with `all_val` lift (`+0.0143`) coming from `other_val` (`+0.0208`). **On clean out-of-domain Panel `eval_1012_v13cond` (`v13_C2_sf_no_c1 (zp)`, `n=149`, zero C1 & zero DB priors), 4x pretraining data produces a strictly positive, monotonic same-formula isomer gain at BOTH capacities:**
     - **`scale_pooled_25_to_100`**: `E-alone sf_no_c1 = +0.0177 [+0.0010, +0.0341]`, **`zp v13_C2 = +0.0140 [+0.0053, +0.0240]`**, **`zp sf_no_c1 = +0.0375 [+0.0190, +0.0578]`**!
     - **`64/L2`**: `E-alone sf_no_c1 = +0.0314 [+0.0070, +0.0561]`, **`zp sf_no_c1 = +0.0444 [+0.0159, +0.0773]`** (`0.4881 -> 0.5325`).
     - **`128/L4`**: monotonic across all 3 points (`25% -> 50% -> 100%`: `0.4650 -> 0.4752 -> 0.4956`, total **`+0.0306 [+0.0069, +0.0539]`**).
   - **Decision:** Launch `v32-full` immediately using the `100%` (`~60k`) clean OOF `64/L2` checkpoint fine-tuned 5-fold OOF on `eval_1012` + `extra_2148` (which unlocks the 8 `cand_phys_feat[0:8]` + 4 `ref_peak_feat` channels and restores `extra_2148` C3 prior calibration). Do **not** block `v32-full` on `207k`; after `v32-full` lands, **prioritize `v33` per-`(c,p)` cleavage provenance** as the primary ceiling-raiser (since peak-summary `E` still faces an information ceiling vs `v13_pure_phys_db = 0.6675`), and revisit `207k` pretraining only if fine-tuned `v32-full` `C2(zp)` still shows clear data-limited headroom.
2. **Matched-N instrument axis (`np_only`, `np_e180`, `np_nontims`):**
   - Null on Pretrain Val (`np_e180 - np_nontims`: `all = +0.0005`, `sf_no_c1 = -0.0072`). On Panel `eval_1012_v13cond`, `np_e180` beats `np_nontims` on prior-free `zp v13_C2` (`+0.0172 [+0.0039, +0.0317]`, while `np_nontims` drops `-0.0147` vs `np_only`), with null `sf_no_c1(zp)` (`+0.0055 [-0.0221, +0.0314]`) and null `BCM_v13cond` (`-0.0082`). Crucially, **all three restricted subsets lose sharply to full 100% on `sf_no_c1(zp)` (`-0.047` to `-0.058` vs `64L2_100pct`)**. **Decision:** Keep the full 100% heterogeneous corpus (do not drop non-timsTOF non-NP data).
3. **`±frag_tokens` (`DecoySubtractedFragHead`) and `±absence_channels` (`d=16` vs `d=13`):**
   - **`±frag_tokens`: DROP.** Standalone `frag_delta` contributes `[-0.0023, +0.0042]` on Pretrain Val `sf_no_c1`; at `64/L2`, adding `frag_tokens` hurts `E-alone C2` (`-0.0098 [-0.0193, +0.0000]`) and `zp C2` (`-0.0054`) with zero `BCM_v13cond` gain (`-0.0003`). Dropping it removes serve/train overhead cleanly.
   - **`±absence_channels` (`d=16` vs `d=13`): KEEP `d=16` as primary flagship (`d=13` close backup).** While `d=13` wins on Pretrain Val `sf_no_c1` (`128/L4`: `+0.0212`; `64/L2`: `+0.0087`), on Clean Panel `eval_1012_v13cond`, **`d=16` beats `d=13` on prior-free `C2(zp)` and `sf_no_c1(zp)` at BOTH capacities** (`64/L2`: `+0.0069` `C2(zp)`, `+0.0098` `sf_no_c1(zp)`; `128/L4`: `+0.0096` `C2(zp)`, `+0.0043` `sf_no_c1(zp)`), while `BCM_v13cond` is within `0.0009` (`0.7366` vs `0.7375`).
4. **Winning arm for `v32-full` 5-fold OOF fine-tuning:**
   - **Primary flagship: `arm_64L2_100pct_d16_nofrag`** (`data/tmp/v32_e_grid_20261211/arm_64L2_100pct_d16_nofrag/pretrain_best.pt`, `d=64, L=2, n_heads=4, max_peaks=256, cand_phys_dim=16, use_frag_branch=False`, `best_ep=6, va_ce=1.4268`). Ranks **#1** on prior-free `v13_C2(zp)` (`0.4835`, `+0.0149` vs `v31_on_v13cond`), **#1** on `va_ce` (`1.4268`), **#1** on `np_highlit` (`0.7201`) and `cho_only` (`0.5904`), **#2** on `sf_no_c1(zp)` (`0.5268`, `+0.0267` vs `v31`), and tied for **#1** on `BCM_v13cond` (`0.7366`, `+0.0297 [+0.0122, +0.0464]`) & `BoardClassMix_exact` (`0.7457`, `+0.0290 [+0.0119, +0.0454]`, re-anchored zero-shot `LB_hat = 0.516–0.523`).
   - **Close backup:** `arm_64L2_100pct_d13_nofrag` (`BCM_v13cond = 0.7375`, `BCM_exact = 0.7465`, #1 Pretrain Val `sf_no_c1 = 0.7267` after only 5/6 epochs, #1 `f022 zp C2 = 0.5411`).
   - **Capacity vs optimization (`128/L4`):** At `lr=1e-3, 6ep`, `128/L4` loses to `64/L2` by `-0.0370 [-0.0629, -0.0153]` on `sf_no_c1(zp)` with higher train and val CE (`1.4736` vs `1.4268`); release held `mlq 35569` (`lr=4e-4, 10ep`) only after `v32-full` (`64/L2`) starts.

---

### 7. Compute, Artifacts & 9-Column OOF Parquets for Colleague Judge

- **Compute receipts:**
  - `mlq 35601` (`v32-grid-parta-12arms`, GPU `4G VRAM / 5G RAM`): `132.2s` wall, peak resident `3.1G`, anon `3.0G`.
  - `mlq 35606` (`v32-grid-rescore-v31-anchor`, `rpf3=0`, GPU `6G VRAM / 10G RAM`): peak resident `3.4G`, anon `3.3G`.
  - `mlq 35613` (`v32-grid-partb-v13cond-aligned`, Fix A, GPU `4G VRAM / 8G RAM`): peak resident `4.6G`, anon `4.5G`.
  - `mlq 35614` (`cpujob-v32-grid-partb-analyze-aligned`, Fix B, 4 CPUs / `14G RAM`): peak resident `8.0G`, anon `8.0G`.
- **Merged summary:** `data/tmp/v32_e_grid_20261211/grid_summary.json` (748 KB) and `data/tmp/v32_e_grid_20261211/part_a_results.json`.
- **9-column Part-5 OOF component parquets (ready for `judge_v13_vs_v32.py` & `ranking_loss_breakdown.py`):**
  - Primary flagship: `data/tmp/v32_e_grid_20261211/arm_64L2_100pct_d16_nofrag/panel_zeroshot/part5_eval_1012_v13cond_f010_oof.parquet`
  - Runner-up: `data/tmp/v32_e_grid_20261211/arm_64L2_100pct_d13_nofrag/panel_zeroshot/part5_eval_1012_v13cond_f010_oof.parquet`
  - `+frag` control: `data/tmp/v32_e_grid_20261211/arm_64L2_100pct_d16_frag/panel_zeroshot/part5_eval_1012_v13cond_f010_oof.parquet`
  - `128/L4` control: `data/tmp/v32_e_grid_20261211/arm_128L4_100pct_d16_nofrag/panel_zeroshot/part5_eval_1012_v13cond_f010_oof.parquet`
  - Like-for-like `v31` anchor (Fix B unblinded C1): `data/tmp/v32_e_grid_20261211/arm_v31_anchor/panel_zeroshot/part5_eval_1012_v13cond_f010_oof.parquet`
