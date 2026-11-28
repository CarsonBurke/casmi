---
date: 2026-11-27
line: writer-analog
arm: joint-treecross-v8b-c3-verifier
status: completed
result: "Joint {Novel C3 U DB Top-5} Comparative Verifier (TreeCross-v8b-rag + Forward-v4.0 + 15ppm differential absent-ion disproof, ZERO Omni V4, ZERO E2E novel, 20% S2-native router) beats served Omni V4 + V7Placement on strict 5-fold family-OOF W1: disj_1713 .69929->.70653 (+0.00724, vs Omni+E2E .70117 +0.00536), strictly copy-free disj_no_c3copy (n=1,692) .70593->.71205 (+0.00612, CI95 [+0.00178,+0.01084] SIG+, vs Omni+E2E +0.00426), W1_strict .71928->.72379 (+0.00452), Cand#1 75.8%->79.5%, Slot-1 155->170, PP_dmg -9.65->-7.83 (-18.9%), 0 C1/C2 top-20 evictions. Zero-shot leak-free NP500: diff_unm lifts Forward-v4 within-pool Top-1 +3.96pp (48.02%->51.98%, MRR .6440->.6679; z(TC-rag)+z(Fwd-diff3) 53.11%, MRR .6852); 1,000 disjoint 20%-PA splits (blind v5+v4 router, 0% NP500 fitting) W1-transferred JOINT-RAG [r2] dMRR +0.00571 (win 89.8%, vs 0-param Slot-2 writer_v5 +0.00071), FWD-ONLY [r2] +0.00690 (win 94.5%). Caught & fixed SM75 T4 hardcoded BF16 bmm crash in TreeCross FragTreePairBias; 100q FP16 bench 4.27s TC (0.73G VRAM) + 8.57s Fwd+diff (2.02G VRAM) -> ~9-14m 400q 1x T4 (~4-5x faster than Omni V4). H2 strictly sealed."
topics:
  - c3-absent-truth
  - forward-model
  - inverse
  - architecture
  - kaggle-serving
  - decision-layer-2q
---

## 2026-11-27: joint-treecross-v8b-c3-verifier (writer-analog)

### Question & Prior Evidence (`records find` Audit)
Prior records checked:
- `2026-11-27_writer-analog_c3-conversion-autopsy.md`: proved that unanchored pointwise `Omni V4` is our `#2` C3 conversion bottleneck (`57/57 = 100%` of W1 `k16_3eng` misses are same-formula regioisomers; unanchored `omni_top` AUROC `0.7837` vs DB-anchored `Forward-v4.0` `fu3` gap AUROC `0.9333`), and identified the generative-decoy FP trap.
- `2026-11-27_writer-analog_s2-native-c3-router-replay.md`: proved zero-parameter S2-native per-Dalton router lifts exact OOF W1 20%-prefix `k16_3eng` to `disj .69929` (`omni_only r1`) / `.70117` (`verifier r1`).
- `2026-11-27_treecross-v8_v8-comp-warmstart.md`: promoted `TreeCross-v8b-rag` (`runs/treecross/v8b-rag/ema_fixed.pt`) with same-formula `PeakCompHead` + `FormulaCandComparativeBlock` + full-bag `LibraryDonorReadout`.

### Method & Implementation
- Reusable library module: `src/casmi/aligned/c3_joint_verifier.py` (6/6 unit tests green in `tests/test_c3_joint_verifier.py`):
  1. `pack_joint_molecules`: packs `{Novel C3 (k16_3eng) U DB Top-5}` via shared persistent `mol_cache()` + `pack_store` + `build_fp_sidecar`.
  2. `extend_sidecar_for_candidates`: reuses Stage-2 `LibrarySidecar` query/donor/peak arrays zero-copy and computes exact `(candidate_keys, pair, same_key, same_metric_key)` via `morgan_cache()`. Bit-exact parity verified on 200 DB rows on BOTH W1 and NP500 (`pair_max_abs_err = 0.0`, `same_key_exact = True`, `same_mk_exact = True`).
  3. `score_joint_forward_with_diff_absent` + `differential_absent_disproof`: single `Forward-v4.0` pass (pluggable for `DiffFrag-v3`) emitting exact `15 ppm` absent-ion features (`ion_mass_total = [1.00000, 1.00000]` across all 28,457 rows) PLUS cross-candidate **differential absent-ion disproof** (`diff_unm_sum`: unmatched cleavage mass unique to candidate `i` over same-formula rivals, canceling common-mode forward/CE errors; `diff_unm_vs_db`, `db1_avoided_unm`).
  4. `compute_joint_verifier_features`: DB-anchored comparative margins (`tc_rag_gap_dbmax`, `fwd_fu3_gap_dbmax`, `diff_unm_net`) and unified `{Novel U DB5}` softmax posteriors (`tc_rag_joint_p`, `fwd_fu3_joint_p`).
- **T4 SM75 Production Bug Fixed:** Red-team audit caught hardcoded `torch.bfloat16` `bmm` in `FragTreePairBias.forward` (`src/casmi/treecross/model.py:432`), which would crash on Kaggle Tesla T4 (SM75). Fixed to use `amp_dtype(frag_mask.device)` (`torch.float16` on SM75, exact integer overlap `<= 96`), guarded by unit test `test_frag_tree_pair_bias_avoids_hardcoded_bf16`.

### Compute Runs & Actuals
- CPU prep (`mlq 27985`, `cpujob`, 4 CPUs): `56.9 s` wall, `2.97 GB` peak anon (W1 `10,328` rows packed in `9.5 s` + sidecar `11.3 s`; NP500 `9,123+9,006` rows packed in `23.9 s` + sidecar `9.7 s`; warm local caches).
- GPU scoring (`mlq 27999`, 5090, `--memory 5G --vram 4G --cpus 2`, Priority 2): `356.5 s` wall (`3.22 GB` peak anon, `1.81 GiB` TC VRAM, `2.02 GiB` Fwd VRAM), scoring W1 Joint + W1 Unanchored + NP500 PA Joint + NP500 PP Joint + NP500 Unanchored + 100q FP16 rehearsal.
- Clean eval (`mlq 28011`, `28041`): `11-13 s` CPU, `1.08 GB` peak anon.
- Artifacts: `data/tmp/writer_analog_20261124/joint_verifier_20261127/{w1_joint_scored.parquet,np500_pa_joint_scored.parquet,np500_pp_joint_scored.parquet,joint_score_summary.json,joint_verifier_eval_report.json,clean_verified_report.json}`.

### Mechanistic Findings

#### 1. Joint `{Novel U DB5}` vs Unanchored `{Novel}` (W1 `n=244` PA reached; NP500 `n=177` PA reached)
- **W1 within-pool novel Top-1 / MRR:**
  - `Omni V4` (incumbent): `59.43% / .7613`; `E2E v7`: `58.61% / .7504`; `draw_count`: `70.08% / .8061`.
  - `TC-v8b-norag`: Unanchored `31.56% / .5422` -> **Joint `{Novel U DB5}` `35.66% (+4.10pp) / .5699 (+0.0277)`**.
  - `TC-v8b-rag`: Unanchored `58.20% / .7330` -> **Joint `{Novel U DB5}` `59.43% (+1.23pp) / .7431 (+0.0101)`**.
  - `Forward-v4.0`: `ll` `60.25% / .7601` -> `fu3 (-3*unm)` `62.70% / .7791` -> `diff3 (-3*diff_unm)` `61.48% / .7714`.
  - **`z(TC-v8b-rag) + z(Fwd-fu3)`**: **`66.39% (+6.96pp vs Omni V4) / .7911`**; `+ z(v5)` hits **`68.85% / .8137`** (beating `draw_count` MRR `.8061`).
- **W1 cross-boundary PA_in_pool (`244`) vs PP_strong (`184`) AUROC:**
  - Unanchored `tc_unanch_rag_top` = `0.4170` (unusable due to per-bag logit shift); `omni_top` = `0.7968`.
  - **DB-anchored Joint:** `tc_rag_gap_dbmax` = **`0.8544` (+0.4374!)**, `novel_mass_tc_rag` = **`0.8628`**, `fwd_fu3_gap_dbmax` = **`0.9051`**, zero-param `pct(tc_rag_gap_dbmax)+pct(fwd_fu3_gap_dbmax)+pct(v5_gap_max)` = **`0.9501` (+0.1533 over Omni V4!)**.
- **Zero-shot NP500 within-pool novel Top-1 / MRR (`n=177`):**
  - `v5_canon` `33.90% / .5056`; `v4_canon` `40.11% / .5321`; `TC-v8b-rag` `44.63% / .6255`.
  - `Forward-v4.0 ll` `48.02% / .6436` -> `fu3` `48.02% / .6440 (+0.00pp)` -> **`diff3 (-3*diff_unm)` `51.98% (+3.96pp!) / .6679 (+0.0239)`**! Canceling common-mode unmatched ions shared across same-formula rivals delivers a +3.96 pp zero-shot jump on natural products!
  - **`z(TC-rag) + z(Fwd-diff3)`**: **`53.11% (+5.09pp over Fwd-ll) / .6852`** (all-time record on NP500 `k16_3eng`).
- **NP500 Generative-Decoy FP Trap (`DB_rank1 == truth`, `n=273`):**
  - `Forward-v4.0 fu3 (decoy > DB1)` = `39.19%` (`med_gap = -0.1449`); `TC-v8b-norag JOINT` = `59.34%`; `TC-v8b-rag JOINT` = `53.48%` (`med_gap = +0.1170`).
  - Why: `TreeCross-v8b-rag` was trained on DB bags without writer-generated same-formula hard negatives, so 14 near-truth writer decoys shift `PeakCompHead`/`FormulaCandComparativeBlock` stats and suffer extreme-value bias. Combining `AND-Gate (TC-rag>DB5 & Fwd>DB5)` cuts PP FPs **4x** (`211 -> 45/500`) while retaining `84%` of `Fwd` PA Slot-1 hits.

#### 2. Strict 5-Fold Family-OOF W1 Head-to-Head (20% S2-Native Router, `K=549`, Exact Tied-Shelf `ranks[]`)
Red-team audit (`a4c3940a`) noted that `frontier_w1_bags.parquet`'s `any_candidate_identity_donor` only checked DB candidates, missing 21 `disj_1713` PA queries (8 reached novel truths) whose `w1-r25` sidecar has an `exact_eligible=True` cross-library donor (`+0.00120` on `disj_1713`). We therefore report BOTH `disj_1713` AND strictly copy-free `disj_no_c3copy` (`n=1,692`, deduplicated DB5):

| Arm (`k16_3eng`, 20% S2-native router) | Cand#1 PA | Slot-1 (Prec) | PP dmg | Ev20 | W1 `disj_1713` | W1 `disj_no_c3copy` (CI95 vs CTRL-A) | W1 `strict_2736` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CTRL-A: `Omni V4` (served) `[r1]`** | 185/244 (75.8%) | 155/225 (68.9%) | -9.65 | 0 | 0.69929 | 0.70593 (ref) | 0.71928 |
| **CTRL-B: `Omni V4 + E2E` `[r1]`** | 186/244 (76.2%) | 162/231 (70.1%) | -10.28 | 0 | 0.70117 (+0.00188) | 0.70779 (+0.00186 [-.00033,+.00407]) | 0.72056 (+0.00129) |
| **ABL-1: `TC-v8b-rag` UNANCHORED `[r1]`** | 176/244 (72.1%) | 149/226 (65.9%) | -7.63 | 0 | 0.69746 (-0.00183) | — | 0.71780 (-0.00147) |
| **FWD-ONLY: `Fwd-v4 diff3+fu3` `[r1]`** | 191/244 (78.3%) | 164/238 (68.9%) | -8.05 | 0 | 0.70408 (+0.00478) | **0.71045 (+0.00452 [+.00009,+.00904] SIG+)** | 0.72228 (+0.00300) |
| **JOINT-NORAG: `TC-norag+Fwd-diff3` `[r1]`** | 190/244 (77.9%) | 162/233 (69.5%) | -7.35 | 0 | 0.70339 (+0.00409) | **0.71025 (+0.00431 [+.00016,+.00854] SIG+)** | 0.72197 (+0.00269) |
| **JOINT-RAG: `TC-rag+Fwd-diff3` `[r1]`** | **194/244 (79.5%)** | **170/244 (69.7%)** | **-7.83** | **0** | **0.70653 (+0.00724)** | **0.71205 (+0.00612 [+.00178,+.01084] SIG+)** | **0.72379 (+0.00452)** |
| **DIAG: `MAIN + E2E(novel)` `[r1]`** | 192/244 (78.7%) | 171/250 (68.4%) | -11.59 | 0 | 0.70548 (+0.00619) | — | 0.72253 (+0.00325) |

Adding `E2E(novel)` adds zero (`-0.00105` vs `JOINT-RAG`), confirming we can **delete `Omni V4` (and `E2E` novel scoring) completely** from C3 serving. Combined with the S2-native per-Dalton router (`+0.02989`), `JOINT-RAG` reaches **`W1_disj = .70653` (`+0.03713` over served legacy 20%-prefix `.66940`, and `+0.01531` ABOVE `active-v7 + 50% suffix` `.69122`)** at 20% prefix-only!

#### 3. Leak-Free 100% Zero-Shot NP500 End-to-End Replay (1,000 Disjoint 20%-PA Splits, 0% NP500 Fitting)
Red-team-cleaned protocol: fixed 1-indexed `positions(SLOTS)`, strictly blind `v5+v4` per-Dalton 20% router (`32.22/100` PA concentration vs `20.0` random; real `eval/analog_v4_24k/analog_mixed/np500_db.parquet`; zero leaky `e2e_p_abs_pa`), and full `np500-k128` DB key anti-join (`6,301` clean PA novel / `6,124` clean PP novel rows; `0` exact copy donors):
- `[0-param Slot-2] writer_v5_canon`: `dMRR = +0.00071` (`win 62.0%`)
- `[0-param Slot-2] Forward-v4.0 fu3`: `dMRR = +0.00334` (`win 91.5%`)
- `[0-param Slot-2] Forward-v4.0 diff3`: **`dMRR = +0.00373` (`win 92.8%`)**
- **W1-trained zero-shot transfer (0% NP500 params):**
  - `JOINT-RAG [r1]`: `dMRR = +0.00469` (`win 85.2%`, `PA +7.31`, `PP -4.97`, `S1 5.9 / prec 26.5%`)
  - **`JOINT-RAG [r2]`**: **`dMRR = +0.00571` (`win 89.8%`, `PA +6.82`, `PP -3.97`, `S1 5.2 / prec 26.3%`)**
  - **`FWD-ONLY [r2]`**: **`dMRR = +0.00690` (`win 94.5%`, `PA +6.50`, `PP -3.05`, `S1 5.3 / prec 27.2%`)**

### T4 Serving Cost & Remaining Gates
- **100q W1 T4-FP16 rehearsal (5090 FP16, flash/cudnn/flex disabled, `1,865` joint rows):**
  - `TreeCross-v8b-rag`: `4.27 s` (`0.73 GiB` VRAM)
  - `Forward-v4.0` + `15 ppm` absent + `diff_absent`: `7.56 s` GPU + `1.01 s` CPU (`2.02 GiB` VRAM)
  - Extrapolated 400 routed queries (`20%` of 2,000q Kaggle test set) on 1x T4 (10-15x 5090->T4 GPU factor + cold 4-CPU `pack_joint_molecules`/`extend_sidecar` ~1-2 min): **~9-14 min total** (vs ~45-60 min `Omni V4` — **~4-5x faster** and deletes the separate `Omni V4` C3 checkpoint since `TreeCross-v8b-rag` + `Forward-v4.0` are already bundled in Stage-2!).
- **Caveats / Next Engineering Gates before Kaggle Wiring:**
  1. Verify numerical FP16-vs-BF16 parity (`max_abs_err`, 0 NaNs) of `TreeCross-v8b-rag` + `Forward-v4.0` with the new SM75 `FragTreePairBias` fix, plus cold-cache 4-CPU packing time on 100-400 novel SMILES.
  2. `V7Placement`'s quadratic `risk_basis` fits `861` params/action on `439` train queries/fold -> `[r2]` transfers more safely than `[r1]` zero-shot (`+0.00571` vs `+0.00469` on NP500). Before deploying, test linear-only `risk_basis` (or `r2`) and wire `c3_joint_verifier` into `kaggle/writer/c3_v7_pipeline.py` once Lead approves.
  3. **Highest-ceiling follow-up:** Fine-tune `TreeCross-v8b` and/or `DiffFrag-v3` with **writer-generated same-formula hard negatives** to close the `53.5%` NP500 PP decoy FP gap!
- **Embargoes:** `H2` (`data/splits/h2_frozen_20261127/`) strictly untouched.
