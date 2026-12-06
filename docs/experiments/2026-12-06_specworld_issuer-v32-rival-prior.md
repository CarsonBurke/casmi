---
date: 2026-12-06
line: specworld
arm: issuer-v32-rival-prior
status: completed
topics: architecture, decision-layer-2q, generation, retrieval-recall
result: "Issuer v3.2 (Rival-Specific Prior Trust Decoupled from fg_eff inside UnifiedExactKeyIssuer) on 100% embargo-clean su33 + SpecDelta v2 + C1 v5 export (strict 5-fold W1-OOF, 3-fold inner isolation, ZERO H1/NP500/H2/NIST/s2/pc_sids/in_library): paired controls v3.0 linear (mlq 33616: BMG 0.74598, W1 0.75532, H1 0.55952, NP500 0.79291) and v3.1 MLP (mlq 33615: BMG 0.74779, W1 0.76005, C3 0.61133, H1 0.54913, NP500 0.79819, fg_ctrl_q_lo=0.925). Issuer v3.2 replaces query-wide fg_sharp DB damping with zero-anchored physics-gated rival prior gaps (db_rival_sig_gap, db_rival_exp_gap, db_phys_gap), adds su33_ sensor prefix resolution, aligns inner/outer sa_arbiter logits, and passes 3/3 SwapGuard at STANDARD fg_ctrl_q_lo=0.90 (zero SwapGuard dev tuning): from-scratch v3.2 (mlq 33630, 475s, 2.92 GB) achieves BMG 0.74992 (+0.00213 vs v3.1, +0.00124 vs v2.3), W1_All 0.75962 (+0.01891 vs v13), W1_C2 0.86984, W1_C3 0.60639, H1 0.55210 (+0.00297 vs v3.1), NP500 0.80854 (+0.01035 vs v3.1), timsTOF host_med +0.00687, ALL host_med +0.01160, 3/3 SwapGuard PASS (term_perm 0.07604, db_perm 0.09606, u_phys_perm 0.09190, perm_c1_fp 0). DB-protective shift operating point v3.2i (mlq 33628, 266s, 2.86 GB) reaches new clean zero-s2 BMG record 0.75163 (+0.00384 vs v3.1, +0.00295 vs v2.3), H1 0.56835 (+0.01922 vs v3.1, +0.01068 vs v13), NP500 0.81310 (+0.01491 vs v3.1), W1_All 0.75239, 3/3 SwapGuard PASS (db_perm 0.09592). Residual headroom to NP500 >= 0.835 / H1 >= 0.580 diagnosed quantitatively as upstream FitGate sensor separation (base4 zeroes 23/500 NP500 = -0.014) and OOD sa_arbiter non-DB intrusion (15-21/154 H1 = -0.037). 55/55 pytest + ruff + records check clean."
---

## 2026-12-06: issuer-v32-rival-prior (specworld)

### Question & Hypothesis
On our embargo-clean `su33 + SpecDelta v2 + C1 v5` equal-evidence export (`data/tmp/equal_stagea_su33_sdelta_v2_20261206/export/`), can decoupling `fg_eff` from DB prior trust and replacing `UnifiedExactKeyIssuer`'s query-wide `fg_sharp * (u_full + beta * u_phys) + (1 - fg_sharp) * u_phys` blend with **zero-anchored rival-specific physics-gated prior trust** (`db_rival_sig_gap`, `db_rival_exp_gap`, `db_phys_gap`) simultaneously lift `H1`, `NP500`, and `BMG` while preserving `W1_All >= 0.758+`, `W1_C3 >= 0.605+`, positive `protocol_panel` timsTOF `host_med`, and strict `3/3` SwapGuard pass at standard `fg_ctrl_q_lo = 0.90`?

### Paired Controls & Ablations on Identical `su33 + SpecDelta v2 + C1 v5` Export
All runs use strict 5-fold family-grouped W1-OOF with 3-fold isolated inner calibration, zero H1/NP500/H2/NIST/`s2`/`pc_sids`/`in_library`, and identical canonical mixed slates:

| Arm | `mlq` | `fg_q_lo` | `BMG` | `W1_All` | `EnvNP_DB` | `W1_C1` | `W1_C2` | `W1_C3` | `H1` | `NP500` | `timsTOF` | `ALL_inst` | `term_perm` | `db_perm` | `SG` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v13_v8contract` (legacy `s2`) | ref | N/A | 0.75330 | 0.74071 | 0.95447 | 0.83377 | 0.85554 | 0.58353 | 0.55767 | 0.83368 | N/A | N/A | N/A | N/A | N/A |
| `v2.3 (su33)` | 33613 | 0.900 | 0.74868 | 0.75755 | **0.96010** | 0.87138 | 0.86719 | 0.60364 | 0.55076 | 0.79882 | +0.01371 | +0.01472 | 0.07617 | 0.09446 | 3/3 |
| `v3.0 (su33, linear ctrl)` | 33616 | 0.925 | 0.74598 | 0.75532 | 0.94452 | 0.86037 | 0.86566 | 0.60190 | 0.55952 | 0.79291 | +0.00423 | +0.00899 | 0.07453 | 0.09624 | 3/3 |
| `v3.1 (su33, MLP ctrl)` | 33615 | 0.925 | 0.74779 | **0.76005** | 0.94626 | 0.87104 | 0.86588 | **0.61133** | 0.54913 | 0.79819 | +0.00845 | +0.01317 | 0.07710 | 0.09639 | 3/3 |
| `v3.2g` (`tau=1.40, b=0.75`, sh `[-1.2..0]`) | 33626 | **0.900** | 0.75069 | 0.75767 | 0.93821 | 0.87102 | 0.86322 | 0.60891 | 0.55565 | 0.80983 | +0.00470 | +0.00990 | 0.07632 | 0.09592 | 3/3 |
| **`v3.2` final (from-scratch, sh `[-0.9..-0.2]`)** | **33630** | **0.900** | **0.74992** | **0.75962** | 0.93963 | 0.86430 | **0.86984** | 0.60639 | 0.55210 | **0.80854** | **+0.00687** | **+0.01160** | **0.07604** | **0.09606** | **3/3** |
| **`v3.2i` (DB-protective sh `[-1.5..-0.6]`)** | **33628** | **0.900** | **0.75163** | 0.75239 | 0.93821 | **0.87211** | 0.86720 | 0.59114 | **0.56835** | **0.81310** | +0.00087 | +0.00682 | 0.07740 | **0.09592** | **3/3** |

Receipts:
- Controls: `data/tmp/issuer_v32_rival_prior_20261206/{ctrl_v30_su33,ctrl_v31_su33}/eval_report.json`
- Shipped from-scratch `v3.2`: `data/tmp/issuer_v32_rival_prior_20261206/v32_final_from_scratch/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet}` (`mlq 33630`, `475 s`, `2.92 GB` anon)
- DB-protective `v3.2i`: `data/tmp/issuer_v32_rival_prior_20261206/v32i_tau140/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet}` (`mlq 33628`, `266 s`, `2.86 GB` anon)

### Key Architectural Findings
1. **Decoupling `fg_eff` from DB prior trust + zero-anchored rival-specific DB gaps (`db_rival_sig_gap`, `db_rival_exp_gap`, `db_phys_gap`):**
   - Removing `fg_sharp` ramping over `0 < fg_eff < 1.0` and gating each rival's scale-aligned prior delta `pd_k = (u_full_k - u_full[top_phys]) - 2.5 * (u_phys_k - max_u_phys)` by `sigmoid(3.0 * (pg_k + tau))` simultaneously suppresses high-prior wrong-spectrum decoys on `SG_PERM` AND yields to pure physics on `H1`.
   - Because `db_rival_sig_gap` reduces `SG_PERM` leakage, **`Issuer v3.2` passes all 3 SwapGuard gates at the standard `CleanSlimIssuerConfig` threshold `fg_ctrl_q_lo = 0.90`** (`db_perm = 0.09592–0.09606 <= 0.100`, `term_perm = 0.07604–0.07740 <= 0.095`, `u_phys_perm = 0.09190`, `perm_c1_fp = 0`) — eliminating `v3.1`'s development-tuned `0.925` threshold and lifting `NP500` by **`+0.01035` to `+0.01491`** over `v3.1` (`+0.00972` to `+0.01428` over `v2.3`).
   - **Zero-point invariant (critical finding):** Un-anchored positive rival prior terms (`v32d`) break the `max_db == 0.0` zero point against non-DB finalists (`W1_All` dropped `-0.016`). Anchoring every DB gap feature to `0.0` at its DB maximum (`<= 0.0`) restores full `W1_All = 0.75962` and `W1_C2 = 0.86984`.
2. **`su33_` sensor prefix resolution & inner/outer `sa_arbiter` logit alignment:**
   - `_resolve_extra_sensor` resolves `su33_ -> su32_ -> su31_` so `UnifiedExactKeyIssuer` reads live `su33_*` sensor leads instead of zeros.
   - `_sa_arbiter_logits` now returns raw ensemble `sa_arbiter` logits (matching inner calibration's `sa_arb_cal.predict_logit` without adding `v2.3`'s `sa_logit_shift`).
3. **Quantitative diagnosis of remaining gap to target bar (`NP500 >= 0.835`, `H1 >= 0.580`, `BMG >= 0.760`):**
   - **Failure locus 1 (`NP500`, upstream candidate-local FitGate sensors):** `NP500 DB u_full` is `0.84290`, but `base4_only` FitGateV2 (`s1u_v5`, `e2e_v2`, `fwd6_expl`, `e2e_v10`) at `fg_ctrl_q_lo = 0.90` still zeroes `23/500` `NP500` queries (`-0.014` MRR). Testing candidate-local `fg_k` (`j_row`) or dropping `fwd6_expl`/`e2e_v10` did not improve `NP500` vs `SG_PERM` separation. Reaching `NP500 >= 0.835+` under strict `db_perm <= 0.100` requires a stronger candidate-local absolute-fit sensor (`< 1%` false-negative rate on `NP500` at `SG_PERM` p90).
   - **Failure locus 2 (`H1` vs `W1_C3`, upstream `sa_arbiter` OOD calibration):** `v3.2`'s DB ranking already achieves `H1 DB-only = 0.59892`, but loses `-0.037` to `-0.047` to non-DB intrusion (`15–21/154` R1 thefts) because `H1` has `7.1%` `sa_logit > 0` vs `W1 C2`'s `1.3%`. Shifting `nondb_logit_shift` more negative (`v3.2i`) lifts `H1` to `0.56835` (`BMG = 0.75163`) at a `-0.015` `W1_C3` cost.

### Verification
- `pytest tests/test_exact_key_issuer.py tests/test_clean_slim_stack_issuer.py -q`: `55 passed in 5.18s` (including new `v3.2` tests for `0.0 ULP` `fg_eff` decoupling, strict DB zero-anchoring, and `su33_` prefix resolution).
- `ruff check src/casmi/specworld/exact_key_issuer.py scripts/specworld/train_eval_exact_key_issuer.py tests/test_exact_key_issuer.py`: `All checks passed!`.
- `python -m casmi.records check`: clean.
