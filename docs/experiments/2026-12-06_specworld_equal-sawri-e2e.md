---
date: 2026-12-06
line: specworld
arm: equal-sawri-e2e
status: completed
topics: decision-layer-2q, inverse, writer, c3-absent-truth, shortcut-leakage, release
result: "100% Equal-Evidence E2E-v10.2 + E2E-v2 FP16 Stage-A scoring across all 382,795 rows on all 5 slates (w1 262,473 / h1 14,784 / np500 48,000 / sg_right 28,763 / sg_perm 28,775; mlq 33635, 824.76 s, 8.11 GiB peak VRAM, 4.39 GiB peak anon, 0 NaNs, 100.0% sg_perm vs sg_right diff, max_scans_per_bag=16 [sg_perm 63/500 capped], Pearson r=0.999983 / med 0.0091 on sg_right 20q parity): post-fix DB-anchor-deduped SA_wri coalesce (`coalesce_sawri`, mlq 33642, 267 s, 2.90 GB anon; 0.0 ULP parity with mlq 33640) improves BMG 0.74868->0.74913 (+0.00045), W1_All 0.75755->0.76112 (+0.00357, NEW ALL-TIME RECORD; +0.02041 vs v13), W1 C3 0.60364->0.60835 (+0.00471, NEW ALL-TIME RECORD), W1 C2 0.87007, W1 C1 0.87308, H1 0.55076->0.55852 (+0.00776, DB u_phys 0.67016), and NP500 0.79882->0.80006 (+0.00124, DB u_full 0.83997), with sub-slice dips on W1_EnvNP (0.88760->0.87681), EnvNP_DB (0.96010->0.95272), and C3/np (0.77323->0.75706); protocol_panel vs .526 v8: raw W1_2750 0.75724 (+0.02189), all_instruments host_med +0.01199 [-0.00259,+0.02752] / placeholder +0.02176 [+0.00587,+0.03828], timstof_only host_med +0.00953 [-0.01443,+0.03537] (panel_gate_pass=false); SwapGuard 3/3 PASS (term_perm 0.07754 <= 0.095, common_rho 0.04860, perm_c1_fp 0, db_perm 0.09458 <= 0.100, u_phys_perm 0.09221 <= 0.100). Full-StageA coalesce (mlq 33636) sets H1 0.58479 (+0.03403, DB u_phys 0.67604) but drops NP500 to 0.76829 (-0.03053) because filling DB decoys + SA_edit lowers FitGateV2 qmean on NP500 (fg_eff 0.770 vs 0.964). 55/55 pytest + ruff + records check clean."
---

## 2026-12-06: equal-sawri-e2e (specworld)

### Question
Does scoring `E2E-v10.2` (`runs/isoformer/e2e-v10-2-cascade-s3perm/ema_fixed.pt`, sha256 `ec1d899a...`) and `E2E-v2` (`runs/isoformer/e2e_v2_10x_zeroce/best.pt`, sha256 `2e3d231a...`) across 100.0% of Stage-A (`DB + SA_edit + SA_wri`, 382,795 rows across `w1`, `h1`, `np500`, `sg_right`, `sg_perm` using registered `table_perm/queries.parquet` sha256 `cab797b9...`) close the remaining `0.0%` `E2E` coverage gap on `SA_wri` and improve `Issuer v2.3` (`su33 + sdelta_v2 + C1 v5`) across `W1`, `H1`, `NP500`, `BMG`, and `protocol_panel` while passing all 3 SwapGuard gates?

### Pre-Run Compute & Memory Budget
- **20-query parity check (`mlq 33633`, `gpuscope --mem 10G --vram 14`):** `sg_right` (1,268 rows, `max_k=64`) + `w1` (420 rows). Measured: `E2E-v2` `1.54 s` (`823 rows/s`), `E2E-v10.2` `7.18 s` (cold load + score), peak VRAM `2.19 GiB`, peak anon `3.21 GiB`.
- **CPU prep (`mlq 33634`, `cpujob --mem 12G --threads 4`):** Pack all 382,795 Stage-A rows + CountFP sidecars across all 5 slates reusing `mol_cache`. Measured: `154 s`, `0` dropped rows, peak anon `3.23 GiB`.
- **GPU FP16 scoring (`mlq 33635`, `gpuscope --mem 10G --vram 14`, `--vram 14G`, `--time-limit 35m`):** Analytic estimate `~14-20 min` for both `E2E-v10.2` and `E2E-v2` (`tta_mode=None`, intact `K <= 96` comparative units, `--no-compile-iso --max-units 2`). Measured: **`824.76 s` (13.7 min)** total across all 5 slates (`w1`: 223.8s + 208.7s; `h1`: 29.2s + 22.9s; `np500`: 75.2s + 67.8s; `sg_right`: 42.6s + 36.6s; `sg_perm`: 43.2s + 35.1s), peak VRAM `8.113 GiB`, peak anon `4.39 GiB`.
- **Issuer v2.3 CPU evals (`mlq 33636`, `33637`, `33639`, `33640`, `cpujob --mem 10G --threads 4`):** `279–282 s` each, `2.88–3.25 GiB` peak anon.

### Parity & Provenance Verification
- Export: `data/tmp/equal_sawri_e2e_20261206/export/{w1,h1,np500,sg_right,sg_perm}.parquet` + fail-closed `provenance.json`.
- **Coverage:** `382,795 / 382,795` finite rows (`0` NaNs) for both `e2e_v10_eq_score` and `e2e_v2_eq_score`.
- **SwapGuard donor check (`sg_perm` vs `sg_right`):** `9,630 / 9,630` (`100.00%`, `diff_frac = 1.0`) differ on BOTH `e2e_v10_eq_score` and `e2e_v2_eq_score`.
- **20-query DB cross-check (`data/tmp/equal_sawri_e2e_20261206/parity_check/parity_report.json`):**
  - `sg_right` `E2E-v10.2` FP16 vs existing BF16 `np500-table-k64`: `Pearson r = 0.999983`, `med_abs_diff = 0.0091` (pure FP16 vs BF16 rounding).
  - `sg_right` `E2E-v2` stock vs existing `fast_v1`: `Pearson r = 0.999618`, `med_abs_diff = 0.1796`.

### Results (Strict 5-Fold W1 OOF + Blind Panels + 3-Gate SwapGuard + `protocol_panel` vs `.526` `v8`)

Baseline (`su33 + sdelta_v2 + C1 v5`): `BMG 0.74868`, `W1_All 0.75755`, `W1 C3 0.60364`, `H1 0.55076`, `NP500 0.79882`, `timsTOF +0.01371`.

| Arm (`e2e_eq_mode`) | mlq | BMG | W1_All | W1 C3 | H1 (DB u_phys) | NP500 (DB u_full) | SG term / db / phys | raw W1_2750 vs .526 v8 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `su33+sdelta_v2` baseline | — | `0.74868` | `0.75755` | `0.60364` | `0.55076` | `0.79882` | PASS | — |
| `coalesce` (all missing) | 33636 | `0.74348` (`-0.00520`) | `0.75067` (`-0.00688`) | `0.59645` (`-0.00719`) | **`0.58479`** (`+0.03403`, `0.67604`) | `0.76829` (`-0.03053`, `0.83440`) | `0.07554 / 0.09297 / 0.09272` PASS | `0.74684` (`+0.01149`) |
| `substitute` (replace Stage-A) | 33637 | `0.72506` (`-0.02362`) | `0.74118` (`-0.01637`) | `0.57418` (`-0.02946`) | `0.57434` (`+0.02358`, `0.66894`) | `0.75472` (`-0.04410`, `0.83044`) | `0.07781 / 0.08695 / 0.08658` PASS | `0.73741` (`+0.00206`) |
| `coalesce_anchored` (DB-shifted) | 33639 | `0.74049` (`-0.00819`) | `0.75304` (`-0.00451`) | `0.59838` (`-0.00526`) | `0.57259` (`+0.02183`, `0.66696`) | `0.76403` (`-0.03479`, `0.83241`) | `0.07501 / 0.09308 / 0.09283` PASS | `0.74921` (`+0.01385`) |
| **`coalesce_sawri`** (DB-shifted `SA_wri`) | **33640** | **`0.74913`** (`+0.00045`) | **`0.76112`** (`+0.00357`) | **`0.60835`** (`+0.00471`) | **`0.55852`** (`+0.00776`, `0.67016`) | **`0.80006`** (`+0.00124`, `0.83997`) | **`0.07754 / 0.09458 / 0.09221` PASS** | **`0.75724` (`+0.02189`)** |

#### Official `scripts.kaggle.protocol_panel` vs exact `.526` `v8` (`coalesce_sawri`, `mlq 33640`)
- `raw_W1_2750`: `0.75724` (`+0.02189` vs `.526` `v8`).
- `all_instruments`: `host_med = +0.01199 [-0.00259, +0.02752]`, `placeholder = +0.02176 [+0.00587, +0.03828]`, `panel_gate_pass = false`.
- `timstof_only`: `host_med = +0.00953 [-0.01443, +0.03537]`, `placeholder = +0.01943 [-0.00309, +0.04345]`, `panel_gate_pass = false`.

### Diagnosis of `coalesce` vs `coalesce_sawri`
1. **Why `coalesce` jumped `H1` by `+0.03403` (`0.58479`, `H1 DB u_phys = 0.67604`) while dropping `NP500` by `-0.03053` (`0.76829`):**
   - Previously on `np500_enriched.parquet`, only `4,617 / 16,225` (28.5%) top DB rows and `0 / 31,775` `SA_edit` rows had finite `e2e_score`. Filling all low-ranked DB decoys and `SA_edit` rows lowered `FitGateV2`'s `qmean(abs_e2e_v10)` sensor on `NP500`, pushing `mean_fg_eff` down to `0.770` (costing `-0.030` on `NP500` DB while helping `H1` where `u_phys > u_full`).
   - Additionally, unaligned `coalesce` introduced a `+2.62` mean (`p90 = +12.70`) logit gauge offset on `np500` between existing DB `e2e_score` and newly filled rows.
2. **Why `coalesce_sawri` (DB-anchor-shifted `SA_wri` fill) wins everywhere:**
   - Filling `SA_wri` with per-query DB-anchor-shifted `e2e_v10_eq_score` and `e2e_v2_eq_score` gives `SA_wri` 100% `E2E-v10.2 + E2E-v2` coverage on the exact DB logit gauge while leaving `FitGateV2`'s DB/`SA_edit` sensors untouched (`fg_eff = 0.9635` on W1, `NP500 = 0.80006`).
   - Result: simultaneous gains on **BMG (`+0.00045`), W1_All (`+0.00357`, `0.76112`), W1 C3 (`+0.00471`, `0.60835`), H1 (`+0.00776`, `0.55852`, DB `u_phys 0.67016`), NP500 (`+0.00124`, `0.80006`, DB `u_full 0.83997`)**, and strict 3/3 SwapGuard PASS (`0.07754 / 0.09458 / 0.09221`, `perm_c1_fp = 0`).

### Verification
- `pytest -q tests/test_clean_slim_stack_issuer.py`: 53/53 passed.
- `ruff check`: clean on all modified/added files.
- `python -m casmi.records check`: clean.

### 2026-12-06 Round-2 Audit & Post-Fix Verification (P1 #1–#3)
1. **Honest sub-slice accounting (correction to "every panel" phrasing):** Alongside the headline gains on `BMG` (`0.74868 -> 0.74913`, `+0.00045`), `W1_All` (`0.75755 -> 0.76112`, `+0.00357`), `W1_C3` (`0.60364 -> 0.60835`, `+0.00471`), `W1_C2` (`0.87007`), `W1_C1` (`0.87308`), `H1` (`0.55076 -> 0.55852`, `+0.00776`), and `NP500` (`0.79882 -> 0.80006`, `+0.00124`), `coalesce_sawri` shows sub-slice dips vs the `su33 + sdelta_v2` baseline on `W1_EnvNP` (`0.88760 -> 0.87681`, `-0.01079`), `W1_EnvNP_DB` (`0.96010 -> 0.95272`, `-0.00738`), and `W1_C3/np` (`0.77323 -> 0.75706`, `-0.01617`).
2. **Provenance binding (P1 #1):** Recorded `max_scans_per_bag = 16`, per-slate capped bag counts (`w1: 0`, `h1: 44`, `np500: 62`, `sg_right: 62`, `sg_perm: 63/500`), and `sg_perm_packed_scan_set_sha256` (`d7fbd3b0c0a54d4a28544521497b4613e450e2b2119e687e6255fd8775574b99`) in `data/tmp/equal_sawri_e2e_20261206/export/provenance.json` and `score_equal_sawri_e2e.py`, and added fail-closed `_verify_e2e_eq_provenance` SHA-256 verification of all 5 live `export/*.parquet` files in `train_eval_clean_slim_issuer.py`.
3. **Canonical DB-anchor dedup & strict `SA_wri`-only fill (P1 #2):** Deduplicated DB anchors by canonical `(qid, metric_key)` before computing median shift in `_apply_e2e_eq` (exact `0.0 ULP` invariance to duplicate DB rows) and restricted missing-legacy-column fills under `coalesce_sawri` strictly to `SA_wri` rows. Added 2 regression tests (`55/55` pytest passing).
4. **Post-fix `coalesce_sawri` parity eval (`mlq 33642`, `267 s`, `2.90 GB` anon, `data/tmp/equal_sawri_e2e_20261206/eval_coalesce_sawri_postfix/eval_report.json`):** Exact 5-decimal-place match to `mlq 33640` (`BMG 0.74913`, `W1_All 0.76112`, `W1_C3 0.60835`, `W1_EnvNP 0.87681`, `W1_EnvNP_DB 0.95272`, `H1 0.55852`, `NP500 0.80006`, SwapGuard `0.07754 / 0.09458 / 0.09221`, `perm_c1_fp = 0`). `55/55 pytest`, `ruff check`, and `python -m casmi.records check` all clean.
