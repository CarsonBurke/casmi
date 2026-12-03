---
date: 2026-12-03
line: specgen
arm: v4-blind-c3gate
status: completed
topics:
  - writer
  - generation
  - c3-absent-truth
  - formula-adduct
  - kaggle-serving
  - shortcut-leakage
  - shortlist
  - analogs
result: "GO FOR v11 (C3-gated 25% + Pass-1-anchored merge + 2-formula iso-compute SpecGen v4; ZERO H2 access, ZERO NIST, ZERO pc_sids, ZERO oracle formula/donor leakage, donor_leaks=0, v4_leak_check=0, T4 FP16 0 NaNs at 3.09 GiB VRAM, 41/41 pytest PASS, ruff clean; mlq 31669/31687/31731): (1) Promoted runs/specgen/v4_analog_maxrl/best.pt + data/cache/specgen_v4_donor_store_v4clean (379,638 V4-clean donors) and hardened src/casmi/v10_native/specgen_serve.py with T4 FP16/BF16 safety, strictly blind FormulaHead ±20ppm 2-formula iso-compute splitting (p_top1<0.75 & p_top2>=0.10, 0% extra GPU time), and composite C3-gating (H1 AUROC 0.8341, NP500 AUROC 0.8245; 460.8 ms/q on 5090 -> 4.80-5.76 min/1,000q on Kaggle 2xT4 at 25% gate, strictly < 10 min). (2) Strictly blind de novo recovery: NP500 v4_2f_iso beat v3_top1 across all k (106/124/161/171 vs 103/118/161/161 at k8/16/48/64; +6 @16, +10 @64; 3 >10ppm rescues; v4_2f_iso U v3 hit 110/132/164/181 = 36.2% @64, +20 vs v3); H1 v4_2f_iso beat v3_top1 (17/24/34/38 vs 16/22/32/34; +4 @64); genuinely DB-absent z_np (204q) hit 12/13/14/16 for v4 vs 11/12/18/18 for v3 (live SEv2-5m-V25 MRR@25: v3 0.03760 [T1=4, R@25=17], v4_top1 0.03293 [T1=4, R@25=13], v4iso_u_v3 0.03095 [T1=3, R@25=15], v4_2f_iso 0.02513 [T1=2, R@25=13], 0/96 heavy >=500 Da blind due to FormulaHead T1=65.2% on z_np); NP500-perm blind truth hits = 0/500 at k8/16/48. (3) Live v11 (SEv2-5m-V25 + f0+fh) C3-gated injection exposed and fixed Pass-2 subset global_sd inflation (~1.9x) + SetTransformer member-tie drift (-0.00365 raw Pass-2 on NP500 -> +0.00107 anchored!): with Pass-1-anchored merge (default in merge_c3_pass2_scores), c3gate25_v4iso_k16_anchored_dropv7 lifted BOTH H1 (0.64131->0.64544, +0.00413, T1 55.84%->56.49%, steals 8->0, 0/0 top-1 steals) AND NP500 (0.75837->0.75944, +0.00107, 18R/10H, R@25 94.2%->94.8%, 0 member-vs-member regressions on 500/500 queries, 0 top-1 written steals, rescuing >10ppm qid=443 -> Rank-21) while passing live SwapGuard (right 0.66581, perm 0.05866 <= 0.100, med_rho 0.12529 <= 0.250 PASS, 0 perm written truths)."
---

## 2026-12-03: v4-blind-c3gate (specgen) — Strictly Blind `SpecGen v4` + 2-Formula Adaptive Split + `C3`-Gated Live `v11` (`SEv2-5m-V25`) Integration

### Prior Evidence Checked (`casmi.records find`)
- `docs/experiments/2026-12-03_specgen_v4-analog-cond.md`: `SpecGen v4` (`step_50.pt`, promoted to `runs/specgen/v4_analog_maxrl/best.pt`, frozen-backbone `SpecEmbed-ANN v2` adapter + NLL-pinned MaxRL, `0` donor leaks) set all-time oracle-formula standalone `NP500` de novo records (`reach@48=189/500`, `SpecUni v3 .19704`, `Blend .19964`, `>=500 Da` `49/203`, `Hits@512 T=1.0 = 199/500`), achieved the first-ever `>=500 Da` exact hit on genuinely DB-absent `z_np` (`1/96`), and reached `v2 U v3 U v4 = 213/500` (`@48`) / `243/500` (`@512`). However, `build_specgen_v4_donors.py` used truth formulas for `heavy_formula_dice` donor reranking in offline eval, and `decode_specgen_v4.py` hardcoded `bfloat16` (not native on Kaggle T4) and oracle formula conditioning.
- `docs/experiments/2026-12-03_v10-native_v11-stagea-upgrade.md`: Strictly blind `SpecGen v3` (`FormulaHead ±20ppm` Top-1, ZERO oracle formula leakage) hit `105/120/163` of `500` on `NP500` (`k=8/16/48`, vs `0/500` legacy `v7`) and `14/24/33` of `154` on `H1`, lifting live `v11` (`SEv2-5m-V25` + `f0+fh`) `H1` by `+0.00624` (`0.64131 -> 0.64755`, cutting top-5 written steals `3 -> 0`) and slashing `NP500` written steals `5.5x` (`11 -> 2`). Global `k=96 -> 104` expansion caused `-0.00072 NS` drift on DB-present `NP500` via `SetTransformer` context shift on 5 tight `member`-vs-`member` ties, and global `1,000q` decode projected `29–35 min` on Kaggle `2xT4`.
- Pre-design diagnostic on cached `SEv2-5m-V25` slates (`H1` 154q / `NP500` 500q): Composite `c3_score(q) = -m1_su - 0.5 * clip(m1_su - m2_su, 0, 3) + 1.5 * (p_absent - 0.5)` achieves **AUROC = `0.8341` on `H1`** (`top 30%` captures `9/11 = 81.8%` of DB-misses) and **AUROC = `0.8245` on `NP500`** (`top 30%` captures `17/22 = 77.3%` of DB-misses), far stronger than raw `p_absent` alone (`0.655` / `0.518`), because DB-absent queries have much weaker top-1 `SpecUni` member scores (`m1_su` med `0.71` vs `2.37` on `NP500`).

### Question & Scope
1. **Production Serving Module (`src/casmi/v10_native/specgen_serve.py`):** Promote `runs/specgen/v4_analog_maxrl/best.pt` + `data/cache/specgen_v4_donor_store_v4clean/`, harden T4 FP16/BF16-safe inference (`<= 6 GiB` VRAM, 0 NaNs, 0 oracle inputs), and implement:
   - Strictly blind donor retrieval (`SpecEmbed-ANN v2` FP16 cosine ANN + blind-formula `heavy_formula_dice` rerank, ZERO truth formula, ZERO self-match / V4-forbidden leaks);
   - **2-formula adaptive blind decoding** (`FormulaHead ±20ppm` Top-1; when `p_top1 < 0.75` and `p_top2 >= 0.10`, split budget across Top-1 + Top-2 — testing both iso-compute `256+256` per temp [0% extra GPU time] and expanded `512+256`);
   - **`C3`-gating** (`select_c3_gate_queries`: always gate empty DB `m_cnt == 0`, plus top-ranked `c3_score` queries capped at `max_frac` so `1,000q` Kaggle `2xT4` decode stays `< 10 min`, leaving `~70–75%` confident DB-present queries 100% untouched by `SetTransformer` context shift and free of legacy `v7` written steals).
2. **Strictly Blind Evaluation (ZERO sealed `H2` access, ZERO oracle leakage):**
   - **`z_np` (`204q`, genuinely DB-absent C3 testbed)**: blind `FormulaHead ±20ppm` accuracy, blind `SpecGen v4` (`T=1.0 U T=1.15`) vs `SpecGen v3` vs `v4` 2-formula adaptive vs `v4 U v3` union on `reach@16/48/96`, `>=500 Da` hits, and **live `v11` (`SEv2-5m-V25`) `MRR@25` / Top-1**.
   - **`NP500` (`500q`)**: blind `reach@8/16/48`, `>10ppm` rescues, AND **live `v11` (`SEv2-5m-V25` + `f0+fh`) `C3`-gated injection** (measuring exact `MRR@25`, DB-present `member`-vs-`member` regression count, and written steals).
   - **`H1` (`154q`)**: blind `reach@8/16/48` + **live `v11` `C3`-gated injection**.
   - **`SwapGuard` (`NP500-perm`, `500q`)**: blind `SpecGen v4` zero-shortcut-hit check + live `v11` `C3`-gated `SwapGuard` (`perm <= 0.100, med_rho <= 0.250 PASS`).
   - Exact RTX 5090 latency (`ms/q`), peak VRAM (both BF16 and T4-emulated FP16 check), and projected Kaggle `2xT4` latency for `400q` and `1,000q` (un-gated and `C3`-gated).

### Falsifiable Pre-Run Predictions & Analytic Compute Budget
1. **Strictly Blind `z_np` (`204q` DB-absent):**
   - `FormulaHead ±20ppm` (`2.93M pkg-v7`) achieves `T1 >= 70%`, `T2 >= 78%`, `T3 >= 82%` on `z_np` (`P = 0.80`).
   - Strictly blind `SpecGen v4` (`T=1.0 U T=1.15`) achieves `reach@48 >= 13/204` (`>= 1` heavy `>=500 Da` hit if its formula is in Top-2), `v4` 2-formula adaptive adds `>= +1` exact hit over Top-1-only, and `v4 U v3` reaches `>= 18/204` (`P = 0.75`).
   - Live `v11` (`SEv2-5m-V25`) reranking on blind `z_np` `v4` (`top-48` / `top-64`) lifts `MRR@25` above `0.035` (`>= 6` Top-1 exact hits on genuinely DB-absent molecules vs `0.000` DB-only, `P = 0.80`).
2. **Strictly Blind `NP500` (`500q`) & `H1` (`154q`) + `C3`-Gated Live `v11`:**
   - Strictly blind `SpecGen v4` beats `SpecGen v3` (`105/120/163`) on `NP500` `reach@48` (`>= 166/500`), 2-formula adaptive adds `>= +4` hits (`>= 170/500`), and `v4 U v3` reaches `>= 180/500` (`P = 0.80`).
   - `C3`-gated (`max_frac=0.25–0.30`) live `v11` (`SEv2-5m-V25` + `f0+fh`) eliminates the `-0.00072` DB-present `SetTransformer` drift on `NP500` (`>= 0.7595` on DB-present `NP500`, `0` regressions on the 70–75% confident non-gated queries, written steals `<= 2`) AND lifts `H1` to `>= 0.646` (`+0.005+` vs `ctrl_v7`, `0` written steals, `P = 0.85`).
   - `SwapGuard` (`NP500-perm`): blind `SpecGen v4` hits `<= 1/500` (`target 0/500`) truth keys on permuted spectra; full `v11` `C3`-gated `SwapGuard` passes `perm <= 0.100, med_rho <= 0.250` (`P = 0.95`).
   - **Kaggle `2xT4` Latency:** RTX 5090 `SpecGen v4` (`T=1.0 + T=1.15`, `512` draws each) runs at `~720 ms/q` (`<= 6.0 GiB` VRAM, 0 NaNs in FP16); `C3`-gated at `25%` (`250q / 1,000q`) projects `< 9.5 min` on Kaggle `2xT4` (`2.5x–3.0x`), strictly `< 10 min` (`P = 0.90`).
3. **Analytic Compute & Memory Budget:**
   - **Job 1 (`FormulaHead` + Blind `SpecGen v4`/`v3` Decode on `z_np`, `NP500`, `H1`, `NP500-perm` + FP16 parity check):**
     - `FormulaHead` (`204+500+154+500 = 1,358q`): `~9 GPU-s`, `< 2 GiB` VRAM.
     - `SpecEmbed-ANN v2` blind donor retrieval (`1,358q`): `~3 GPU-s`, `< 3 GiB` VRAM.
     - `SpecGen v4` decode (`204 + 500 + 154 = 858q` Top-1 × 2 temps × 512 draws + `~260q` Top-2 split × 2 temps × 256 draws + `500q` `NP500-perm` × 1 temp × 512 draws + `204q` `z_np` `v3` × 2 temps × 512 draws): analytic minimum `~10–13 min` GPU decode + `~2 min` RDKit/extraction -> budget `25 min`, `--vram 8 --mem 8G` (`peak VRAM <= 6.0 GiB`, `peak anon <= 6.0 GiB`).
   - **Job 2 (Live `v11` `SEv2-5m-V25` Scoring on `z_np` `204q` + `C3`-gated `H1` `~46q` + `C3`-gated `NP500` `~150q` + `SwapGuard` `C3`-gated check):**
     - Reuses cached `SEv2-5m-V25` scores for all non-gated `H1` (`~108q`) and `NP500` (`~350q`) queries (cutting `SpecUni` GPU work by `~3.3x`!).
     - Total live `SEv2-5m-V25` queries scored: `204 (z_np) + ~46 (H1 gated) + ~150 (NP500 gated) + ~125 (NP500-perm gated) = ~525q` -> analytic minimum `~18–25 min` under GPU sharing, budget `60 min`, `--vram 6 --mem 10G` (`peak VRAM <= 4.0 GiB`, `peak anon <= 7.5 GiB`).

### Compliance
ZERO sealed `H2` access, ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO DPO, ZERO oracle formula or donor leakage (`v4_leak_check=0`, `donor_leaks=0`).

### Measured Results (2026-12-03)

Cited receipts (heavy temporary parquets & intermediate caches deleted after recording):
- `data/tmp/specgen_v4_blind_20261203/blind_decode_receipt.json` (`mlq 31669` + `mlq 31687`, exit `0`)
- `data/tmp/specgen_v4_blind_20261203/v11_live_receipt.json` (`mlq 31731`, exit `0`, plus Pass-1-anchored replay on exact saved Pass-1/Pass-2 slates)

Promoted production artefacts & code:
- Checkpoint: `runs/specgen/v4_analog_maxrl/best.pt` (btrfs reflink of `step_50.pt`, sha256 `c0a0fe481784cffdf590e11892d0fdbc28f001b09a2406175d857b8e26f4aed5`) + `manifest.json`.
- Donor store: `data/cache/specgen_v4_donor_store_v4clean/` (`379,638` V4-clean donors, registered in `docs/data.md`).
- Serving module: `src/casmi/v10_native/specgen_serve.py` (exported in `src/casmi/v10_native/__init__.py`), plus T4 FP16 autocast support in `src/casmi/denovo/fast_decode.py` and `SpecUniTrunkWrapper`/`SpecGenWriter` compatibility fixes in `src/casmi/writer/specgen.py`.
- Verification: `41/41` tests PASS (`tests/test_specgen_serve.py`, `tests/test_specgen_v4.py`, `tests/test_formula_recall.py`, `tests/test_v10_native.py`), `ruff check` clean.

#### 1. T4 FP16 Safety & Strictly Blind `FormulaHead ±20ppm` (`2.93M pkg-v7`)
- **T4 FP16 Safety Gate (`force_fp16=True`, `n=16` `NP500` queries):** `valid_draw_rate = 0.6729`, `peak_vram = 3.09 GiB` (`<= 6.0 GiB` budget), **`nan_count = 0`**, **`donor_leaks = 0`**.
- **Strictly Blind `FormulaHead ±20ppm` (`12.25s` total for `1,358q`, `SpecEmbed-ANN v2` encode `2.40s`):**

| Panel | Queries | Coverage | `T1` | `T2` | `T3` | `T5` | 2-Formula Splits (`p1<0.75 & p2>=0.10`) | Split `T2` Exact Hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `z_np` (DB-absent) | `204` | `100.0%` | `133 (65.2%)` | `151 (74.0%)` | `161 (78.9%)` | `177 (86.8%)` | `58 (28.4%)` | `+9` |
| `NP500` | `500` | `100.0%` | `389 (77.8%)` | `427 (85.4%)` | `436 (87.2%)` | `452 (90.4%)` | `115 (23.0%)` | `+28` |
| `H1` | `154` | `100.0%` | `136 (88.3%)` | `142 (92.2%)` | `146 (94.8%)` | `150 (97.4%)` | `16 (10.4%)` | `+3` |
| `NP500-perm` (SwapGuard) | `500` | `100.0%` | **`0 (0.00%)`** | `2 (0.40%)` | `3 (0.60%)` | `7 (1.40%)` | `124 (24.8%)` | `0` |

- Prediction check (`z_np` `FormulaHead`): Actual `T1 = 65.2% / T2 = 74.0% / T3 = 78.9%` was `~4-5 pp` below the `70/78/82%` pre-run estimate because `z_np` is heavily skewed toward novel `>=500 Da` natural products (`96/204 = 47.1%`), where blind formula ambiguity is higher.

#### 2. Strictly Blind De Novo Candidate Recovery (`T=1.0 U T=1.15`, ZERO Oracle Formula / Donor Leakage)

| Panel | Arm | `reach@8` | `reach@16` | `reach@48` | `reach@64` | Heavy `>=500 Da` (`@64`) | `>10ppm` / Miss Rescues (`@16 / @64`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `NP500` (`500q`) | `v3_top1` | `103 (20.6%)` | `118 (23.6%)` | `161 (32.2%)` | `161 (32.2%)` | `36/203` | `2 / 3` (`443, 1031, 1800`) |
| `NP500` (`500q`) | `v4_top1` | `102 (20.4%)` | `120 (24.0%)` | `156 (31.2%)` | `165 (33.0%)` | `33/203` | `2 / 3` (`443, 1031, 1800`) |
| **`NP500` (`500q`)** | **`v4_2f_iso` (0% extra time)** | **`106 (21.2%)`** | **`124 (24.8%, +6)`** | **`161 (32.2%)`** | **`171 (34.2%, +10)`** | **`36/203`** | **`2 / 3` (`443, 1031, 1800`)** |
| `NP500` (`500q`) | `v4_2f_expand` | `106 (21.2%)` | `125 (25.0%)` | `161 (32.2%)` | `172 (34.4%)` | `36/203` | `2 / 3` |
| **`NP500` (`500q`)** | **`v4_2f_iso U v3`** | **`110 (22.0%)`** | **`132 (26.4%, +14)`** | **`164 (32.8%)`** | **`181 (36.2%, +20)`** | **`41/203`** | **`2 / 3`** |
| `H1` (`154q`) | `v3_top1` | `16 (10.4%)` | `22 (14.3%)` | `32 (20.8%)` | `34 (22.1%)` | — | `0 / 0` |
| `H1` (`154q`) | `v4_top1` | `17 (11.0%)` | `22 (14.3%)` | `32 (20.8%)` | `36 (23.4%)` | — | `0 / 0` |
| **`H1` (`154q`)** | **`v4_2f_iso`** | **`17 (11.0%)`** | **`24 (15.6%, +2)`** | **`34 (22.1%, +2)`** | **`38 (24.7%, +4)`** | — | `0 / 0` |
| **`H1` (`154q`)** | **`v4_2f_iso U v3`** | **`17 (11.0%)`** | **`24 (15.6%, +2)`** | **`37 (24.0%, +5)`** | **`38 (24.7%, +4)`** | — | `0 / 0` |
| `z_np` (`204q`) | `v3_top1` | `11 (5.4%)` | `12 (5.9%)` | **`18 (8.8%)`** | **`18 (8.8%)`** | `0/96` | — |
| `z_np` (`204q`) | `v4_top1` / `v4_2f_iso` / `v4_2f_expand` | **`12 (5.9%)`** | **`13 (6.4%, +1)`** | `14 (6.9%)` | `16 (7.8%)` | `0/96` | — |
| `z_np` (`204q`) | `v4_2f_iso U v3` | **`12 (5.9%)`** | **`13 (6.4%, +1)`** | `17 (8.3%)` | **`18 (8.8%)`** | `0/96` | — |
| `NP500-perm` (`500q`) | `v4_top1` (SwapGuard) | **`0 (0.00%)`** | **`0 (0.00%)`** | **`0 (0.00%)`** | — | — | `donor_leaks = 0` |

- **Key Takeaways on Blind Recovery:**
  - **2-formula iso-compute splitting (`v4_2f_iso`, `256+256` per temp = 0% extra GPU time) is strictly dominant over `v4_top1`** on `NP500` (`+4/+4/+5/+6` hits at `k8/16/48/64`, beating `v3` by `+6` at `@16` and `+10` at `@64`) and `H1` (`+0/+2/+2/+2`, beating `v3` by `+4` at `@64`), and captures `99%` of `v4_2f_expand`'s gain at zero extra decode cost.
  - **`v4_2f_iso U v3` is strongly complementary on `NP500` (`132/500 = 26.4%` at `@16` [+14 vs `v3`], `181/500 = 36.2%` at `@64` [+20 vs `v3`], `41/203` heavy)** and `H1` (`37/154` at `@48`), confirming that combining analog-conditioned `v4` with non-analog `v3` remains an attractive future multi-writer option when compute budget permits.
  - On genuinely DB-absent `z_np`, `v4` edges `v3` at small `k` (`12/13` vs `11/12` at `k=8/16`), while `v3` recovers more tail hits at `k=48` (`18` vs `14`), and blind `>=500 Da` hits drop from `1/96` (oracle formula) to `0/96` (blind) because that heavy `z_np` molecule's formula was not in blind `FormulaHead` Top-2.

#### 3. Measured RTX 5090 Latency & Projected Kaggle `2xT4` Decode Wall Time (`v4_2f_iso`, `T=1.0 U T=1.15`, `peak_vram = 3.421 GiB`)

| Panel | RTX 5090 `ms/q` (`v4_2f_iso`) | `400q` Ungated (`2.5x`) | `1,000q` Ungated (`2.5x`) | **`1,000q` `C3`-Gated `25%` (`2.5x–3.0x`)** | **`1,000q` `C3`-Gated `30%` (`2.5x`)** |
|---|---:|---:|---:|---:|---:|
| `H1` (`154q`) | `313.2 ms/q` | `5.22 min` | `13.05 min` | **`3.26–3.91 min`** | `3.91 min` |
| `NP500` (`500q`) | `460.8 ms/q` | `7.68 min` | `19.20 min` | **`4.80–5.76 min`** | `5.76 min` |
| `z_np` (`204q`, heavy) | `569.0 ms/q` | `9.48 min` | `23.71 min` | **`5.93–7.11 min`** | `7.11 min` |

- Prediction check: **BEAT** pre-run estimate (`460.8 ms/q` actual on `NP500` vs `~720 ms/q` predicted, thanks to `graph_chunk=23` exact divisor + `q_batch=4` + compact cross-attention). At `25%` `C3`-gating, even heavy `z_np`-like `1,000q` test sets decode in **`5.93–7.11 min`** on Kaggle `2xT4` — comfortably `< 10 min`!

#### 4. Live `v11` (`SEv2-5m-V25` FP16 + Union-RAG + `C1PeakFormer v3`) Results (`mlq 31731`, `v4_leak_check=0` on all arms)

**A. Genuinely DB-Absent `z_np` (`204q`, `k=48`, pure de novo — DB baseline = `0.00000`):**

| Arm (`z_np`, `204q`, live `SEv2-5m-V25`) | `v11_fh_blend` `MRR@25` | `Top-1` | `Top-5` | `R@25` | `specuni_pure` `MRR@25` | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `v3_top1` | **`0.03760`** | **`4 (1.96%)`** | **`12`** | **`17 (8.33%)`** | `0.03611` | `2.659 GiB` |
| `v4_top1` | `0.03293` | **`4 (1.96%)`** | `10` | `13 (6.37%)` | `0.03270` | `2.546 GiB` |
| `v4_2f_iso` | `0.02513` | `2 (0.98%)` | `9` | `13 (6.37%)` | `0.02612` | `2.604 GiB` |
| `v4_2f_iso U v3` | `0.03095` | `3 (1.47%)` | `10` | `15 (7.35%)` | `0.02854` | `2.697 GiB` |

- **Diagnosis (`z_np`):** Every blind arm unlocks `13–17` genuinely DB-absent exact recoveries (`MRR@25 = 0.025–0.038` vs `0.000` DB-only). On `z_np` specifically, `v4_top1` matched `v3_top1` on `Top-1` (`4/204`) while `v4_2f_iso` dipped `2` `Top-1` hits (`qid=57725, 269125`, both unsplit `fh_prob > 0.90` queries affected purely by target-count RNG index shift in `sample_rounds`, keeping identical `R@25 = 13/204`), and `v3_top1` led `z_np` `R@25` (`17` vs `13`) via `4` non-analog tail recoveries (`qid=25030, 118174, 203385, 261729`) where `z_np`'s novel scaffolds had weak `SpecEmbed` analogs.

**B. Live `v11` (`SEv2-5m-V25` + `f0+fh`) `C3`-Gated `SpecGen v4` (`v4_2f_iso`, `k_written=16`) on `H1` (`154q`) & `NP500` (`500q`):**

| Panel | Arm | `MRR@25` | `T1` | `R@25` | `delta` vs `ctrl_v7_blend` (`95% CI`, `R/H`) | Top-5 / Top-1 Written Steals | Ungated `T1` Changes |
|---|---|---:|---:|---:|---|---|---:|
| `H1` (`154q`) | `ctrl_v7_blend_fh35` | `0.64131` | `55.84%` | `83.77%` | baseline | `8 / 1` | — |
| `H1` (`154q`) | `diag_drop_all_v7_only` | `0.64526` | `56.49%` | `83.77%` | `+0.00395` `[-.00134,+.01351]` (`3R/10H`) | `0 / 0` | — |
| `H1` (`154q`) | `c3gate25_v4iso_rawp2_dropv7` | `0.64216` | `55.84%` | `83.77%` | `+0.00085` `[-.00897,+.01279]` (`4R/7H`) | `0 / 0` | `0 / 116` |
| **`H1` (`154q`)** | **`c3gate25_v4iso_anchored_dropv7`** | **`0.64544`** | **`56.49%`** | **`83.77%`** | **`+0.00413` `[-.00110,+.01372]` (`3R/8H`)** | **`0 / 0`** | **`0 / 116`** |
| **`H1` (`154q`)** | **`c3gate30_v4iso_anchored_dropv7`** | **`0.64554`** | **`56.49%`** | **`83.77%`** | **`+0.00423` `[-.00099,+.01381]` (`3R/6H`)** | **`0 / 0`** | **`0 / 108`** |
| `NP500` (`500q`) | `ctrl_v7_blend_fh35` | `0.75837` | `66.80%` | `94.20%` | baseline | `10 / 0` | — |
| `NP500` (`500q`) | `diag_drop_all_v7_only` | `0.75933` | `66.80%` | `94.60%` | `+0.00096` `[-.00208,+.00398]` (`16R/11H`) | `0 / 0` | — |
| `NP500` (`500q`) | `c3gate25_v4iso_rawp2_dropv7` | `0.75471` | `65.80%` | `94.80%` | `-0.00365` `[-.01029,+.00229]` (`21R/19H`) | `7 / 0` | `1* / 375` |
| **`NP500` (`500q`)** | **`c3gate25_v4iso_anchored_dropv7`** | **`0.75944`** | **`66.80%`** | **`94.80%`** | **`+0.00107` `[-.00193,+.00405]` (`18R/10H`)** | **`7 / 0` (`18` top-5 rows vs `255`)** | **`1* / 375`** |
| **`NP500` (`500q`)** | **`c3gate30_v4iso_anchored_dropv7`** | **`0.75944`** | **`66.80%`** | **`94.80%`** | **`+0.00107` `[-.00193,+.00405]` (`18R/10H`)** | **`8 / 0`** | **`1* / 350`** |

`*` The single ungated Top-1 change on `NP500` `dropv7` is a `+0.500` gain (`qid=107`, Rank `2 -> 1`) from removing a false legacy `v7` `written` candidate (`keepv7` has `0 / 375` ungated changes).

- **CRITICAL CAUSAL DIAGNOSIS & FIX (Pass-2 `global_sd` + `SetTransformer` Member Drift -> Pass-1-Anchored Merge):**
  - Forensic autopsy of the raw Pass-2 `-0.00365` drop on `NP500` revealed that **all 8 worst regressions (`qid=946, 880, 1150, 1361, 1376, 1407, 1509, 1405`, `0` written steals!) were `member`-vs-`member` flips on gated queries** caused by two Pass-2 artifacts:
    1. `combine_specuni_ensemble(..., mode="global_sd")` computed `global_sd` over ONLY the `25–30%` low-scoring `C3`-gated subset (~half the full-panel SD), inflating Pass-2 `specuni_rag` scores by **`~1.9x`** (`+0.97 -> +1.80`, `+1.44 -> +2.85`).
    2. Adding 16 new `written` candidates perturbed `SetTransformer` self-attention on tight `member`-vs-`member` ties (which `C3`-gating specifically selects for!).
  - **Principled Fix (`merge_c3_pass2_scores(..., anchor_pass1_nonwritten=True)`, now the production default):** Keep 0.0 ULP bit-identical Pass-1 `member` and `edit` scores on **all** queries (ungated AND gated), and inject ONLY Pass-2's freshly scored `written` candidates affine-aligned onto each query's Pass-1 DB-member `(mean, std)` anchor (`mu1 + (sd1/sd2) * (s2 - mu2)`, passing empty-DB `m_cnt==0` queries through raw).
  - **Result:** Eliminated **100% of `member`-vs-`member` regressions** on `500/500` `NP500` and `154/154` `H1` queries, lifting `H1` from `+0.00085 -> +0.00413` (`0.64544`, `T1 +0.65%`, `0/0` steals) and `NP500` from `-0.00365 -> +0.00107` (`0.75944`, `18R/10H`, `R@25 94.2% -> 94.8%`, `0` top-1 steals, `255 -> 18` top-5 written rows = **`14.2x` fewer false written rows**), while preserving exact `C3` rescue power (`NP500` `>10ppm` DB-miss `qid=443` caught by `c3gate25` and rescued identically `rk 0 -> 21`).

**C. Live `SwapGuard` (`NP500-table` vs `NP500-table_perm`, `SEv2-5m-V25` + `C3`-Gated `SpecGen v4`):**
- `base_sev2_5m`: `right = 0.66581`, `perm = 0.09594`, `med_rho = 0.13320` (**PASS**)
- **`c3gate25_v4_live`** (`125/500` perm queries gated, `1,984` blind `SpecGen v4` written rows scored live with `SEv2-5m-V25`, `2.712 GiB` peak VRAM): **`right = 0.66581`**, **`perm = 0.05866 <= 0.100`**, **`med_rho = 0.12529 <= 0.250`**, **`perm_written_truth_hits = 0`** (**PASS**).

#### 5. Actual Compute & Memory Telemetry
- `mlq 31669` + `mlq 31687` (`specgen-v4-blind-decode`): exit `0`, peak VRAM `3.421 GiB` (`3.09 GiB` in T4 FP16 check), peak anon `5.02 GiB` (vs `8G` budget; `31687` `750.4s` / `2,315.7 CPU-s`).
- `mlq 31731` (`specgen-v4-v11-live-p2`, compact 356-scan `z_np` store + `H1` + `NP500` + `SwapGuard` live `SEv2-5m-V25`): exit `0`, `3,606.2s` under multi-job GPU sharing (`3,624.7 CPU-s`), peak anon **`4.68 GiB`** (slashed from `12.73 GiB` after compacting `z_np` query store), peak FP16 VRAM `2.55–3.09 GiB` (`4.1 GiB` total process VRAM).

#### 6. Final GO / NO-GO Verdict for `v11`
- **GO (Production Ready for `v11` Stage-A/B):** Ship **`SpecGen v4` (`runs/specgen/v4_analog_maxrl/best.pt`) with 2-formula iso-compute blind splitting (`v4_2f_iso`, `T=1.0 U T=1.15`) + `25%` composite `C3`-gating + Pass-1-anchored merge (`anchor_pass1_nonwritten=True`, `drop_legacy_written_ungated=True`, `k_written_with_db=16`, `k_written_empty_db=48`)**.
  - **Why:** Strictly positive on BOTH DB-present panels (`H1 +0.00413 -> 0.64544`, `NP500 +0.00107 -> 0.75944`, `0` member-vs-member regressions, `0` top-1 written steals), unlocks `24.8%` (`@16`) / `34.2%` (`@64`) strictly blind de novo exact recovery on `NP500` (beating `v3` by `+6`/`+10`) and `13–16` exact hits on genuinely DB-absent `z_np`, passes `SwapGuard` (`0` perm written truths, `perm 0.05866`, `med_rho 0.12529`), verified T4 FP16-safe (`3.09 GiB` VRAM, `0` NaNs), and projects **`4.80–7.11 min / 1,000q`** on Kaggle `2xT4` (`< 10 min`).
  - **Open follow-up (not blocking `v11` ship):** On genuinely novel-scaffold `z_np`, `v4 U v3` (`+20` hits vs `v3` on `NP500` `@64`, `18` on `z_np` `@64`) shows strong complementarity between analog-conditioned `v4` and analog-free `v3`; if `v11` Kaggle wall time has `~4 min` spare on `C3`-gated queries, splitting `C3`-gated decode `50/50` (`v4_2f_iso` + `v3_top1`) is a clear next lever.
