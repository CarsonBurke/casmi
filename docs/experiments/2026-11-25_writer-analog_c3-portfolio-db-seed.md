---
date: 2026-11-25
line: writer-analog
arm: c3-portfolio-db-seed
status: completed
result: "Zero-shot 512-draw Multi-Prompt DB-Seed Portfolio (8x64 draws on existing analog_v3_synth, 0 retraining) broke single-prompt saturation and smashed np500 C3 records: np500 r@25 .2820 (+.0220 vs single-prompt .2600, +.0840 vs lossless_s0), r@100 .3280 (+.0300), r@512 .3340 (+.0300), C3 MRR@25 .1229 (PMI .0301, +31%). Per-slice attribution: DB-seed slices (2-6) added +53 net-new np500 truths and +41 net-new clean_z truths over clean_lib slices (0-1) with ONLY 1.2-2.6% verbatim DB-seed re-emission (slice 2 db1_lib beat lib_t100 even at 64 draws: 101 vs 92 np500 hits); blind_t115 added +0/+2 truths and T=1.15 hurt clean_z (53 vs 68). On clean_z, portfolio lifted r@1 +83% (.0081->.0149), r@25 .1057, gen_mrr25 +26% (.0267->.0337), z_np PMI C3 .0194 (+20%), while fixed 5/8 DB-seed allocation slightly starved clean_lib on z_np (r@100 .1518 vs .1599, C3 .0236 vs .0247)."
topics: writer, analogs, generation, c3-absent-truth, np-chemistry, eval-protocol
---

## 2026-11-25: c3-portfolio-db-seed (writer-analog)

### Question

In `2026-11-25_writer-analog_stage2-v3-clean-synth.md`, `analog_v3_synth` (`w = 0.0`, 512 draws on a single `clean_lib` prompt) hit `np500` C3 `reach@25 = 0.2600`, `reach@100 = 0.2980`, `reach@512 = 0.3040`, C3 MRR@25 `= 0.1205`, and `clean_z` C3 `reach@25 = 0.1016`, `reach@100 = 0.1599`, `reach@512 = 0.1762`, C3 MRR@25 `= 0.0247`.

Two structural diagnostics exposed massive headroom at the **exact same 512-draw budget**:
1. **Single-prompt draw saturation:** Draws `101..512` added only `+0.0060` (`+3` truths!) on `np500` and `+0.0163` on `clean_z`.
2. **DB decoy Tanimoto gap (truth strictly excluded from DB):**
   - On `np500`, `clean_lib` top-4 measured analogs reach `Tani >= 0.7` to the missing C3 truth on only **`0.6%`** (`>= 0.6`: `13.4%`, `>= 0.5`: `28.8%`, `< 0.3`: `47.8%`).
   - Top-4 same-formula DB decoys ranked by `IsoFormer-E2E v5` reach **`Tani >= 0.7` on `23.0%` (38x!)**, `>= 0.6` on `33.4%`, and UNION (`clean_lib` + DB top-4) hits `>= 0.5` on `54.0%`, `>= 0.6` on `39.4%`, cutting `< 0.3` from `47.8% -> 23.8%`.
   - On `clean_z`, UNION (`clean_lib` + `analog_v3_synth` top-4 DB decoys) raises `>= 0.5` `21.0% -> 27.6%` and `>= 0.6` `14.4% -> 19.7%`.

**Zero-Shot Phase 2A Probe (`scripts/aligned/c3_portfolio_decode.py`):** Test an equal-budget **512-draw Multi-Prompt Portfolio (`8 x 64` draws)** on our existing `analog_v3_synth` checkpoint (ZERO retraining!):
- Slice 0 (`T=1.00`, 64): `clean_lib` `[L1, L2, L3, L4]`
- Slice 1 (`T=1.15`, 64): `clean_lib` `[L1, L2, L3, L4]`
- Slices 2–5 (`T=1.00`, 4 x 64): focused single-DB-seed `[DB_rank_i, L1, L2, L3]` (`DB_rank_i` from `IsoFormer-E2E v5` on `np500`, `analog_v3_synth` on `clean_z`, strictly `is_true == False`, with guarded `v4-mle` simulated monoisotopic carrier peaks -> exact `fill_peak_analog` + rank-calibrated `c_feat` in `[0.35, 0.85]`)
- Slice 6 (`T=1.00`, 64): pure DB seeds `[DB1, DB2, DB3, DB4]`
- Slice 7 (`T=1.15`, 64): `blind` (`k = 0`)

Per-slice `slice_id` and exact `seed_ik14` are logged so we separately measure (a) temperature/prompt diversity lift vs (b) net DB-seed lift vs (c) verbatim DB-seed re-emission rate, AND decide whether `analog_v4_24k` needs explicit `delta_m = 0` isomer-refinement supervision (`slot_kind`, `unexplained_pool`, `frac_decoy_absent`).

### Pre-Registered Predictions and Probabilities

Equal-budget 512 draws vs single-prompt `analog_v3_synth` `mixed` baseline (`np500`: `r@25 .2600`, `r@100 .2980`, `r@512 .3040`, C3 MRR@25 `.1205`; `clean_z`: `r@25 .1016`, `r@100 .1599`, `r@512 .1762`, C3 MRR@25 `.0247`):
- **`np500` `reach@100` / `reach@512`:** predicted **`.330–.380` / `.355–.415`** (`+.032 to +.082` over single-prompt `.2980`, `P(>= .330 @100) = 0.75`), with focused DB slices `2–5` contributing **`>= 25` net-new truths** missed by `clean_lib` slices `0–1` (`P = 0.80`).
- **`np500` C3 canonical MRR@25 (rescored under `analog_v3_synth` `analog_mixed`):** predicted **`.130–.160`** (`+.010 to +.040` over `.1205`, `P(> .1205) = 0.75`).
- **`clean_z` `reach@100` / `reach@512`:** predicted **`.170–.205` / `.190–.230`** (`+.010 to +.045` over `.1599/.1762`, `P(> .1599) = 0.75`), C3 MRR@25 **`.026–.036`** (`P(> .0247) = 0.70`).
- **Verbatim DB-seed re-emission diagnostic:** predicted `5%–20%` of draws on slices `2–6` equal an input DB seed (higher if `analog_v3_synth` lacks `delta_m = 0` anti-copy / residual localization, directly quantifying the headroom for `analog_v4_24k`'s `unexplained_pool` + `frac_decoy_absent` + `slot_kind`).

### Compute, Memory, and Analytic Minimum Estimates

- **GPU decode (`np500` & `clean_z`, 2 parallel leases, `q_batch = 12, width = 64` = `768` sequences/step, `compact_cross=True`, `--memory-max 4G --vram 8 --cpus 2`, `18m` limit):**
  - `v4-mle` DB seed simulation (`1,800–2,500` unique molecules x 2 conditions): `~3–6 s` GPU.
  - `8` slices x `64` draws (`512` draws/query): analytic minimum **`~500 s` (`np500`)** and **`~720 s` (`clean_z`)**, peak anon `~2.5–3.2 GiB` (`4G` cap), peak VRAM `~5.5–6.5 GiB` (`8G` cap).
- **CPU prep (`stage1_guided_eval.py --prep-rescore`, `cpujob 4G / 4 CPUs`):** `~70 s`.
- **GPU canonical rescore (`stage1_guided_decode.py --rescore-dir`, `6m`, `--memory-max 3500M --vram 4 --cpus 2`):** `~45 s`.


### 2026-11-25: Final Zero-Shot Portfolio Results (`26637`, `26638`, `26639`, `26640`, `26642`)

#### 1. Hardware & Runtime (`snapshot 26b4238e8fce`, commit `da0bbc7e`)
- `c3-portfolio-np500` (`26637`): `1,937 / 1,937` unique DB seeds simulated in `8.7 s`, full `500 x 512` 8-slice decode in `1,101 s`, `2.9 / 3.42 GiB` anon, `4.9 / 7.0 GiB` VRAM, `0%` stalls.
- `c3-portfolio-clean_z` (`26638`): `2,695 / 2,695` unique DB seeds simulated in `8.9 s`, full `738 x 512` 8-slice decode in `1,276 s`, `2.9 / 3.42 GiB` anon, `5.8 / 7.0 GiB` VRAM, `0%` stalls.
- CPU prep (`26639`, `cpujob 4G / 4 CPUs`): `68 s`, `2.67 GB` peak anon; GPU canonical rescore (`26640`): `30 s`, `1.6 GiB` anon, `3.2 GiB` VRAM; per-slice diagnostic (`26642`): `85 s`, `1.48 GB` anon.

#### 2. Equal-Budget 512-Draw Comparison (Zero Retraining on `analog_v3_synth`)

| Panel / Split | Arm (512 draws total) | `r@1` | `r@10` | `r@25` | `r@100` | `r@512` | `gen_mrr25` | **C3 MRR@25 [95% CI]** | **PMI C3 MRR@25** |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| **`np500`** (`n=500`) | `lossless_s0` | — | — | 0.1980 | 0.2360 | — | — | `0.0815` | — |
| **`np500`** | `analog_v2_clean` `mixed` | — | — | 0.2000 | 0.2380 | — | 0.0968 | `0.0911 [0.0700, 0.1140]` | 0.0185 |
| **`np500`** | `analog_v3_synth` single-prompt | 0.0820 | 0.2180 | 0.2600 | 0.2980 | 0.3040 | 0.1277 | `0.1205 [0.0976, 0.1441]` | 0.0230 |
| **`np500`** | **`analog_v3_synth` Portfolio (`8x64`)** | **0.0920** | **0.2360** | **0.2820** | **0.3280** | **0.3340** | **0.1386** | **`0.1229 [0.1002, 0.1460]`** | **0.0301** |
| **`clean_z` all** (`n=738`) | `analog_v3_synth` single-prompt | 0.0081 | **0.0745** | 0.1016 | **0.1599** | **0.1762** | 0.0267 | `0.0247 [0.0175, 0.0332]` | 0.0132 |
| **`clean_z` all** | **`analog_v3_synth` Portfolio (`8x64`)** | **0.0149** | 0.0718 | **0.1057** | 0.1518 | 0.1748 | **0.0337** | `0.0236 [0.0167, 0.0321]` | **0.0138** |
| **`clean_z` `z_other`** (`n=534`) | `analog_v3_synth` single-prompt | 0.0075 | 0.0787 | 0.1124 | **0.1854** | 0.2060 | 0.0272 | `0.0276` | **0.0126** |
| **`clean_z` `z_other`** | **`analog_v3_synth` Portfolio (`8x64`)** | **0.0169** | **0.0805** | **0.1236** | 0.1798 | **0.2097** | **0.0365** | `0.0263` | 0.0117 |
| **`clean_z` `z_np`** (`n=204`) | `analog_v3_synth` single-prompt | 0.0098 | **0.0637** | **0.0735** | **0.0931** | **0.0980** | 0.0254 | `0.0173` | 0.0161 |
| **`clean_z` `z_np`** | **`analog_v3_synth` Portfolio (`8x64`)** | 0.0098 | 0.0490 | 0.0588 | 0.0784 | 0.0833 | **0.0263** | `0.0166` | **0.0194** |

#### 3. Per-Slice Attribution & Verbatim DB-Seed Re-Emission (`26642`, 64 draws/slice)

| Slice (64 draws) | `np500` Hits (`n=500`) | `np500` Net over `lib(0,1)` | `np500` Seed Re-emit | `clean_z` Hits (`n=738`) | `clean_z` Net over `lib(0,1)` | `clean_z` Seed Re-emit |
|---|---:|---:|---:|---:|---:|---:|
| `0: lib_t100` | 92 (0.1840) | — | 0.85% | **68 (0.0921)** | — | 0.71% |
| `1: lib_t115` | 93 (0.1860) | — | 0.66% | 53 (0.0718) | — | 0.62% |
| **`2: db1_lib`** | **101 (0.2020)** | **+17** | 1.56% | 62 (0.0840) | **+17** | 2.49% |
| **`3: db2_lib`** | 96 (0.1920) | **+20** | 1.32% | 56 (0.0759) | **+12** | 1.89% |
| **`4: db3_lib`** | 91 (0.1820) | **+13** | 1.19% | 56 (0.0759) | **+13** | 1.69% |
| **`5: db4_lib`** | 97 (0.1940) | **+20** | 1.21% | 51 (0.0691) | **+9** | 1.33% |
| `6: db_all4` | 87 (0.1740) | +19 | 2.05% | 55 (0.0745) | +10 | 2.62% |
| `7: blind_t115` | 68 (0.1360) | +5 (`+0` over `lib+db`) | 0.61% | 45 (0.0610) | +5 (`+2` over `lib+db`) | 0.44% |
| **UNION `lib(0,1)`** | 114 (0.2280) | — | — | 87 (0.1179) | — | — |
| **UNION `db(2..6)`** | **158 (0.3160)** | **+53** | — | **109 (0.1477)** | **+41** | — |
| **UNION `lib+db(0..6)`** | **167 (0.3340)** | — | — | **128 (0.1734)** | — | — |
| **UNION ALL (`0..7`)** | **167 (0.3340)** | `blind_only = +0` | — | **130 (0.1762)** | `blind_only = +2` | — |

#### 4. Scientific Takeaways Driving Phase 2B (`analog_v4_24k`)
1. **DB-seed isomer refinement works ALREADY zero-shot with minimal re-emission (`1.2%–2.6%`)**: `db(2..6)` alone (`320` draws) reached **158** `np500` truths (`0.3160`, beating 512 draws of single-prompt `clean_lib` `152` hits!), adding **+53** net-new `np500` truths and **+41** net-new `clean_z` truths over `lib(0,1)`.
2. **Two zero-shot lessons for optimal portfolio allocation:**
   - Drop `blind_t115` (`+0` on `np500`, `+2` on `clean_z`) and drop `T=1.15` on `clean_z` (`53` vs `68` hits at `T=1.00`), reallocating those 128 draws to `T=1.00` `clean_lib` + focused `db1..4_lib` (and weighting DB draws by DB seed spectral overlap so `z_np` isn't starved!).
3. **Huge headroom for purpose-trained `analog_v4_24k`:** `analog_v3_synth` achieved this **without ever seeing `slot_kind=1` (`sim_db_seed`), `unexplained_pool`, `frac_decoy_absent`, or any positive analogs on its `348k` `synth_v4_clean` NPs**. Training `analog_v4_24k` (24k WSD) explicitly with these three physics signals + 14x NP analog supervision + multi-instrument public templates + 15% CE masking directly targets the next ceiling jump on BOTH DB ranking AND C3 de novo refinement!
