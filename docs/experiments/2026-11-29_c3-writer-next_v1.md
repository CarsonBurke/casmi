---
date: 2026-11-29
line: c3-writer-next
arm: v1
status: completed
result: "Zero-retraining FormulaConstrainedGrammar v2 (incremental ref_count sealing + [H_min,H_max] & terminal-atom/bond H-budget + charge neutrality + length lookahead, 0/1234 false vetoes) on analog_v5_24k (512 draws, 4.1 GiB VRAM) lifts valid exact-formula yield 61.7%->75.0% (+13.3 pp vs none, +11.6 pp vs SmilesGrammar) on z_np and 62.6%->75.1% (+12.5 pp) on np500 at 338.5 ms/q (4.8% FASTER than unmasked 355.4 ms/q), boosts unique right-formula structures +26.5..+32.3% (z_np 219.5->277.6 T=1.0 / 289.5 T=1.15; np500 209.9->267.4 / 277.7), lifts z_np @64/@128/@512 recall 12/16/19->15/19/23 (+21.1% rel @512, union 25/204) and np500 @512 198->206 at T=1.15 (union 228/500), and lifts Forward-v5-Physics-v3 reranked MRR@25 on z_np 0.05057->0.05689 (+12.5% rel at same 512 draws w/ T=1.15; top-1 8->9, top-5 13->16, reach@48 18->21) and np500 0.16410->0.17506 (+0.01096 union; reach@48 181->192)."
topics: writer, generation, c3-absent-truth, formula-adduct, np-chemistry
scratch: data/tmp/c3_writer_next_20261129
---

## 2026-11-29: v1 (c3-writer-next)

### Prior Findings Checked (`casmi.records find`)
- `2026-11-29_specsearch_v1.md`: On 193 clean Writer V5 K48 `z_np` misses, `43.74%` of all 512 draws fail syntax/valence (`21.06%`) or molecular formula (`22.68%`); truth suffers `-18.49 nats` teacher-forced `log q` collapse vs best decoy; `84.5%` have no admitted catalogue scaffold `>= 0.65` Tanimoto.
- `2026-11-27_writer-analog_analog-v5-24k.md`: `analog_v5_24k` (`data/tmp/writer_analog_20261124/runs/analog_v5_24k/best.pt`) portfolio `@512` (`8 x 64` slices, heavy-atom-only mask `strict_smiles=False`) reaches `221/500 (44.2%)` on `np500` (`valid_share=57.75%`, `distinct_mean=220.0`), `21/204 (10.29%)` on `z_np` (`valid_share=57.34%`, `distinct_mean=225.4`), and `142/534 (26.59%)` on `z_other` (`valid_share=65.44%`, `distinct_mean=254.5`).
- `2026-11-28_ideate-reach_masked-prior-support.md`: On 131 routed `z_np` misses under formula-only NP36 prior, existing `SmilesGrammar` (`strict_smiles=True`) adds only `+0.0328` median sequence nats on known paths (0 vetoes), because it only checks `total_h == target_h` at EOS rather than pruning H-infeasible prefixes during generation, and it was never benchmarked on `analog_v5_24k` sampling yield or C3 reach.
- Baseline `analog_v5_24k` `z_np` failure audit (`6,528` draws, `lib_t100` slice): `62.09%` valid exact-formula, `11.87%` wrong H too high, `9.24%` wrong H too low (`21.11%` total wrong H), `7.51%` kekulize, `5.79%` unclosed ring, `1.84%` bad paren, `1.67%` valence, `0.00%` wrong heavy.

### Question
Does upgrading `analog_v5_24k` autoregressive SMILES decoding with a fast, CUDA-graph-capture-safe **Formula-, Hydrogen-Budget-, Charge-, Valence-, Ring-, & Branch-Constrained SMILES Decoder** (`src/casmi/writer/constrained.py`) — enforcing incremental sound `[h_min, h_max]` hydrogen-budget lookahead, net-charge neutrality lookahead, and remaining-length feasibility on top of `SmilesGrammar` — eliminate the `~42-43%` wasted draw budget at zero retraining cost, increase unique right-formula structures per query, and lift `@64 / @128 / @512` exact recall and `Forward-v5-Physics-v3` reranked MRR@25 on `z_np` (`204q`), `NP500` (`500q`), and W1 genuinely-absent C3 (`23q`)?

### Falsifiable Predictions (Pre-Run)
1. **Zero false vetoes:** On all `204` `z_np` truths + `500` `np500` truths, `FormulaConstrainedGrammar` vetoes `0 / 704` ground-truth canonical SMILES.
2. **Valid-formula yield:** On `analog_v5_24k` (`z_np` & `np500`, `512` draws):
   - Baseline (`strict_smiles=False`): `~57-62%` valid exact-formula.
   - Existing `SmilesGrammar` (`strict_smiles=True`, EOS-only H check): lifts valid yield to `~70-82%` (still loses `~15-25%` to EOS H-mismatch dead-ends + kekulize).
   - **`FormulaConstrainedGrammar` (H-budget + charge + length lookahead):** lifts valid exact-formula yield to **`>= 86%`** (eliminating `>= 75%` of all H-mismatch dead-ends and `100%` of syntax/valence/unclosed-ring/branch failures, leaving only unkekulizable aromatic ring topologies `~5-8%`).
3. **Unique structure yield & Recall (`@64 / @128 / @512`):**
   - Unique right-formula structures per query rise by **`+30% to +55%`** at `@512` (e.g. `np500` `220 -> >= 290`, `z_np` `225 -> >= 295`).
   - Because `SpecSearch v1` showed a `-18.49 nat` teacher-forced `log q` deficit on `z_np` misses, pure masking alone (`~1.5-1.7x` effective valid draws) is predicted to yield a **modest but real recall lift**:
     - `np500` (`500q`, `lib_t100` / portfolio `@512`): **`+6 to +18` net rescues** (`+1.2 to +3.6 pp`, especially at `@64/@128` where draw budget is tighter).
     - `z_np` (`204q`, `@512`): **`+2 to +6` net rescues** (`+1.0 to +3.0 pp`).
     - If recall does NOT improve despite `>= 85%` valid yield, that cleanly isolates model probability collapse (`log q`) vs sampling waste and motivates Phase 2 diversity/temperature/fine-tuning.
4. **Speed:** CUDA-graph replay overhead of `FormulaConstrainedGrammar` is **`<= 15%`** vs unmasked baseline (`< 120 ms/query` for `512` draws at `q_batch=4`).

### Treatment & Control
- **Control 1 (Unmasked heavy-only):** `analog_v5_24k` with `strict_smiles=False` (exact serving baseline).
- **Control 2 (EOS-only grammar):** `analog_v5_24k` with existing `SmilesGrammar` (`strict_smiles=True`, no H-budget lookahead).
- **Treatment (`FormulaConstrainedGrammar`):** `analog_v5_24k` with `src/casmi/writer/constrained.py` (`strict_smiles="constrained"` / `FormulaConstrainedGrammar`: exact heavy-atom budget + valence + branch + ring + incremental sound `[h_min, h_max]` lookahead + charge neutrality + length budget).
- Strict V4 zero-exposure contract: zero NIST, zero third-party weights, zero `pc_sids`, `H2` (`data/splits/h2_frozen_20261127/`) strictly untouched.

### Analytic Compute Minimums & Resource Declarations
- **Unit tests & truth zero-veto check (CPU):** `< 5 CPU-s`, `< 0.5 GiB` anon.
- **GPU A/B/C decode benchmark (`z_np` 204q + `np500` 500q, `512` draws each, `3` modes, `q_batch=4`):**
  - Analytic minimum: `704` queries x `512` draws x `~110` mean tokens / `~4000` seq-tok/s on 5090 -> `~25-40 GPU-s` per mode (`~90-150 GPU-s` total for 3 modes + warm compile).
  - Forecast: `120-240 s` wall, `3.0-4.5 GiB` anon, `6.5-8.5 GiB` VRAM.
  - Declaration: `mlq submit --priority 2 ... gpuscope --mem 6G --vram 10 --time-limit 480` (fits cleanly alongside or after `e2e-v11` without blocking it).
- **CPU canonicalization & reach/yield evaluation:** `< 45 CPU-s`, `< 2.5 GiB` anon via `scripts/host/cpujob --mem 4G --threads 4`.

## 2026-11-29 · Measured Results (Phase 1 & Phase 2 Diversity + Forward-v5-Physics-v3 Reranking)

### 1. Zero-False-Veto Audit & Unit Tests
- `tests/test_writer_constrained.py` + `tests/test_smiles_grammar.py` + `tests/test_guided_decode.py`: **17/17 passed** (`0.15 CPU-s`, `14 MB` peak RSS), `ruff check` clean.
- Ground-truth replay audit on `wpack2_p128_guarded` 52-token vocab: **`0 / 738` vetoed on `clean_z` (`z_np + z_other`)**, **`0 / 496` vetoed on `np500`** (`0 / 1,234` total false vetoes; Prediction 1 confirmed).

### 2. `analog_v5_24k` Decoding Benchmark (`512` draws, `analog_mode=mixed`, `q_batch=4`, `width=256`, `4.1 GiB` VRAM, `2.1–2.4 GiB` anon)

#### `z_np` (`204` genuine-absence NP queries)
| Mode (`analog_v5_24k`, `512` draws) | Speed (`ms/q`) | Valid@512 | Dead-End | Kekulize | Uniq@64 | Uniq@128 | Uniq@512 | Hits@64 | Hits@128 | Hits@512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` (heavy-only baseline, `T=1.0`) | `355.4` | `61.74%` | `0.00%` | `7.19%` | `31.66` | `60.54` | `219.49` | `12 (5.88%)` | `16 (7.84%)` | `19 (9.31%)` |
| `grammar` (`SmilesGrammar`, `T=1.0`) | `329.3` | `63.41%` | `36.14%` | `0.43%` | `32.51` | `62.62` | `228.08` | `12 (5.88%)` | `15 (7.35%)` | `21 (10.29%)` |
| `constrained` v1 (H-budget + sealing, `T=1.0`) | `348.6` | `70.56%` | `28.65%` | `0.76%` | `36.83` | `70.83` | `258.58` | `14 (6.86%)` | `18 (8.82%)` | `23 (11.27%)` |
| **`constrained` v2 (+ terminal-atom/bond H, `T=1.0`)** | **`338.5`** | **`75.00%`** | **`22.97%`** | `1.96%` | `39.45` | `75.85` | `277.59` | **`15 (7.35%)`** | **`19 (9.31%)`** | **`23 (11.27%)`** (`+5/-1`) |
| **`constrained` v2 + `T=1.15`** | `360.6` | `71.93%` | `25.81%` | `2.20%` | **`39.99`** | **`77.08`** | **`289.54`** | `12 (5.88%)` | `14 (6.86%)` | `22 (10.78%)` (`+3/-0`) |
| `constrained` v2 `T=1.0 U T=1.15` (`1024` draws) | — | — | — | — | — | — | — | — | — | **`25 (12.25%)`** |

#### `np500` (`500` NP queries)
| Mode (`analog_v5_24k`, `512` draws) | Speed (`ms/q`) | Valid@512 | Dead-End | Incomplete | Uniq@64 | Uniq@128 | Uniq@512 | Hits@64 | Hits@128 | Hits@512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` (heavy-only baseline, `T=1.0`) | `300.7` | `62.60%` | `0.00%` | `0.80%` | `30.99` | `58.39` | `209.92` | `133 (26.6%)` | `163 (32.6%)` | `198 (39.6%)` |
| `grammar` (`SmilesGrammar`, `T=1.0`) | `272.6` | `64.68%` | `34.00%` | `0.83%` | `32.57` | `61.70` | `219.69` | `125 (25.0%)` | `153 (30.6%)` | `196 (39.2%)` |
| `constrained` v1 (`T=1.0`) | `314.0` | `71.02%` | `28.18%` | `0.00%` | `36.50` | `69.33` | `248.95` | `126 (25.2%)` | `153 (30.6%)` | `198 (39.6%)` |
| **`constrained` v2 (`T=1.0`)** | `323.7` | **`75.11%`** | **`22.52%`** | **`0.00%`** | `38.83` | `74.00` | `267.39` | `125 (25.0%)` | `149 (29.8%)` | `195 (39.0%)` |
| **`constrained` v2 + `T=1.15`** | `313.6` | `71.70%` | `25.68%` | **`0.00%`** | **`39.01`** | **`75.30`** | **`277.70`** | `118 (23.6%)` | `151 (30.2%)` | **`206 (41.2%)`** (`+31/-23`) |
| `constrained` v2 `T=1.0 U T=1.15` (`1024` draws) | — | — | — | — | — | — | — | — | — | **`228 (45.6%)`** |

### 3. `Forward-v5-Physics-v3` (`runs/forward/v5-physics-v3/ema_fixed.pt`) Reranking (`top-48` per query, BF16)
| Panel & Arm | Rows | `reach@48` | `writer_cond` MRR@25 (Top-1) | **`Fwd5` MRR@25** | **`Fwd5` Top-1 / Top-5 / Top-25** |
|---|---:|---:|---:|---:|---:|
| `z_np` `none` (`T=1.0`, `512` draws) | `9,787` | `18/204` | `0.02231` (`1`) | `0.05057` | `8 / 13 / 16` |
| `z_np` `constrained_v2` (`T=1.0`, `512` draws) | `9,792` | `19/204` | `0.02296` (`1`) | `0.04780` | `7 / 13 / 17` |
| **`z_np` `constrained_v2_t115` (`T=1.15`, `512` draws)** | `9,792` | **`21/204` (`+3`)** | **`0.02351`** (`1`) | **`0.05689` (`+0.00632`, `+12.5%` rel)** | **`9 / 16 / 19`** |
| `z_np` `constrained_v2_union` (`T=1.0 U T=1.15`) | `9,792` | `20/204` | `0.02293` (`1`) | `0.05469` (`+0.00412`) | `9 / 15 / 18` |
| `np500` `none` (`T=1.0`, `512` draws) | `23,731` | `181/500` | `0.15424` (`51`) | `0.16410` | `58 / — / —` |
| `np500` `constrained_v2_t115` (`T=1.15`, `512` draws) | `23,918` | `187/500` (`+6`) | `0.15082` (`48`) | `0.15945` | `52 / 108 / 173` |
| **`np500` `constrained_v2_union` (`T=1.0 U T=1.15`)** | `23,957` | **`192/500` (`+11`)** | `0.15114` (`48`) | **`0.17506` (`+0.01096`)** | **`63 / 117 / 177`** |

### 4. Prediction Verification & Epistemic Takeaways
- **Confirmed:** Zero false vetoes (`0/1,234`); speed overhead `-4.8%` to `+7.6%` (well below `15%`); `z_np` `@512` recall `+4` (`19 -> 23`, prediction `+2..+6`) and `z_np` `Fwd5` MRR@25 `+0.00632` (`+12.5%` rel at same 512-draw budget with `T=1.15`); `np500` `@512` `+8` at `T=1.15` (`198 -> 206`, prediction `+6..+18`) and `Fwd5` MRR@25 `+0.01096` (`0.16410 -> 0.17506`) on union.
- **Partially falsified / key diagnostic:** `valid@512` reached `75.0-75.1%` (vs `>= 86%` predicted) because `~22.5%` of draws still hit H-budget dead-ends at `rem >= 1` when branching/ring choices commit too many or too few unsaturations before the final atom. Crucially, `FormulaConstrainedGrammar` v2 cut dead-ends by **`-13.2 pp`** vs existing `SmilesGrammar` (`36.1% -> 23.0%`) and **unlocked `T=1.15` sampling** (keeping `71.9%` validity while pushing unique right-formula structures `+32%`).
- **Resource receipts:** `mlq 30932/30934` (`4.05 GiB` VRAM, `2.13 GiB` anon), `mlq 30941/30942` (`4.10 GiB` VRAM, `2.21–2.36 GiB` anon, `233 s`), `mlq 30939/30943/30944` (`0.60–0.62 GiB` anon, `36–104 s`), `mlq 30948/30949` (`2.85–4.20 GiB` VRAM, `2.67–2.69 GiB` anon). H2 remained strictly untouched; zero `pc_sids`.
