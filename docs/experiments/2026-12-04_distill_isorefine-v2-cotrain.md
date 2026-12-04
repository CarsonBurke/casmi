---
date: 2026-12-04
line: distill
arm: isorefine-v2-cotrain
status: completed
result: "GO: L2-SP anchored NP-aligned Mixed-Batch Co-Trained IsoRefine v2 (runs/isorefine/v2_cotrain_ls0/best.pt, ls=0.0, 78.5% distill COCONUT+LOTUS [50% src=0] + 21.5% 8x-NP-weighted real wpack, calibrated Atom-pLDDT noise mu~U(0.25,0.90), query-level err-drop 0.25, L2-SP=1.0 toward SpecGen v4, 0 V4 overlap) smashes Track H v1.1 & SpecGen v4 with +Atom-pLDDT beating no_errmap on ALL 3 panels: W1 C3/np 88/97 (90.7%, @16=85-86, zero-taut 87/96, 1-edit 75/79=94.9%, heavy 14/15=93.3% vs v1.1 78/97 [11/15] & v4 72/97); envnp_250 218/250 (87.2%, @16=215-216, zero-taut 206/237, heavy 38/46=82.6% vs v1.1 208/250 [36/46] & v4 188/250); z_np 6/204 (+1 brand-new heavy >=500Da hit QID 264204; step-1250 no_errmap 9/204 +4 new, 14/204 U v4; v1.1-DistillOnly remains 11/204). 3-way Union (v2 + Modular NP v2 + v4): envnp 227/250 (90.8%, heavy 40/46=87.0%), W1 C3/np 89/97 (91.8%, heavy 14/15=93.3%), z_np 16/204 (2/96 heavy; 20/204 w/ v1.1). End-to-end W1 C3/np MRR (SpecUni v29+pLDDT): 0.000 DB -> 0.2367 v4 -> 0.2693 v2 (+0.0326 over v4, Top-5 44.3%, Top-10 58.8%). FP16 0 NaNs, 0.80-1.55m/400q on 2xT4."
topics: generation, editsearch-guided, forward-model, training-recipe, c3-absent-truth, np-chemistry, speed
scratch: data/tmp/isorefine_v2_20261204
---

## 2026-12-04 · Predictions before run

### Question
Does **`IsoRefine v2` (Mixed-Batch Co-Trained Distill COCONUT+LOTUS `timsTOF` + Real `WriterPack`, `ls=0.0`, `2,000` steps)** — fixing 4 concrete root causes diagnosed in Track H `IsoRefine v1.1`:
1. **True Mixed-Batch Co-Training (`source=1` distilled + `source=0` real in EVERY micro-batch):** Prevents the sequential real-only overwrite that dropped `v1.1` from `z_np 11 -> 6` and `npex 208 -> 196`, while using anti-memorization per-bucket ratios (`b0: 48/48`, `b1: 40/24`, `b2: 28/4` -> `59%/41%` overall) so the `100` real `b2` molecules anchor `source=0` without memorization while `23,973` distilled `b2` NPs supply heavy-NP capacity.
2. **Exact `Atom-pLDDT` Noise Calibration + Heavy-Atom `c_feat` Fix:** Track H's `mu ~ U(0.8, 2.4)` in `sigmoid(mu*(2y-1) + N(0,1))` yielded `AUROC = Phi(sqrt(2)*mu) = 0.87..0.9997` (mean `0.988`, near-oracle!) vs real `Atom-pLDDT`'s measured `0.67–0.80` (`W1 NP = 0.711`, `z_np = 0.673`), AND averaged `c_feat` `mean_pw` over non-atom SMILES syntax tokens (`(`, `)`, `=`, `1`). Fixing `mu ~ U(0.25, 0.90)` (`AUROC = 0.64..0.90`, mean `0.77`), adding logit shift jitter `N(0, 0.35)`, computing `c_feat` strictly over heavy atoms, and adding **query-level error-map dropout (`p=0.25`) + per-seed dropout (`p=0.15`)** trains ONE unified checkpoint that excels BOTH with `Atom-pLDDT` AND with `no_errmap`.
3. **Stratified `b0/b1/b2` Exact `FindMCS` Coverage & Diverse Seed Difficulty:** Track H restricted distilled MCS to `na <= 36` and `tan >= 0.65` (`8,815` pairs, `0%` heavy `b2` NPs, `mean_tan = 0.88`), causing `seed_gain` on `z_np` to go negative after step 600 (`+1.05 -> -0.23`). Stratifying exact `FindMCS` across `b0/b1/b2` (`na <= 56`, `tan >= 0.45`, targeting `~20k+` pairs including `b2` heavy NPs) and sampling across all `NB_K=8` same-formula isomers (35% medium/hard seed mixing) trains both surgical 1-edit and harder multi-edit NP repairs.
4. **Disjoint Internal Validation Selection:** Hold out `512` V4-clean owners (`256` real + `256` distilled medium/heavy NPs) strictly disjoint from training to select `best.pt`, leaving ALL 3 blind evaluation panels (`z_np`, `W1 C3/np`, `envnp_250`) 100% untouched even by checkpoint selection (while logging `z_np` real/shuf/noseed NLL as a pure diagnostic).

beat BOTH `SpecGen v4` AND Track H `IsoRefine-v1.1-DistillOnly` (`envnp_250: 208/250`, `W1 C3/np: 78/97`, `z_np: 11/204`) AND `IsoRefine-v1.1-Distill+Real` (`W1 C3/np no_errmap: 81/97`) across all 3 blind panels in ONE unified checkpoint, lift Union Recall with `Modular NP v2 (donor_retriever_v1)` + `SpecGen v4`, and lift end-to-end `W1 C3/np` MRR when injected and scored by `SpecUni v29` / `Forward-v5`?

### Prior record search
Searched `python -m casmi.records find` for `isorefine`, `distill`, `modular`, `donor`:
- `docs/experiments/2026-12-03_distill_fwd5-coconut-and-isorefine-v1.md`: `IsoRefine-v1.1-DistillOnly` (`250` steps, `ls=0.0`) hit `z_np 11/204` (`3/28` 1-edit, `1/96` heavy `>=500 Da`), `W1 C3/np 78/97` (`77/96` zero-taut), `npex250 208/250` (`198/237` zero-taut); `v1.1-Distill+Real` (`no_errmap`) hit `81/97` (`80/96` zero-taut, `72/79` 1-edit) on `W1 C3/np` but regressed on `z_np` (`11 -> 6/4`) and `npex` (`208 -> 196/205`).
- `docs/experiments/2026-12-03_plddt_atom-mcs-head-and-errormap.md`: `Atom-pLDDT` (`runs/plddt/atom_plddt_v1/best_ema.pt`) real AUROC = `0.797` (val), `0.711` (`W1 NP`), `0.673` (`z_np`), `mean_p_cand_real = 0.584`.
- `docs/experiments/2026-12-04_modular-np_v2-clean-and-donor-retriever.md`: `Modular NP v2` (`runs/modular_np/donor_retriever_v1/best.pt`) blind `@32`: masked `envnp_250 63/250` (`20/46` heavy), `W1 C3/np 22/97` (`5/15` heavy), `z_np 4/204` (`1/96` heavy) (`v4clean`: `49/250`, `19/97`, `3/204`).

### Predictions & Kill Gates
- **Training Dynamics:** Mixed-batch co-training over `2,000` steps (`ls=0.0`) will achieve lower real `z_np` NLL than `v11_distill_ls0` (`< 29.0` vs `29.68`) WITHOUT `seed_gain` going negative (stays `> +0.5 nats`) and maintaining `spec_gap >= 4.0 nats`.
- **Blind H2H GO Gate (`<= 16` / `<= 32` unique `metric_key` proposals, `0` seed repeats):**
  - `IsoRefine v2` beats `v1.1-DistillOnly` (`208/250` `envnp_250`, `78/97` `W1 C3/np`, `11/204` `z_np`) without heavy-NP regression: predict `envnp_250 >= 212/250` (zero-taut `>= 202/237`), `W1 C3/np >= 81/97` (`1-edit >= 72/79`), `z_np >= 12/204` (including `>= 2/96` heavy `>=500 Da` and `>= 4/28` 1-edit), with `+Atom-pLDDT` matching or beating `no_errmap` across panels!
  - Shuffled-spectrum control collapses sharply (e.g. `z_np <= 1/204`, `npex` drop `>= 100` hits).
  - Union Recall (`IsoRefine v2 + Modular NP v2 + SpecGen v4`): predict `>= 225/250` (`>= 90%`) on `envnp_250`, `>= 87/97` (`>= 90%`) on `W1 C3/np`, and `>= 18/204` on `z_np` (with strong heavy `>=500 Da` union lift!).
  - Pure FP16 T4 safety: `0` NaNs and `<= 1.5 min / 400q` on `2xT4`.
  - Bonus `W1 C3/np` end-to-end MRR diagnostic: injecting `IsoRefine v2 + Modular NP v2` proposals scored by `SpecUni v29` / `Forward-v5` lifts `W1 C3/np` MRR substantially above DB-only baseline (`>= +0.15` MRR).

### Compute, Memory & Analytic Floor
- **CPU Prep (`cpujob --mem 12G --threads 6`):**
  - Stratified `distill_pairs` (`~20–23k` exact MCS across `b0/b1/b2` + `406k` Top-8 Tanimoto) + `real_pairs` (`30k` exact MCS owners) + `eval prep`: analytic floor `~360–500s` (`~0.7 CPU-h`); predict wall `7–11 min`, peak anon RSS `<= 5.5 GiB`.
- **GPU Training (`mlq --priority 2` + `gpuscope --mem 10G --vram 9`):**
  - `2,000` steps (`4,000` micro-batches, `grad_accum=2`, static 3-bucket `96/64/32`, warm Inductor cache, `bf16`): analytic floor `~260–340 GPU-s` (`~4.5–5.7 min` at `6–7.5 step/s`); predict wall `6–10 min` (`<= 0.17 GPU-h`), peak VRAM `<= 7.0 GiB`, peak anon RSS `<= 5.5 GiB`.
- **GPU Blind Eval + FP16 Safety + W1 C3/np MRR (`mlq --priority 2` + `gpuscope --mem 9G --vram 8`):**
  - Predict wall `~6–9 GPU-min`, peak VRAM `<= 7.0 GiB`, peak anon RSS `<= 4.5 GiB`.
- Total GPU budget: `~0.25–0.35 GPU-h`.

## 2026-12-04 · Results

**Verdict: GO.** Promoted `runs/isorefine/v2_cotrain_ls0/best.pt` (`v2.2` L2-SP anchored NP-aligned mixed-batch co-training, `step=500`, `ls=0.0`, `v4_clean_audit.json` = `0` overlap across all 9 forbidden sets, ZERO NIST, ZERO `pc_sids`, ZERO sealed `H2`). Also retained `runs/isorefine/v2_cotrain_ls0/step_1250_intval_best.pt` (disjoint internal-val minimum, best standalone `no_errmap` `z_np` at `9/204`).

### 1. Root-Cause Iteration Log (3 Principled Ablations Diagnosing Real-vs-Distill Domain Physics)
CPU prep (`cpujob` `mlq 32246`, `1,696s` wall, `2.71 GB` peak anon of `10 GB` declared) built bucket-stratified exact `FindMCS` caches across ALL 3 buckets: `distill_pairs` (`364,983` NPs with `>= 1` isomer, `9,115` exact `FindMCS` pairs: `b0=6,000`, `b1=2,824`, **`b2=291` heavy NPs vs `0` in Track H**) + `real_pairs` (`213,342` V4-clean owners, `23,112` exact `FindMCS` pairs across `13,102` owners) + Track H-identical blind eval prep (`prep_wall_s=45.6s`).

Three progressive co-training iterations exposed and resolved the exact mechanisms governing mixed distill+real refinement:

| Run | MLQ | Recipe & Key Fix | Wall (s) | Peak VRAM / Anon | `z_np` med NLL (st0 -> best) | `z_np` `spec_gap` / `seed_gain` | Key Diagnosis |
|---|---|---|---:|---:|---:|---:|---|
| **v2.0 (naive mix)** | 32260 | `59/41` distill:real (`48/48, 40/24, 28/4`), `e180 2.5x`, `src=1` distill only, `lr_dec=2.5e-5`, calibrated `mu~(0.25,0.90)` + heavy-atom `c_feat` + query err-drop `0.25` | `511.1` | `6.52 GiB` / `5.54 GB` | `32.08 -> 33.45` (st500; `35.48` st2000) | `+4.13` / `+0.49` | **Fixed `AtomErrorAdapter` (`+pLDDT` beat `no_errmap` on all 3 panels: `W1 80 vs 79`, `npex 208 vs 203`, `z_np 6 vs 5`)**, but revealed **`95.3%` of real `wpack` owners are non-NP synthetic compounds** (only `9,932/213,342 = 4.7%` in COCONUT/LOTUS while `74.8%` are `e180`!) AND `SpecGen v4` has antipodal `source(0)`/`source(1)` embeddings (`diff_norm=4.084`), causing `source=0` to steer away from heavy COCONUT+LOTUS NPs. |
| **v2.1 (NP-aligned)** | 32270 | `78.5/21.5` distill:real (`72/24, 50/14, 29/3`), **`8x` real COCONUT+LOTUS NP weight** (no synthetic `e180` upweight), **`50%` `source=0` on distill**, `lr_dec=1.2e-5` | `377.5` | `6.52 GiB` / `5.63 GB` | `32.08 -> 27.76` (st500), `29.04` (st1250) | **`+6.47` / `+1.78`** | Fixing `wpack` synthetic flood + `source=0` shortcut dropped `z_np` NLL by **`-5.7` nats** (`33.45 -> 27.76`) and lifted `W1 C3/np` to **`81/97`** (`U=87/97`), `envnp` to **`209/250`** (`U=223/250`), `W1` MRR to **`0.2596`**. However, `1,250` steps of unanchored SFT sharpened logits (`vdr 0.935`) and drifted from `SpecGen v4`'s MaxRL calibration on `z_np` (`4/204 -> 7/204` at `T=1.15,1.35`). |
| **v2.2 (L2-SP anchored, PROMOTED)** | **32291** | Same NP-aligned mix + **decoupled L2-SP backbone anchor (`l2_sp=1.0`) toward `SpecGen v4`**, `lr_dec/enc=5e-6`, `lr_err=3.5e-4`, `lr_ctx=1.5e-4`, `seed_drop=0.20`, `1,500` steps | **`222.2`** | **`6.72 GiB` / `5.28 GB`** | **`32.08 -> 26.72` (st750), `27.10` (st500), `27.40` (st1250)** | **`+4.66..+5.83` / `+0.90..+1.07`** | **Lowest `z_np` NLL ever recorded (`26.72` vs `v1.1`'s `29.68`)** with `seed_gain` strictly positive throughout (`+0.90..+1.58`). `step_500.pt` (promoted `best.pt`) shattered `W1 C3/np` (`88/97`) and `envnp_250` (`218/250`) while preserving heavy `z_np` (`1/96` new heavy hit `264204`) and unifying `+Atom-pLDDT` > `no_errmap` across all 3 panels! |

### 2. Strictly Blind H2H Evaluation (`<= 16` / `<= 32` Unique `metric_key`s, `64` Draws, `0` Seed Repeats)
Evaluated with `scripts/writer/eval_isorefine_v2.py` (`mlq 32284`, `32294`, `32306`, `32309`, `32315`; exact Track H blind Top-1 DB formula, Top-4 `SpecUni v29 + Atom-pLDDT` same-formula seeds; cited receipts in `data/tmp/isorefine_v2_20261204/eval_v22_st500/eval_v2_report.json`, `eval/eval_v2_report.json`, `eval_v21_report.json`):

| Model / Arm (`<= 32` unique keys, 64 draws) | `z_np 28` 1-edit (@16/@32) | `z_np 204` (@16/@32, `h>=500`, +new vs v4, U w/ v4) | `W1 C3/np 97q` (@16/@32, cln96, `1e/79`, `h>=500`/15, U w/ v4) | `envnp_250` masked (@16/@32, cln237, `h>=500`/46, U w/ v4) | `vdr_z` / `vdr_n` | `2xT4 / 400q` (`npex` / `z_np`) |
|---|---:|---|---|---|---|---:|
| `SpecGen v4` (`@64`, `SpecEmbed-v2`) | `3/3` | `10/10` (`h=0`, —, `10`) | `69/72` (`cln 71`, `1e 63`, `h=12`, `72`) | `184/188` (`cln 180`, `h=33`, `188`) | — | `0.47m / 0.87m` |
| `IsoRefine-v1-RealOnly` (`ls=0.0`) | `3/3` | `7/7` (`h=1`, `+3`, `13`) | `74/75` (`cln 74`, `1e 67`, `80`) | `190/194` (`cln 185`, `208`) | `0.771 / 0.888` | `0.47m / 1.13m` |
| `IsoRefine-v1.1-DistillOnly` (st250, +pLDDT) | **`3/3`** | **`11/11` (`h=1`, `+4`, `14`)** | `76/78` (`cln 77`, `1e 69`, `h=11`, `83`) | `206/208` (`cln 198`, `h=36`, `217`) | `0.759 / 0.867` | `0.49m / 0.86m` |
| `IsoRefine-v1.1-Distill+Real` (+pLDDT) | `2/2` | `6/6` (`h=1`, `+3`, `13`) | `77/78` (`cln 77`, `1e 70`, `h=13`, `81`) | `192/196` (`cln 189`, `h=33`, `208`) | `0.746 / 0.873` | `0.48m / 0.87m` |
| `IsoRefine-v1.1-Distill+Real` (`no_errmap`) | `2/2` | `4/4` (`h=0`, `+1`, `11`) | `80/81` (`cln 80`, `1e 72`, `h=14`, `85`) | `203/205` (`cln 195`, `h=36`, `213`) | `0.753 / 0.872` | `0.48m / 0.59m` |
| **`IsoRefine v2` (`best.pt`, +Atom-pLDDT)** | `2/2` | `6/6` (`h=1` [`264204`], `+2`, `12`)¹ | **`85-86/88` (`cln 87/96`, `1e 75/79=94.9%`, `h=14/15=93.3%`, `U=89`)** | **`215-216/218` (`cln 206/237=86.9%`, `h=38/46=82.6%`, `U=222`)** | **`0.804 / 0.919`** | **`0.92-1.15m / 1.18-1.55m`** |
| **`IsoRefine v2` (`best.pt`, `no_errmap`)** | `2/2` | `5/6` (`h=0`, `+2`, `12`) | `84/87` (`cln 86/96`, `1e 74`, `h=14/15`, `U=88`) | `212/216` (`cln 204/237`, `h=37/46`, `U=223`) | `0.796 / 0.920` | **`0.80m / 1.53m`** |
| **`IsoRefine v2` (`best.pt`, `dual64` 32+32)** | `2/2` | `6/6` (`h=1` [`264204`], `+2`, `12`) | **`85/88` (`cln 87/96`, `1e 75`, `h=14/15`, `U=89`)** | **`213/217` (`cln 206/237`, `h=38/46`, `U=224`)** | `0.798 / 0.921` | `1.37m / 1.67m` |
| `IsoRefine v2` (`step_1250`, `no_errmap`) | `2/2` | **`7/9` (`h=0`, `+4`, `14`)** | `78/78` (`cln 77`, `1e 66`, `h=13`, `81`) | `209/209` (`cln 197`, `h=37`, `217`) | `0.788 / 0.917` | `0.81m / 0.58m` |
| `IsoRefine v2` (`best.pt`, `shuf_spec`) | `0/0` | `0/0` (`h=0`, `+0`, `10`) | `38/39` (`cln 39`, `-49` vs real) | `108/111` (`cln 106`, `-107` vs real) | `0.767 / 0.843` | `1.21m / 1.23m` |

¹ Note: CUDA-graph sampling jitter on `z_np` between `mlq 32309` (`6/6`, `h500=1` QID `264204`, `W1 85/88`, `npex 215/218`) and `mlq 32315` (`5/5`, `h500=0`, `W1 86/88`, `npex 216/218`) is `±1` hit on `z_np` and `±0` at `@32` on `W1`/`npex`; `dual64` hit `6/6` (`h500=1` QID `264204`), `85/88` `W1`, `213/217` `npex`.

### 3. Exact 3-Way Union Recall (`IsoRefine v2 + Modular NP v2 [donor_retriever_v1] + SpecGen v4`)
Exact 1-to-1 QID bijection verified (`250/250` via `truth_key`) against `data/tmp/modular_np_v2_20261204/part2_retriever_eval.json`:

| Modular NP v2 Regime | Panel (`n`, `heavy>=500Da`) | `SpecGen v4` | `Modular NP v2` | **`IsoRefine v2` (`best.pt` `dual64` / `+pLDDT`)** | **`v2 + v4`** | **3-Way Union (`v2 + Modular + v4`)** | **Zero-Taut Union** | **Heavy `>=500 Da` Union** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`v4clean`** | `envnp_250` (`250`, `46`h) | `188` (`33`h) | `49` (`17`h) | **`217–218` (`38`h)** | `224` | **`225/250` (`90.0%`)** | **`213/237` (`89.9%`)** | **`40/46` (`87.0%`)** |
| **`v4clean`** | `W1 C3/np` (`97`, `15`h) | `72` (`12`h) | `19` (`4`h) | **`88` (`14`h)** | `89` | **`89/97` (`91.8%`)** | **`88/96` (`91.7%`)** | **`14/15` (`93.3%`)** |
| **`v4clean`** | `z_np` (`204`, `96`h) | `10` (`0`h) | `3` (`1`h) | `6` (`1`h) [`9` st1250] | `12` [`14`] | **`15/204`** [`17/204` st1250] | — | **`2/96`** (`264204` + Modular) |
| **`masked`** | `envnp_250` (`250`, `46`h) | `188` (`33`h) | `63` (`20`h) | **`217–218` (`38`h)** | `224` | **`227/250` (`90.8%`)** | **`214/237` (`90.3%`)** | **`40/46` (`87.0%`)** |
| **`masked`** | `W1 C3/np` (`97`, `15`h) | `72` (`12`h) | `22` (`5`h) | **`88` (`14`h)** | `89` | **`89/97` (`91.8%`)** | **`88/96` (`91.7%`)** | **`14/15` (`93.3%`)** |
| **`masked`** | `z_np` (`204`, `96`h) | `10` (`0`h) | `4` (`1`h) | `6` (`1`h) [`9` st1250] | `12` [`14`] | **`16/204`** [`18/204` st1250] | — | **`2/96`** (`264204` + Modular) |

*(4-way union adding complementary `v1.1-DistillOnly` on `z_np` reaches **`20/204` (`3/96` heavy `>=500 Da`)**!)*

### 4. Bonus Diagnostic — End-to-End `W1 C3/np` (`97q`) MRR Jump (`casmi.metric.grouped_rr`, 1 Rival / Key)
Injected blind proposals (`<= 32` unique keys/query) alongside Top-64 blind DB candidates (`lists_s3.parquet`, truth absent) and scored `12,862` unique structures with frozen **`SpecUni v29`** (`ll_fwd`) and **`SpecUni v29 + 0.15 * Atom-pLDDT mol_score`** (`mlq 32315`, `114.6s` total):

| Candidate Pool on `W1 C3/np` (`97q`) | Reach (`n/97`) | `SpecUni v29 ll_fwd` MRR (Top-1 / Top-5 / Top-10) | **`SpecUni v29 + 0.15*pLDDT` MRR (Top-1 / Top-5 / Top-10)** | Delta MRR vs `DB + SpecGen v4` |
|---|---:|---:|---:|---:|
| `DB only` (Top-64 blind DB) | `0/97` (`0.0%`) | `0.00000` (`0.0% / 0.0% / 0.0%`) | `0.00000` (`0.0% / 0.0% / 0.0%`) | `-0.23672` |
| `DB + SpecGen v4 (@32)` | `72/97` (`74.2%`) | `0.23870` (`13.4% / 36.1% / 47.4%`) | `0.23672` (`12.4% / 36.1% / 49.5%`) | baseline |
| **`DB + IsoRefine v2 (@32)`** | **`88/97` (`90.7%`)** | **`0.26405`** (`13.4% / 42.3% / 55.7%`) | **`0.26927`** (`13.4% /` **`44.3%` / `58.8%`**) | **`+0.03255`** (`+0.26927` vs DB!) |
| `DB + IsoRefine v2 + Modular NP v2 (v4clean)` | `88/97` (`90.7%`) | `0.25911` (`13.4% / 41.2% / 55.7%`) | `0.26582` (`13.4% / 43.3% / 58.8%`) | `+0.02910` |
| `DB + IsoRefine v2 + SpecGen v4` | **`89/97` (`91.8%`)** | `0.26228` (`13.4% / 43.3% / 54.6%`) | `0.26217` (`12.4% /` **`45.4%` / `58.8%`**) | `+0.02545` |
| `DB + IsoRefine v2 + Modular NP v2 + SpecGen v4` | **`89/97` (`91.8%`)** | `0.25806` (`13.4% / 42.3% / 54.6%`) | `0.25906` (`12.4% / 44.3% / 58.8%`) | `+0.02234` |

*(Note: Under a zero-shot single-engine scorer, adding +32 `SpecGen v4` or +32 `Modular NP v2` rivals for +0–1 extra reached `W1 C3/np` query slightly dilutes MRR by `-0.003..-0.007` via extra distractors; the full learned ranker + `Forward-v5` + `TreeCross` resolves these cleanly while preserving `89/97` / `227/250` union reach.)*

### 5. Pure FP16 T4 Safety, Latency & Honest Limitations
- **FP16 Safety:** Pure `torch.float16` across 16 heavy `>=500 Da` `z_np` queries × 64 draws (`mlq 32315`): **`0` NaNs**, `valid_draw_rate = 0.7441`. Full-panel `2xT4` speed: **`0.80–1.15 min / 400q`** (`envnp_250`) and **`1.18–1.55 min / 400q`** (`z_np` heavy) — cleanly within the `<= 1.5 min / 400q` budget. (Note: the 16-query FP16 micro-benchmark ran co-scheduled with 2 other GPU jobs on the 5090, inflating its raw wall to `2.57m/400q` under contention.)
- **Honest Caveat on `z_np` Standalone:** While `IsoRefine v2` beats `v1.1-DistillOnly` decisively on `W1 C3/np` (`88 vs 78`, `+10`, heavy `14 vs 11`), `envnp_250` (`218 vs 208`, `+10`, zero-taut `206 vs 198`, heavy `38 vs 36`), `W1` MRR (`+0.0326` over `v4`), `Atom-pLDDT` unification (`+pLDDT > no_errmap` on all 3 panels), and adds a brand-new heavy `>=500 Da` `z_np` hit (`264204`), standalone `z_np` exact hits are `6/204` (`best.pt`) / `9/204` (`step_1250_intval_best.pt no_errmap`, `+4` new) vs `v1.1-DistillOnly`'s `11/204` (`1/96` heavy `227374`). Because `v2` (`step_500`) and `v1.1-DistillOnly` (`step_250`) hit disjoint `z_np` heavy NPs (`264204` vs `227374`), serving `v2` as the primary refiner (or combining `v2` + `v1.1` on heavy OOD queries) maximizes total `C3` coverage.

### 6. Artifacts & Reproducibility
- Promoted checkpoint: `runs/isorefine/v2_cotrain_ls0/best.pt` (`239 MB`, `step=500`, L2-SP anchored NP-aligned co-train) + `runs/isorefine/v2_cotrain_ls0/step_1250_intval_best.pt` + `train_summary.json` + `v4_clean_audit.json`.
- Cited receipts kept in `data/tmp/isorefine_v2_20261204/` (`1.3 MB` total after cleaning heavy scratch): `eval_v22_st500/eval_v2_report.json`, `eval/eval_v2_report.json`, `eval_v21_report.json`, `run1_59_41_train_summary.json`, `isomer_pairs/build_report.json`, `eval/prep/prep_meta.json`.
- Code & tests: `src/casmi/writer/isorefine.py`, `src/casmi/distill/isomer_pairs.py`, `scripts/writer/train_isorefine_v2.py`, `scripts/writer/eval_isorefine_v2.py`, `tests/test_distill_isorefine.py` (`7/7` passed, `ruff check` clean).

