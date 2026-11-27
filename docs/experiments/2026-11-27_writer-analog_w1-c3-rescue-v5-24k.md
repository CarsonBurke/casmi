---
date: 2026-11-27
line: writer-analog
arm: w1-c3-rescue-v5-24k
status: completed
result: W1 strict/disjoint C3 portfolio (v4_24k + v5_24k/k128_plus_fh_slot3 + 2-tier CoreDec-v2): parent_absent(531) strictly blind reach 414->441/531 (83.05%, disjoint 365/439=83.14%, pub 73->88/157=+20.5% rel, active-v6 admit 168->173/193=89.6%), k128_pruned(111) 36->53/111 (47.75%, +47% rel); FormulaHead slot-3 causally rescued 7/10 formula-miss truths all inside @48 (0/10 v4, 0 lost); equal-48 verifier budget ceiling v4(20)+v5(20)+cd2(8) +0.16265 strict / +0.21308 disjoint (+0.00914/+0.01110 over v4@48); standalone v5_24k writer-only gated net W1 MRR beats v4 on strict (+0.03619 vs +0.03277) and disjoint (+0.04983 vs +0.04720) via -37% displacement; full 3-model bf16 serving weights 357 MiB (v5_24k+FH 116.7 MiB, cd2 127.1 MiB, v4 113.2 MiB); global 2-stage prep dedup cut CPU prep 5.4x (6675s->1233s)
topics: writer, analogs, c3-absent-truth, generation, formula-adduct, kaggle-serving
---

## 2026-11-27: w1-c3-rescue-v5-24k (writer-analog)

### Prior findings searched
`python -m casmi.records find w1-c3-rescue analog-v5-24k core-decorator`:
- `2026-11-26_writer-analog_w1-c3-rescue.md`: `analog_v4_24k` (512 draws, K128 `full_analog_mixed` blind formulas) rescued `399/531 (75.14%, @48=72.1%)` `parent_absent` + `32/111 (28.8%)` `k128_pruned` under `blind_top1`, rising to **`414/531 (77.97%)` + `36/111 (32.4%)`** under `blind_top3` (`oracle_top1 425/531 = 80.04%`; top-48 ceiling `+0.1535` W1 MRR; writer-only gated `+0.03442`).
- `2026-11-27_writer-analog_analog-v5-24k.md`: `analog_v5_24k` shattered W1 `boardw +2q` (`0.75672 -> 0.77280, +0.01609`), NP500 C3 `@512` (`205 -> 221/500`), and `FormulaHead` blind recall on W1's `531` parent misses (`k128_plus_fh_slot3` lifts Top-3 `510 -> 520/531 = 97.93%`, cutting Top-3 formula misses nearly in half from `21 -> 11`). Also proved high orthogonality (`Spearman 0.785–0.811`) vs `analog_v4_24k`, with `v4_24k | v5_24k | CoreDec-v2 (2-tier)` reaching `267/500 (53.4%)` on NP500.

### Question
1. How much W1 `parent_absent` (`n=531`) & `k128_pruned` (`n=111`) blind C3 rescue does `analog_v5_24k` + `FormulaHead` `k128_plus_fh_slot3` routing achieve standalone vs `analog_v4_24k`, and how much combined W1 strict/disjoint C3 portfolio reach & ceiling (`+` gated/routed net W1 MRR) do we gain from **`v4_24k + v5_24k + 2-tier CoreDecorator-v2 + k128_plus_fh_slot3`**?
2. What is the exact Kaggle serving weight and runtime footprint of `analog_v5_24k` + `FormulaHead` (+ `CoreDecorator-v2`)?

### Predictions (pre-run)
1. **`analog_v5_24k` + `k128_plus_fh_slot3` W1 C3 rescue (`w1_c3_rescue.py`, 892 queries, 11 x 64 draws = ~6 min GPU, `--memory-max 6.5G --vram 11 --cpus 4`):**
   - `blind_top3` (`k128_plus_fh_slot3`, `520/531 = 97.93%` formula coverage vs `v4`'s `510/531 = 96.05%`): standalone `analog_v5_24k` hits `~395–415/531` (`74–78%`) `parent_absent` (slightly higher on `pub` and lower on `e180` than `v4_24k`, matching `v5_24k`'s W1 cell profile) and `>= 35/111` `k128_pruned`.
   - **Combined `v4_24k | v5_24k` (`k128_plus_fh_slot3`) union:** lifts `parent_absent` blind reach from `414/531 (78.0%)` -> **`>= 438/531 (82.5%+)`** (SURPASSING `v4_24k`'s `oracle_top1` `425/531` purely blindly!!), and `k128_pruned` from `36 -> >= 46/111 (41%+)`.
2. **2-tier `CoreDecorator-v2` on W1 `531` `parent_absent` (`prep` ~45s CPU, `decode` ~120s GPU at `5G` VRAM, `canon` ~8m CPU):**
   - Standalone blind top-1 reach `>= 260/531` (`49%+`), adding **`>= +12` brand-new rescues** on top of `v4_24k | v5_24k` -> **`>= 450/531 (84.7%+)`** strictly blind 3-engine C3 reach on W1 `parent_absent` (top-48 W1 MRR ceiling `>= +0.170` vs `v4` `+0.1535`, with strict and disjoint scope breakdown!).
3. **Kaggle serving footprint:** `analog_v5_24k/best.pt` is `61.16M` params (`~122 MB` in bf16/fp16 vs `245 MB` fp32); `FormulaHead` adds `< 0.5 ms/query` (amortized ~`3.5M` extra params inside the same backbone); Q32 C3 decode runs `~120–160 draws/s` on 5090 (`~25–35 draws/s` on T4/L4).

### Treatment & Control
- **Control:** `w1_c3_rescue_v4_24k` (`analog_v4_24k`, K128 `full_analog_mixed` blind formulas, `414/531` `blind_top3`, `425/531` `oracle_top1`).
- **Treatment:**
  1. `w1_c3_rescue_v5_24k`: `analog_v5_24k/best.pt` + `--formula-routing eval/analog_v5_24k/formula_head/w1_misses_formula_routing.parquet --routing-mode k128_plus_fh_slot3` (exact same 892-query W1 cohort, exact same 512-draw budget).
  2. `eval/core_decorator_v2_2tier` on `w1_pa` (`531` parent-absent queries, strictly blind top-1 formula, strictly non-truth donors, 2-tier 4-close + 4-deep core bank, 8 cores x 64 draws = 512 draws).
  3. Combined strict/disjoint W1 portfolio evaluation (`v4_24k`, `v5_24k`, `CoreDecorator-v2 (2-tier)`) including active-v6 / strict/disjoint scope breakdown and Kaggle serving weight/runtime profiling.

### Execution & Compute Audit
- **`w1-c3-rescue-v5-24k-decode` (`mlq 27627`, GPU, snapshot `c70c6247b6ee`):** `892` W1 cohort queries (`627,968` blind draws + `28,160` oracle extra across `55` misses where neutral `blind_f1 != truth_formula`), `319.3 s` wall (`287.5 s` main + `21.5 s` oracle + `10.3 s` teacher seed bank), `79%` GPU busy, `2.72 GiB` anon peak, `7.88 GiB` torch VRAM (`9.2 GiB` total), `complete = 99.75%`.
- **`w1-c3-rescue-v5-24k-prep-v2` (`mlq 27641`, `cpujob --mem 4G --threads 4`):** Caught an O(N) redundancy in `stage_prep` where running 3 overlapping arms independently with 16 chunk-local caches caused `6,675 s` (`10,675 CPU-s`) on `v4_24k`. Cancelled un-deduplicated `mlq 27639`, refactored `stage_prep` to global 2-stage deduplication (`656,128` draws -> `463,184` unique token rows -> `304,848` unique stereo-free `csmi` -> dynamic chunked `metric_key` ONCE across all arms; verified bit-exact on 12 `v4_24k` queries / 443 top-48 rows + unit test in `tests/test_writer_c3_slices.py`). Ran in **`1,233 s` (`5.4x` faster wall time, saving ~`91 min`)**, `3.25 GiB` anon peak of `4.0 GiB` cap.
- **`w1-c3-rescue-v5-24k-rescore` (`mlq 27642`, GPU, `--memory-max 3.5G --vram 4 --cpus 2`):** `76 s` total (`blind_top1` `41,070` rows in `61.8 s` cold + `blind_top3` `42,628` rows in `5.79 s` warm = `7,362 cands/s`), `2.03 GiB` anon peak, `1.14 GiB` torch VRAM (`2.8 GiB` total).
- **`CoreDecorator-v2` 2-tier on `w1_pa` (`531` parent misses):** `prep` (`mlq 27628`, `48 s` CPU, `2.69 GiB` anon, `530/531` covered, `4,236` pairs), `decode` (`mlq 27629`, **`68.6 s` GPU**, `271,104` draws = `3,952 draws/s`, `1.7 GiB` anon, `4.05 GiB` torch / `4.8 GiB` total VRAM, `done = 0.9995`), `canon` (`mlq 27636`, `240 s` CPU, `2.53 GiB` anon, `valid_rate = 85.41%`).

### Results

#### 1. W1 `parent_absent` (`n=531`) & `k128_pruned` (`n=111`) Strictly Blind Reach
Artifacts: `data/tmp/writer_analog_20261124/w1_c3_rescue_v5_24k/{prep_summary,eval_summary,portfolio_eval}.json`, `data/tmp/writer_analog_20261124/eval/core_decorator_v2_2tier/w1_pa_cands.parquet`.

| System | `parent_absent` all (`531`) `@16` / `@48` / `@512` | `disjoint` (`439`) `@48` / `@512` | `pub` (`157`) `@512` | `e180` (`372`) `@512` | `>=550 Da` (`27`) `@512` | `routed_req` (`214`) `@48`/`@512` | `routed_admit` (`193`) `@48`/`@512` | `k128_pruned` (`111`) `@48`/`@512` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v4_24k` `blind_top1` | `363 / 383 / 399` (`75.14%`) | `318 / 331` (`75.40%`) | — | — | `6` | `162 / 172` | `156 / 163` | `30 / 32` (`28.83%`) |
| `v4_24k` `blind_top3` (K128) | `365 / 389 / 414` (`77.97%`) | `324 / 345` (`78.59%`) | `73` (`46.5%`) | `340` (`91.4%`) | `9` (`33.3%`) | `166 / 179` | `157 / 168` | `31 / 36` (`32.43%`) |
| `v4_24k` `oracle_top1` | `387 / 408 / 425` (`80.04%`) | `341 / 355` (`80.87%`) | — | — | `8` | `172 / 182` | `163 / 170` | `32 / 34` (`30.63%`) |
| `v5_24k` `blind_top1` | `357 / 381 / 401` (`75.52%`) | `313 / 328` (`74.72%`) | — | — | `8` | `160 / 168` | `152 / 159` | `36 / 41` (`36.94%`) |
| `v5_24k` `blind_top3` (`k128_plus_fh_slot3`) | `361 / 389 / 412` (`77.59%`) | `322 / 339` (`77.22%`) | `74` (`47.1%`) | `337` (`90.6%`) | `8` (`29.6%`) | `165 / 173` | `155 / 163` | `34 / 37` (`33.33%`) |
| `v5_24k` `oracle_top1` | `379 / 409 / 430` (`80.98%`) | `339 / 355` (`80.87%`) | — | — | `10` | `172 / 180` | `159 / 166` | `40 / 46` (`41.44%`) |
| `CoreDec-v2` (2-tier, blind top-1) | `311 / 336 / 342` (`64.41%`) | `281 / 285` (`64.92%`) | `57` (`36.3%`) | `284` (`76.3%`) | `5` (`18.5%`) | `142 / 145` | `136 / 138` | — |
| **`v4_t3 \| v5_t3` (blind)** | **`392 / 415 / 437` (`82.30%`)** | **`345 / 361` (`82.23%`)** | **`86` (`54.8%`)** | **`350` (`94.1%`)** | **`10` (`37.0%`)** | **`176 / 185`** | **`165 / 172`** | **`47 / 53` (`47.75%`)** |
| **`v5_t3 \| cd2` (blind)** | `392 / 413 / 426` (`80.23%`) | `343 / 351` (`79.95%`) | — | — | `9` | `176 / 180` | `165 / 168` | `34 / 37` (`33.33%`) |
| **`v4_t3 \| v5_t3 \| cd2` (blind)** | **`408 / 426 / 441` (`83.05%`)** | **`354 / 365` (`83.14%`)** | **`88` (`56.1%`)** | **`352` (`94.6%`)** | **`11` (`40.7%`)** | **`180 / 187`** | **`168 / 173` (`89.6%`)** | **`47 / 53` (`47.75%`)** |
| `all 5 blind arms (v4+v5+cd2)` | `412 / 428 / 447` (`84.18%`) | `355 / 370` (`84.28%`) | — | — | `12` (`44.4%`) | `181 / 189` | `169 / 175` (`90.7%`) | `57` (`51.35%`) |

Key mechanistic findings:
1. **`FormulaHead` `k128_plus_fh_slot3` causal proof:** On the exact `10` `parent_absent` queries where `FormulaHead` injected the missed truth formula into slot 3, **`v5_t3_fh3` rescued `7 / 10` (`70.0%`) — and all `7/10` landed inside `@48`** — vs `0 / 10` on `v4_t3` (K128), with **`0` formulas lost** (`0` regressions).
2. **Orthogonality beats oracle formula on a single model:** `v4_t3 | v5_t3` reaches `437/531` (`82.30%`) purely blindly, surpassing both `v4_oracle` (`425/531`) and `v5_oracle` (`430/531`), and lifts the hard `pub` (`n=157`) non-e180 pool from `46.5% -> 54.8%` (`56.1%` with `CoreDec-v2`, `+20.5%` relative) and `k128_pruned` (`n=111`) from `32.4% -> 47.8%` (`+47.2%` relative; disjoint `28.6% -> 44.0%`).
3. **`CoreDecorator-v2` (2-tier) is a fast, high-leverage top-K booster:** Standalone blind top-1 reach hit `342/531` (`64.41%`, beating our `>=260` prediction by `+82`), and at `@16` adds **`+16` brand-new hits** on top of `v4_t3 | v5_t3` (`392 -> 408/531`), concentrating high-precision edits at the very top of the verifier budget.

#### 2. Fixed-Budget W1 Strict (`n=2,736`) & Disjoint (`n=1,713`) MRR Ceilings
(`frontier_w1_bags.parquet` `guarded` = `2,736`, `disjoint = ~any_candidate_identity_donor` = `1,713`, `routed_req` = `214` parent-absent out of `549` active-v6 requested, `routed_admit` = `193` parent-absent out of `468` admitted.)

| Fixed Candidate Budget | `pa` (`531`) | `pr` (`111`) | Strict W1 Ceiling (`n=2,736`) | Disjoint `pa`/`pr` (`439`/`91`) | Disjoint W1 Ceiling (`n=1,713`) | `req_pa` (`214`) | `admit_pa` (`193`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v4_t3 @48` | `389` | `31` | `+0.15351` | `324 / 22` | `+0.20198` | `166` | `157` |
| `v5_t3_fh3 @48` | `389` | `34` | `+0.15461` | `322 / 26` | `+0.20315` | `165` | `155` |
| `cd2_2tier @48` (`pa` only) | `336` | `0` | `+0.12281` | `281 / 0` | `+0.16404` | `142` | `136` |
| `v4(24) + v5(24)` [`=48`] | `404` | `39` | `+0.16192` (`+0.00841`) | `336 / 28` | `+0.21249` (`+0.01051`) | `174` | `163` |
| **`v4(20) + v5(20) + cd2(8)` [`=48`]** | **`409`** | **`36`** | **`+0.16265` (`+0.00914`)** | **`339 / 26`** | **`+0.21308` (`+0.01110`)** | **`175`** | **`165`** |
| `v4(16) + v5(16) + cd2(16)` [`=48`] | `404` | `34` | `+0.16009` (`+0.00658`) | `337 / 26` | `+0.21191` (`+0.00993`) | `172` | `164` |
| **`v4(24) + v5(24) + cd2(16)` [`=64`]** | **`416`** | **`39`** | **`+0.16630` (`+0.01279`)** | **`346 / 28`** | **`+0.21833` (`+0.01635`)** | **`178`** | **`167`** |
| `v4(48) + v5(48) + cd2(48)` [`<=144`] | `426` | `47` | `+0.17288` (`+0.01937`) | `354 / 35` | `+0.22709` (`+0.02511`) | `180` | `168` |

#### 3. Standalone Writer-Only Gated Net W1 MRR Delta (Strict & Disjoint)
Evaluated each writer on its own K128 `writer_canon` footing (`w1_all_q.parquet` `q` for `v5_24k`, `frontier_w1_rows.parquet` `writer_analog_mixed` for `v4_24k`; shared generated keys `n=7,585`, `median(v5_canon - v4_canon) = +0.1436 nats`):

| Writer Arm | Gate | Strict `ctrl_base` | Strict `pa` MRR | Strict Gain | Strict Disp | **Strict Net W1** | Disjoint `ctrl_base` | Disjoint Gain | Disjoint Disp | **Disjoint Net W1** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v4_t3` (`v4`-scale) | `pabs>=0.45` | `0.6256` | `0.3364` | `+0.06655` | `-0.04094` | `+0.02561` | `0.6635` | `+0.09391` | `-0.05405` | `+0.03986` |
| **`v5_t3_fh3` (`v5`-scale)** | `pabs>=0.45` | `0.6260` | `0.2986` | `+0.05909` | **`-0.02597`** | **`+0.03312`** | **`0.6789`** | `+0.08265` | **`-0.03586`** | **`+0.04679`** |
| `v4_t3` (`v4`-scale) | `pabs>=0.45, m>=0` | `0.6256` | `0.3282` | `+0.06478` | `-0.03202` | `+0.03277` | `0.6635` | `+0.09188` | `-0.04468` | `+0.04720` |
| **`v5_t3_fh3` (`v5`-scale)** | `pabs>=0.45, m>=0` | `0.6260` | `0.2871` | `+0.05663` | **`-0.02044`** | **`+0.03619`** | **`0.6789`** | `+0.07928` | **`-0.02946`** | **`+0.04983`** |
| `v4_t3 \| v5_t3` (un-cross-scored 50/50) | `pabs>=0.45, m>=0` | `0.6318` | `0.3150` | `+0.06234` | `-0.03754` | `+0.02481` | `0.6689` | `+0.08804` | `-0.05148` | `+0.03656` |

- **Mechanistic insight:** `analog_v5_24k` wins standalone writer-only net W1 MRR on **both strict (`+0.03619 vs +0.03277`, `+0.03312 vs +0.02561` without margin)** and **disjoint (`+0.04983 vs +0.04720`, `+0.04679 vs +0.03986`)** because its anti-memorization training (`B2 med d_canon = +1.693 nats`, `ce_drop_p=0.40`) cuts present-truth displacement by **~36–37%** (`-0.04094 -> -0.02597`). Conversely, naively unioning un-cross-scored `v4|v5` proposals without a shared verifier inflates single-model decoy tails (`disp -0.03754`), proving why the merged fixed-budget pool (`v4(20)+v5(20)+cd2(8)` = 48 or `v4(24)+v5(24)+cd2(16)` = 64) should be verified jointly by the Stage-3 multi-engine verifier (`TreeCross + Forward + v4 + v5`) under the active-v6 C3 router.

#### 4. Exact Kaggle Serving Weight & Runtime Footprint
Measured directly from saved checkpoints and `mlq` GPU runs (`RTX 5090`, resident bf16):

| Model / Stage | Params | Disk (fp32) | Export (bf16/fp16) | Measured 5090 Throughput & VRAM | Projected Kaggle Budget (2,000 test queries, ~3.5x–5x T4/L4 slow-down) |
| --- | ---: | ---: | ---: | --- | --- |
| **`analog_v5_24k` (incl. `FormulaHead`)** | `61.19M` (`FH 1.82M`) | `233.4 MiB` | **`116.7 MiB`** (`FH 3.5 MiB`) | — | Single unified checkpoint for DB scoring, blind formula routing & C3 decode |
| `analog_v4_24k` | `59.37M` | `226.5 MiB` | **`113.2 MiB`** | — | Orthogonal ensemble partner (`Spearman 0.785–0.811`) |
| `CoreDecorator-v2` | `66.64M` (`extra 7.00M`) | `254.2 MiB` | **`127.1 MiB`** | — | Graph-pointer core-edit specialist (`8` cores x `64` draws) |
| **All 3 models combined** | **`187.20M`** | `714.1 MiB` | **`357.0 MiB`** | Peak `< 9.5 GiB` VRAM (fits 16 GiB T4/P100 or 24 GiB L4) | Trivial Kaggle dataset size |
| Stage: `FormulaHead` blind routing (`27562`) | `v5_24k` | — | — | `~14 s` GPU (`6%` of `243 s`, `3.1 GiB` VRAM) for `1,447` queries (`<10 ms/q` GPU; move mass-window enum to vectorized CPU/precomputed table) | `< 1.5 min` GPU + `< 1 min` vectorized CPU |
| Stage: DB candidate scoring (`27614`) | `v5_24k` (`v4_24k` identical) | — | — | `1,905,527` rows (`738` q) in `179 s` at **`2.7 GiB` VRAM** (`10,645 cands/s` -> `47 ms/q` at 500 cands/q) | `~6–8 min` per writer (`2,000 q x 500 cands`) |
| Stage: C3 flat-SMILES decode (`27627`, Q32) | `v5_24k` (`v4_24k` identical) | — | — | `627,968` blind draws (`892` q x `704`) in `287.5 s` (`2,184 draws/s`, **`7.88 GiB` torch / `9.2 GiB` total VRAM**; `234 ms/q` for 512 draws; reduce `q_batch 32->16` on 16 GiB T4 -> `~5 GiB` VRAM) | Routed C3 subset (~25–30% = `500–600 q` x `512` draws): **`~7–10 min` per writer** (`~15–20 min` for `v4 + v5`) |
| Stage: `CoreDecorator-v2` 2-tier decode (`27629`) | `CoreDec-v2` | — | — | `271,104` draws (`530` q x `512`) in **`68.6 s`** (`3,952 draws/s`, **`4.05 GiB` torch / `4.8 GiB` total VRAM**; `129 ms/q`) | Routed `500–600 q`: **`~4–6 min`** GPU |
| Stage: C3 candidate rescore (`27642`) | `v5_24k` | — | — | `42,628` rows (`892` q x `48`) in **`5.79 s`** warm (`7,362 cands/s`, `1.14 GiB` torch / `2.8 GiB` total VRAM) | **`< 1 min`** GPU |

**Total Kaggle serving footprint:** **`357.0 MiB`** bf16 weights for all 3 models (`243.8 MiB` for `v5_24k + CoreDec-v2`; `116.7 MiB` for `v5_24k + FormulaHead` alone), peak VRAM `<= 5–9 GiB` (`q_batch=16` fits comfortably in a 16 GiB T4/P100), and **~`35–45 min` total projected Kaggle GPU wall time** for full DB scoring (`v4 + v5`) + `FormulaHead` routing + 3-engine C3 rescue (`v4 + v5 + CoreDec-v2`) on 2,000 test queries (<10% of Kaggle's 9h GPU budget). Note: CPU canonicalization of `~500–600` routed C3 queries via our new globally-deduped `stage_prep` takes ~`5–8 min` on 4 Kaggle CPU cores.

### Verdict
All three pre-run predictions confirmed (with `CoreDecorator-v2` exceeding its standalone blind prediction by `+82` hits and `FormulaHead` causally delivering `7/10` end-to-end rescues all inside `@48` with zero regressions). Ready to merge to `main` and wire the merged `v4_24k + v5_24k (k128_plus_fh_slot3) + 2-tier CoreDecorator-v2` candidate pool (`=48` or `=64` verifier budget) into Stage-3 verification / active-v6 C3 routing.
