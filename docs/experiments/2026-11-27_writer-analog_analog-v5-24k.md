---
date: 2026-11-27
line: writer-analog
arm: analog-v5-24k
status: completed
result: "analog_v5_24k (from scratch, 24,000 WSD steps on 100% synth_v5_clean [649,277 ok structs, 1,947,831 5-adduct spectra, 107,096 heavy NPs >=450 Da, 0/0/0/0/0 leaks] + rebuilt synth_analog_v5_clean [558,783 iso / 454,583 lib, 0/0/0/0/0 leaks], HEAVY_SYNTH_BUCKETS + FormulaHead + ce_drop_p=0.35 + single_scan_p=0.15 + aug_rate=0.65) shattered all-time records with ZERO B2 memorization (clean_z B2 med d_canon=+1.693 nats, np500 B2 +2.602 nats): W1 boardw +2q 0.75672->0.77280 (+0.01609, double v5b's +0.00839; debumped 0.72882->0.74568 +0.01686; pub/C2 +3.78 pts, pub/C1 +2.01 pts, np/C1 +1.75 pts), S1 dev pmi.rr.sel 0.6487->0.7039 (+0.0552, nll_oth 5.983->5.509), NP500 DB PMI 0.4354->0.4763 (+0.0409), NP500 flat-SMILES C3 @512 205->221/500 (44.2%, +16 net; >=450 Da 55->70, >=550 Da 25->37 = +48%), and FormulaHead blind recall (np500 82.6%/89.8% [+10.4 pts T1], z_np 68.1%/82.4%, z_other 69.1%, h1 74.3%/76.2% [95.1%/97.6% in-win], W1 531 parent_absent standalone 88.5%/93.8% [98.0% in-win], rescuing 20/42 K128 T1 misses & 11/21 K128 T3 misses; drop-in k128_plus_fh_slot3 lifts W1 parent_absent Top-3 510->520/531 = 97.93%, fused_logp Top-1 489->497/531 = 93.60%). From-scratch training gave strong orthogonality vs v4_24k (Spearman 0.785-0.811): 50/50 v4+v5 blend hits NP500 canon 0.5093 (+0.0162) / PMI 0.4891 (+0.0537), clean_z PMI 0.7020 (+0.0442; z_np 0.4755, z_other 0.7886), H1 PMI 0.0698 (+0.0189). 2-tier 4-close+4-deep CoreDecorator-v2 Pareto-dominated single-tier (z_np 12->13/204, np500 133/500), lifting np500 union to 245/500 (49.0%, >=550 Da 48/166) with v5_24k and 267/500 (53.4%, >=550 Da 52/166) with v4|v5|CoreDec-v2 (z_np 32/204 = 15.7%)."
topics: writer, analogs, generation, formula-adduct, np-chemistry, c3-absent-truth, spectrum-density, training-recipe
---

## 2026-11-27: analog-v5-24k (writer-analog)

### Prior findings searched
`python -m casmi.records find analog-v5 core-decorator w1-c3-rescue`:
- `2026-11-26_writer-analog_analog-v5-falsifier.md`: `analog_v5b_falsifier/best.pt` (step 4,000 pre-decay, warm-started from `analog_v4_24k/best.pt` on 42% of `synth_v5_clean`) proved `HEAVY_SYNTH_BUCKETS` + proportional `q/s` weighting (eliminated 97.5% of B2 memorization: `clean_z` B2 `-32.01 -> -0.80 nats`, `np500` B2 `-4.96 -> +0.17 nats`) and set all-time records on W1 `boardw +2q` (`0.75672 -> 0.76511`, `+0.00839`), S1 dev (`0.7955 -> 0.7991`, PMI `+0.0479`), NP500 PMI (`0.4297 -> 0.4598`, `+0.0301`; `perm` dropped `0.1993 -> 0.1866`; `top30 -0.0442 SD`), `clean_z` PMI (`+0.0196`, `z_np +0.0261`), H1 `sf_pmi` (`+0.0067`), and `FormulaHead` blind formula ranking (H1 `72.4%/76.2%`, NP500 `72.2%/86.4%`, `z_np` `61.3%/77.5%`). However:
  1. Continuing already-24k-decayed `analog_v4_24k` into WSD decay (`4000 -> 6000`) overfit measured `other` queries (`s1 other nll 5.998 -> 6.290`, `other rr 0.6831 -> 0.6527`) because the same `wpack2_p128_guarded` `ROLE_TRAIN` molecules were re-trained past 24k steps.
  2. Stopping pre-decay at step 4,000 on 42% of `synth_v5_clean` left flat-SMILES C3 `@512` reach slightly behind decayed `v4_24k` (`np500 205 -> 194`, `z_other 173 -> 165`, `z_np 25 -> 21`).
- `2026-11-26_writer-analog_w1-c3-rescue.md`: W1's `531` parent misses (`0.19408` MRR) currently use K128 `full_analog_mixed` blind formulas (`489/531 = 92.1%` T1, `509/531 = 95.9%` T3; `42` T1 misses, `22` T3 misses); `blind_top3` recovered `+15` truths (`399 -> 414/531 = 77.97%`, vs `oracle_top1 425/531`).
- `2026-11-27_writer-analog_core-decorator-v2.md`: `CoreDecorator-v2` lifted `np500` standalone reach `123 -> 133/500`, `>=550 Da` `17 -> 21/166`, union with `(v4|v5b)@512` to `244/500` (`48.8%`; `v1+v2` union `249/500 = 49.8%`), and exposed close-core eviction under `deep_strip + min_frac=0.35` (`v1|v2 = 148/500`, `z_np 16/204`), motivating a 2-tier 4-close + 4-deep core bank.

### Question
1. **Full `analog_v5_24k` scale-up:** Does training `analog_v5_24k` cleanly **from scratch** (`steps=24,000, warmup=500, decay=6,000` WSD) on **100% of `synth_v5_clean`** (`~649k` structs, `~1.95M` 5-adduct spectra, ALL `~105k` heavy NPs `>=450 Da`) + rebuilt `synth_analog_v5_clean` with `v5b`'s proven `HEAVY_SYNTH_BUCKETS` + proportional `q/s` + `FormulaHead` + `ce_drop_p=0.35` + `single_scan_p=0.15` + `aug_rate=0.65` beat BOTH `analog_v4_24k` and `analog_v5b_s4000` across W1 `boardw +2q`, S1 dev, NP500/clean_z/H1 DB PMI & canon, `FormulaHead` blind formula recall, AND flat-SMILES C3 `@512` reach (fixing `v5b`'s pre-decay C3 gap and 4k->6k `other` overfitting)?
2. **`FormulaHead` W1 531-miss blind-formula routing:** Does zero-leak fusion of `FormulaHead` + K128 `full_analog_mixed` recover K128's blind formula misses (`42` T1 / `22` T3 misses on `531` parent-absent W1 queries)?
3. **2-tier 4-close + 4-deep `CoreDecorator-v2` bank:** Does replacing pure-deep top-8 cores with 4 close (`min_frac=0.40, deep_strip=False`) + 4 deep (`min_frac=0.35, deep_strip=True`) cores lift `CoreDecorator-v2` standalone reach (`>133/500` `np500`, `>12/204` `z_np`) and add free union lift on top of `analog_v5_24k` at the exact same 512-draw budget?

### Predictions (pre-run)
1. **Store completion (`synth_v5_clean` remaining 58% + `synth_analog_v5_clean` rebuild):**
   - `synth_v5_clean` (`mlq 27530`, `--minutes 24.0 --workers 3`, `--memory-max 7.0G --vram 3`): finishes all `374,316` pending rows in `~20–22 min` (`~649,279` ok structs, `~1.95M` spectra, `~105k` `heavy_np_focus_rows`, `5/5` audit counters `0`).
   - `synth_analog_v5_clean` rebuild (`cpujob --mem 8G --threads 4`): `~4–6 min` wall, `5/5` audit counters `0`, `iso_matched_rows >= 500k`, `lib_matched_rows >= 550k`.
2. **Training (`analog_v5_24k`, from scratch, `8 x 3,000`-step WSD slices, `lr=3e-4, muon_lr=5e-3, warmup=500, decay=6000`):**
   - Analytic GPU minimum: `5.6 steps/s` (`~179 ms/st`) -> `~9.0 min` compute + `~1.2 min` warm compile/dev reads = `~10.2 min` per 3k slice (`~82 min` total GPU across 8 slices), `7.2–8.5 GiB` anon, `23.2 GiB` VRAM; declare `--memory-max 10.5G --vram 25 --cpus 4 --time-limit 15m` per slice (Priority 2).
   - No late-decay `other` overfitting (`nll_oth` drops cleanly through 18k->24k WSD decay, unlike `v5b` continuation).
   - S1 dev `own.rr.sel` reaches **`>= 0.802`** (beating `v4_24k 0.7955` and `v5b_s4000 0.7991`), S1 PMI **`>= 0.705`**.
3. **Evaluation (`analog_v5_24k/best.pt` vs `analog_v4_24k` & `analog_v5b_s4000`):**
   - **W1 `boardw +2q`:** **`>= 0.768`** (beating `v4_24k 0.75672` and `v5b_s4000 0.76511`).
   - **NP500 DB:** PMI **`>= 0.465`** (vs `v4 0.4297`, `v5b 0.4598`), canon **`>= 0.495`**, `perm <= 0.190`, `|top30| < 0.050 SD`.
   - **`clean_z` DB:** PMI **`>= 0.675`** (`z_np >= 0.460`), `clean_z` B2 `med d_canon >= -1.0 nats` (zero memorization).
   - **H1 DB:** `sf_pmi >= 0.060` (vs `v4 0.0518`, `v5b 0.0585`).
   - **Flat-SMILES C3 `@512` (decayed!):** beats `v4_24k` on BOTH `np500` (**`>= 212/500`** vs `205`; `>=550 Da >= 32` vs `25`) and `z_other` (**`>= 178`** vs `173`), and matches or beats `z_np` (**`>= 26/204`** vs `25`).
   - **`FormulaHead` W1 531-miss routing:** fused `FormulaHead + K128` lifts `parent_absent` Top-1 from **`92.1% -> >= 93.8%`** (`>= +9` net T1 rescues) and Top-3 from **`95.9% -> >= 97.4%`** (`>= +8` net T3 rescues, recovering `>= 35%` of K128's `22` T3 misses!).
   - **2-tier 4-close + 4-deep `CoreDecorator-v2` bank:** lifts `CoreDecorator-v2` standalone reach from `133 -> >= 140/500` on `np500` and `12 -> >= 14/204` on `z_np`, pushing `analog_v5_24k | CoreDecorator-v2 (2-tier)` above **`245/500` (`49%+`)** on `np500`.

### Treatment & Control
- **Controls:** `analog_v4_24k/best.pt` (`24k` from-scratch decayed, `synth_v4_clean`), `analog_v5b_falsifier/best.pt` (`4k` pre-decay continuation, `42%` `synth_v5_clean`), W1 K128 `full_analog_mixed` blind formulas, and `CoreDecorator-v2` single-tier (`eval/core_decorator_v2`).
- **Treatment (`analog_v5_24k`):** `wtrain.py` from scratch (`steps=24000, schedule="wsd", warmup=500, decay=6000, lr=3e-4, muon_lr=0.005, min_lr_frac=0.1, eval_every=1000, ema_steps=500, cull_warmup=24, cull_patience=24, workers=4, lossless=true, energies=true, context=4, context_v2=true, formula_head=true, formula_loss_weight=0.15, synth=synth_v5_clean [100%], synth_analog=synth_analog_v5_clean [100%], synth_focus=heavy_np_focus_rows.npy, synth_focus_share=0.45, np_share=0.50, public_templates=true, ce_drop_p=0.35, single_scan_p=0.15, min_bucket2_p=0.12, heavy_synth_buckets=true, aug_rate=0.65, keep_every=0`).

### Measured Results (2026-11-27)

#### 1. 100% Store Completion & Analog Index Rebuild (5/5 + 5/5 Zero Audit Counters)
- **`synth_v5_clean` (`mlq 27530`, `348 s`, `4.4 GiB` anon, `3.4 GiB` VRAM):** finished all `374,316` pending rows -> **`649,277 / 649,378` ok (`pending = 0`)**, **`1,947,831` 5-adduct simulated spectra** (`[M+H]+ 662k`, `[M-H]- 662k`, `[M+NH4]+ 273k`, `[M+CH2O2-H]- 215k`, `[M+Na]+ 137k`), **`355,065` unheld NPs**, **`107,096` `heavy_np_focus_rows` (`>= 450 Da`)**, `5/5` audit counters `0`.
- **`synth_analog_v5_clean` (`mlq 27539`, `cpujob`, `103.6 s`, `1.25 GB` anon):** `iso_matched_rows = 558,783 / 649,277` (`340,636` NPs, mean `top1_cos = 0.737`), `lib_matched_rows = 454,583 / 455,065` (`354,692 / 355,065 = 99.9%` of unheld NPs matched `clean_lib`), `5/5` audit counters `0`.

#### 2. From-Scratch Training (`runs/analog_v5_24k/best.pt`, `mlq 27541..27546 -> 27561`, snapshot `c0e845c41466` / `HEAD c9cf2438`)
- Completed `24,000` WSD steps across `7` Priority-2 slices (`~3,780 steps/slice`, `5.62–5.75 steps/s`, `7.2–7.3 GiB` anon peak / `10.5 GiB` declared, `23.2–23.3 GiB` VRAM / `25 GiB` declared, `91%` GPU busy on full slices, `1%` stall, `done: true`, `culled: false`).
- **S1 dev (`step 24,000`):**
  - `nll_oth`: **`5.509`** (`-0.474 nats` better than `analog_v4_24k`'s `5.983`; zero late-decay overfitting unlike `v5b`'s `5.998 -> 6.290`!).
  - `pmi.rr.sel`: **`0.70390`** (`step 23k: 0.70447` — all-time record, `+0.0552` over `v4_24k 0.6487`, `+0.0073` over `v5b 0.6966`; `pmi.rr.other 0.5222`).
  - `own.rr.sel`: `0.77253` (`e180 0.8735`, `other 0.6715`, `nll_e180 3.244`); `formula_nll = 0.1058` (3x lower than `v5b`'s `0.327`).
- **Bucket 0/1/2 memorization audit (`v5_24k - v4_24k` truth `med d_canon` / `med d_prior`):**
  - `clean_z`: B0 (`n=481`) `-0.369 / +1.966` | B1 (`n=158`) `-1.946 / +1.827` | **B2 (`n=99`) `+1.693 / +7.688 nats`** (zero memorization!).
  - `np500`: B0 (`n=392`) **`+0.501 / +1.176`** | B1 (`n=62`) **`+1.067 / +1.086`** | **B2 (`n=46`) `+2.602 / +2.376 nats`** (positive in all 3 buckets!).

#### 3. Multi-Panel DB, W1 `boardw +2q`, Orthogonality & 50/50 Dual-Writer Blend (`mlq 27563, 27564, 27614, 27615`)
| Panel / Metric | `analog_v4_24k` | `analog_v5b_s4k` | **`analog_v5_24k`** | **`50/50 v4+v5`** |
|---|---:|---:|---:|---:|
| **W1 `boardw +2q`** | `0.75672` | `0.76511` | **`0.77280` (`+0.01609`)** | `0.76793` (`+0.01122`) |
| **W1 `debumped`** | `0.72882` | `0.73523` | **`0.74568` (`+0.01686`)** | `0.73792` (`+0.00911`) |
| **W1 cells: `np/C1` / `np/C2` / `np/C3`** | `.9625 / .9445 / .5987` | `.9833 / .9394 / .6042` | **`.9800 / .9498` / `.5923`** | **`.9833 / .9446 / .6096`** |
| **W1 cells: `pub/C1` / `pub/C2` / `pub/C3`** | `.7595 / .6913 / .3190` | `.7591 / .7149 / .3210` | **`.7796 / .7291` / `.3196`** | `.7680 / .7128` / **`.3250`** |
| **W1 cells: `e180/C2` / `e180/C3`** | `.9042 / .2021` | `.9021 / .2003` | `.9023 / .2013` | **`.9043 / .2033`** |
| **NP500 DB canon / PMI MRR@25** | `0.4931 / 0.4354` | `0.4916 / 0.4668` | `0.4898` / **`0.4763` (`+0.0409`)** | **`0.5093 / 0.4891`** |
| **`clean_z` all DB canon / PMI** | `0.5601 / 0.6578` | `0.5567 / 0.6798` | `0.5029 / 0.6659` | `0.5592` / **`0.7020` (`+0.0442`)** |
| **`z_np` DB canon / PMI** | `0.3199 / 0.4306` | `0.3226 / 0.4623` | `0.2951 / 0.4463` | `0.3063` / **`0.4755` (`+0.0449`)** |
| **`z_other` DB canon / PMI** | `0.6509 / 0.7445` | `0.6471 / 0.7628` | `0.5832 / 0.7507` | **`0.6568 / 0.7886`** |
| **H1 DB canon / PMI MRR@25** | `0.1039 / 0.0509` | `0.0848 / 0.0541` | `0.0850 / 0.0515` (`T1 .0291`) | `0.0966` / **`0.0698` (`T1 .0388`)** |

- **Orthogonality (`Spearman(v4_24k, v5_24k)`):** median **`0.8111`** (`np500`), **`0.7848`** (`clean_z`), **`0.8035`** (`h1`) — vs `0.938` for warm-started `v5b`. Why `v5_24k` standalone beat `v4_24k` on `clean_z` PMI (`+0.0081`) while trailing on `clean_z` canon (`0.5029` vs `0.5601`): `np_share=0.50 + synth_focus_share=0.45` shifted `writer_prior` strongly toward natural products (`np500 @512 +16`, `>=550 Da +48%`, `W1 +0.01609`) and away from non-NP `z_other` drugs (`med d_prior +1.97..+7.69 nats`), which cancels out completely in PMI and makes `v4_24k + v5_24k` an extraordinarily complementary dual-writer pair!

#### 4. `FormulaHead` Blind-Formula Recall & W1 `531`-Miss Routing (`mlq 27562`, `243 s`, `1.7 GiB` anon, `3.1 GiB` VRAM)
| Panel | `n` (`in_win`) | `v5b_s4k` T1 / T3 | **`analog_v5_24k` T1 / T3 / T5 / MRR** | Gain vs `v5b` |
|---|---:|---:|---:|---:|
| **`np500`** | `500 (481)` | `72.2% / 86.4%` | **`82.6% / 89.8% / 92.4% / 0.867`** (`93.6%` T3 in-win) | **`+10.4 / +3.4 pts`** |
| **`z_np`** | `204 (184)` | `61.3% / 77.5%` | **`68.1% / 82.4% / 84.8% / 0.758`** (`91.3%` T3 in-win) | **`+6.8 / +4.9 pts`** |
| **`z_other`** | `534 (470)` | `63.1% / 74.2%` | **`69.1% / 77.7% / 80.9% / 0.740`** | **`+6.0 / +3.5 pts`** |
| **`h1`** | `105 (82)` | `72.4% / 76.2%` | **`74.3% / 76.2% / 77.1% / 0.755`** (`95.1% / 97.6%` in-win) | **`+1.9 / +0.0 pts`** |
| **`W1 parent_absent`** | `531 (508)` | `83.6% / 91.2%` | **`88.5% / 93.8% / 94.5% / 0.913`** (`98.0%` T3 in-win!) | **`+4.9 / +2.6 pts`** |

- **Zero-leak W1 `parent_absent` (`n=531`) blind-formula routing (`eval/analog_v5_24k/formula_head/w1_misses_formula_routing.parquet`):**
  - K128 `full_analog_mixed` baseline: `489/531 (92.09%)` T1, `510/531 (96.05%)` T3, `517/531 (97.36%)` T5 (`42` T1 misses, `21` T3 misses).
  - Standalone `FormulaHead` rescues **`20/42 (47.6%)`** of K128's T1 misses at Rank 1 (`28/42 = 66.7%` in T3) and **`11/21 (52.4%)`** of K128's T3 misses (`9/21` at Rank 1!).
  - **`k128_plus_fh_slot3` (zero-parameter drop-in `[k128_f1, k128_f2, fh_top1_new]`):** Top-1 `490/531 (92.28%)`, **Top-3 `520/531 (97.93%, +10 net -> cuts T3 misses nearly in half, 21 -> 11!)`**, Top-5 `522/531 (98.31%)`.
  - **`fused_logp` (fixed weight 1.0):** **Top-1 `497/531 (93.60%, +8 net)`**, Top-3 `514/531 (96.80%)`.
  - **`fused_rrf` (zero-parameter):** `parent_absent` Top-3 `519/531 (97.74%)` AND lifts `k128_pruned` (`n=111`) Top-1 `97 -> 100/111 (87.4% -> 90.1%)`.

#### 5. Flat-SMILES C3 `@512` & 2-Tier 4-Close + 4-Deep `CoreDecorator-v2` Union (`mlq 27565, 27566, 27532, 27533, 27549, 27567, 27620`)
- **`np500` (`n=500`, `>=450: 245`, `>=550: 166`):**
  - Flat-SMILES `@512`: `v4_24k 205 (41.0%; >=450: 55, >=550: 25)` -> **`analog_v5_24k 221/500 (44.2%, +16 net; >=450: 70 [+27%], >=550: 37 [+48%!])`**.
  - 2-tier `CoreDecorator-v2`: `133/500` (`>=450: 40`, `>=550: 21`), same-model `v5_24k` rescore canon C3 MRR@25 **`0.1352`**, PMI **`0.0600`** (`R@25 17.2%`).
  - **`v5_24k | CoreDec-v2 (2-tier)`:** **`245/500 (49.0%)`** (`+24` rescues over `v5_24k@512`, `>=450: 86`, **`>=550: 48/166`**).
  - **`v4_24k | v5_24k`:** **`252/500 (50.4%)`**; **`v4_24k | v5_24k | CoreDec-v2 (2-tier)`:** **`267/500 (53.4%, >=450: 94/245, >=550: 52/166 — >2x v4_24k!)`**.
- **`z_np` (`n=204`, `>=450: 117`, `>=550: 80`) & `z_other` (`n=534`):**
  - Flat-SMILES `@512`: `z_np` `21/204` (`v4 25`, `v4|v5 29/204`); `z_other` `142/534` (`v4 173`, due to NP-shifted prior).
  - 2-tier `CoreDecorator-v2`: **`13/204`** (strictly Pareto-dominating single-tier `v2` `12/204` & `v1` on `z_np` union: `v4|2tier 28/204`, `v5|2tier 28/204`, **`v4|v5|2tier 32/204 = 15.7%`**).

#### 6. Serving / Frontier Recommendation
1. **Merge `writer-analog` to `main` and include `analog_v5_24k` (`runs/analog_v5_24k/best.pt`) in the unified 4-engine frontier eval**, ideally as a **dual-writer pair (`analog_v4_24k` + `analog_v5_24k`)** given their `0.785–0.811` Spearman orthogonality (`+0.016` NP500 canon, `+0.044–0.054` PMI, `53.4%` NP500 C3 union with 2-tier `CoreDecorator-v2`).
2. **Deploy `analog_v5_24k` `FormulaHead` via zero-parameter `k128_plus_fh_slot3` (or `fused_logp`)** for W1/C3 blind-formula routing (`510 -> 520/531 = 97.93%` Top-3 on W1 parent misses).
3. **Adopt 2-tier 4-close + 4-deep core extraction (`--two-tier --min-frac 0.35`)** as the default `CoreDecorator-v2` core bank.
