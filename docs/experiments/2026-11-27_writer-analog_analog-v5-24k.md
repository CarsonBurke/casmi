---
date: 2026-11-27
line: writer-analog
arm: analog-v5-24k
status: running
result: unknown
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
