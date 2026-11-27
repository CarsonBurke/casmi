---
date: 2026-11-26
line: writer-analog
arm: analog-v5-falsifier
status: planned
result: unknown
topics: writer, analogs, generation, formula-adduct, np-chemistry, c3-absent-truth, spectrum-density, training-recipe
---

## 2026-11-26: analog-v5-falsifier (writer-analog)

### Question
Does a fast 6,000-step WSD falsifier (`analog_v5_falsifier`, warm-started from V3 copy-closed `analog_v4_24k/best.pt`) break the four measured structural walls of `analog_v4_24k` on `z_np` (0/80 hits >= 550 Da, 3x worse `[M-H]-` recall, 94.6% single-scan `all_nan_ce`, 37.3% verbatim DB copies) and unlock high-accuracy blind formula ranking (`FormulaHead`) without regressing `W1`, `NP500`, `H1`, or `np500 top30` (< 0.05 SD)?

### Prior evidence (searched via `casmi.records`)
- `2026-11-25_writer-analog_analog-v4-24k.md`: `analog_v4_24k` hits NP500 DB `0.4950`, `clean_z` `0.5597`, H1 `0.3863` (+0.052 sig), NP500 C3 DB-seed portfolio `205/500 = 41.0%`, `np500 top30 = 0.047 SD` (just under the `0.050` kill line), and W1 OOF `0.64115`.
- `2026-11-26_writer-analog_core-decorator-v1.md`: autopsy of `z_np` (`n=204`, 25 hits / 179 misses): `0/80` hits >= 550 Da (hits med `323.1 Da`, misses med `512.3 Da`), `193/204 (94.6%)` single-scan `all_nan_ce`, `69/179 (38.5%)` non-`[M+H]+` (`[M-H]-` 2/38 vs `[M+H]+` 21/131 = 3x worse), `76/204 (37.3%)` top-48 C3 pools contain a verbatim top-4 DB decoy, and `74/82 (90.2%)` of `sim_loss >= 0.40` queries lie within `|delta_heavy| <= 6` of a top-4 `clean_lib` analog.
- `h1-adduct-physics.md`: `v4-mle` forward teacher quality is strong on `[M-H]-` (`0.781`), `[M+NH4]+` (`0.802`), `[M+CH2O2-H]-` (`0.627`), weak on `[M+Na]+` (`0.377`), and poor on `[M-H2O+H]+`.
- `codex-writer-pmi` & red-team audit: training-time repulsion losses degrade C3 `r@100` and `NP500 table_perm`; zero-distortion post-decode DB-key filtering removes verbatim DB copies cleanly.

### Treatment vs Control
- **Control:** `analog_v4_24k/best.pt` (`data/tmp/writer_analog_20261124/runs/analog_v4_24k/best.pt`, `c3-writer-synth-v4-release-v1`, SHA-256 `42279894...`).
- **Treatment (`analog_v5_falsifier`):**
  1. **Multi-adduct heavy-NP `synth_v5_clean` (`C = 3` conds/mol, 649,378 unheld prior structures):** `[M+H]+` + `[M-H]-` + 3rd adduct mix (`[M+NH4]+` / `[M+CH2O2-H]-` / capped `[M+Na]+ <= 7%`, zero `[M-H2O+H]+`), plus `heavy_np_focus_rows.npy` (all unheld NPs >= 450 Da) and freshly indexed `synth_analog_v5_clean` (`iso_nb`, `lib_nb` strictly V3 copy-closed; `synth_v4_clean` and `synth_analog_v4_clean` untouched).
  2. **Heavy-NP & single-scan/unknown-CE exposure:** `min_bucket2_p = 0.22` (Bucket-2 floor, Bucket-1 floor `0.35`, alongside `synth_focus_share = 0.45`), `ce_drop_p = 0.40`, `single_scan_p = 0.20` (queries) / `0.25` (synth), `aug_rate = 0.65` (adds a `p=0.15` hard `cap=30` slice to push `np500 top30` comfortably below `0.05 SD`), `Templates.by_adduct` fallback on E180 + public pools.
  3. **Autoregressive `FormulaHead` (`formula_head = true`, `formula_loss_weight = 0.25`):** 2-layer causal+cross-attention 11-element decoder `P(C, H, N, O, ... | S, clean_lib analogs, M_0)` cross-attending to unannotated lossless encoder + `slot_kind=0` measured `clean_lib` analog context (`F_analog`, `delta_M = M_0 - M_analog` from measured `s_pmz`), zero-init output head (zero warm-start shock), trained on 32 evidence rows/step (16 measured + 16 synth; half spectrum+analog, half spectrum-only) with strict zero leakage (`formula_q`, `p_n`/`p_alt`, and `slot_kind=1` same-formula `iso_nb` masked out).
  4. **Zero-distortion anti-verbatim-copying at eval:** `stage1_guided_eval.py --exclude-db-keys` excludes non-truth DB-slate keys from kept top-48 C3 pools (0% verbatim DB waste).
- **Exact Recipe:** 6,000-step WSD continuation from `analog_v4_24k/best.pt` (`2 x 3,000`-step slices): `lr=1e-4, muon_lr=1.5e-3, warmup=300, decay=2000, schedule="wsd", np_share=0.60, synth_focus_share=0.45, public_templates=true, ce_drop_p=0.40, single_scan_p=0.20, min_bucket2_p=0.22, aug_rate=0.65, context=4, context_v2=true, formula_head=true, formula_loss_weight=0.25, workers=4, keep_every=0`.

### Quantitative Predictions & Scale-Up Gate (Before 24k)
1. **`z_np` C3 (`n=204`, 512-draw portfolio + `--exclude-db-keys`):**
   - Total `z_np` reach@512 rises from `25/204 (12.3%)` to `>= 36/204 (>= 17.6%)` (gate: `>= +8` net truths).
   - `z_np >= 550 Da` (`n=80`) breaks off `0/80` to `>= 5/80` (gate: `>= 3/80`).
   - `z_np [M-H]-` (`n=38`) rises from `2/38 (5.3%)` to `>= 6/38` (gate: `>= 4/38`).
   - Verbatim DB-copy rate in kept C3 pool drops `37.3% -> 0.0%`.
2. **`FormulaHead` blind formula recall (`eval_formula_head.py`, ±15 ppm `FormulaIndex`, 100% blind `M_0`):**
   - `z_np` (`n=204`): analog-conditioned Top-1 `>= 0.50`, Top-3 `>= 0.72` (beating blind spectrum-only by `>= +0.05` Top-1).
   - `np500` (`n=500`): analog-conditioned Top-1 `>= 0.65`, Top-3 `>= 0.85`.
3. **5-panel DB non-regression & shortcut guards:**
   - `np500` DB MRR@25 `>= 0.495` (control `0.4950`), `np500 top30 <= 0.040 SD` (strictly `< 0.050`), `clean_z` DB MRR@25 `>= 0.562` (control `0.5597`, with `z_np >= 550 Da` & `[M-H]-` lifting), `H1` `>= 0.386` (control `0.3863`), `W1` `>= control - 0.002`.
   - `np500` C3 DB-seed portfolio reach@512 `>= 208/500` (control `205/500 = 41.0%`).

### Compute & Memory Budget (Analytic Minimums vs Declared)
- **`synth_v5_clean` build (`27192`, `649,378 x 3` conds):** analytic minimum ~7.5 min GPU (5090 bf16 forward inference over `1.95M` acq); declared `--memory-max 6500M --vram 8 --cpus 4 --time-limit 18m`.
- **`synth_analog_v5_clean` build (CPU):** analytic minimum ~45 s wall (4 workers, numba cosine + inverted index over `649k` rows x `C=3`); declared `cpujob --mem 6G --threads 4` (predicted peak RSS `~3.2G`).
- **`analog_v5_falsifier` training (`2 x 3,000` steps):** `analog_v4_24k` measured `~125 ms/step`, `6.4G` anon RSS, `22.4G` VRAM; adding `32`-row `formula_nll` adds ~`+12 ms/step` and `+0.8G` VRAM -> analytic minimum `~7.0 min/slice` + `~1.8 min` warm compile/dev reads = `~9 min/slice`; declared `--memory-max 8500M --vram 25 --cpus 4 --time-limit 15m` per 3k slice (total `~18 min` GPU).
- **Gate evals:** 5-panel DB (`~5.5 min` GPU, `16G` VRAM), `FormulaHead` eval (`< 20s` GPU, `4G` VRAM), `z_np` + `np500` Q32 C3 portfolio decode (`~6 min` GPU, `14G` VRAM) + CPU canonicalization (`~2 min`, 4 threads).
