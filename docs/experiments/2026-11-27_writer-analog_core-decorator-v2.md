---
date: 2026-11-27
line: writer-analog
arm: core-decorator-v2
status: running
result: unknown
topics: writer, analogs, c3-absent-truth, generation, np-chemistry
---

## 2026-11-27: core-decorator-v2 (writer-analog)

### Prior findings searched
`python -m casmi.records find core-decorator analog-v5`:
- `2026-11-26_writer-analog_core-decorator-v1.md`: `CoreDecorator-v1` (warm-started from `analog_v4_24k/best.pt`, trained on `core_edit_v1_clean` + `synth_v4_clean`, `ce_drop_p=0.15`, `single_scan_p=0.0`) rescued `+28` brand-new `np500` truths over `analog_v4_24k@512` (`205 -> 233/500 = 46.6%`, standalone PMI `0.1939 > v4 0.1897`), and beat `v4_24k` standalone PMI on `z_np` (`0.0442 > 0.0365`), yet rescued `0/39` core-matched `z_np` misses and `0/80` `z_np >= 550 Da`. Autopsy showed two structural causes:
  1. `core_edit_v1_clean` had `med_rem_heavy = 5.0` (`p95 = 16`, only `24.6%` had `rem >= 10`), whereas missed `z_np` donor cores sit at `med_rem = 16` (`>= p95` of v1 training).
  2. `v1` trained on `synth_v4_clean` (`[M+H]+`/`[M-H]-` only) with `ce_drop_p=0.15` and `single_scan_p=0.0`, whereas `z_np` is `94.6%` single-scan `all_nan_ce` and `38.5%` non-`[M+H]+`.
- `2026-11-26_writer-analog_analog-v5-falsifier.md`: `analog_v5b_falsifier/best.pt` (step 4,000, trained on `synth_v5_clean` heavy multi-adduct NPs + `ce_drop_p=0.40` + `single_scan_p=0.25`) set all-time records on W1 (`0.76511`, `+0.00839`), S1 (`0.7991`, PMI `+0.0479`), NP500 PMI (`+0.0301`), `z_np` PMI (`+0.0261`), NP500 `>=550 Da` `@512` (`25 -> 28`), and NP500 `[M-H]-` `@512` (`8 -> 12`), while flat SMILES still hit `0/80` on `z_np >= 550 Da`. Also established that oversampling scarce heavy measured queries causes Bucket-2 memorization, so heavy mass coverage must come from `synth_v5_clean` (`synth_share=0.60`), not replaying scarce measured molecules.

### Question
Does fixing `CoreDecorator-v1`'s exact `z_np` training/architecture mismatches — warm-starting from `analog_v5b_falsifier/best.pt` (`formula_head` stripped), building strictly V3 copy-closed `core_edit_v2_clean` with `deep_cuts=True, min_frac=0.35` on `synth_v5_clean` (`heavy_np_focus_rows.npy` prioritized), and training with `ce_drop_p=0.40, single_scan_p=0.25, aug_rate=0.65, synth_share=0.60, heavy_share=0.45, deep_rem_share=0.50` — break the `0/80` `z_np >= 550 Da` wall and push strictly non-oracle `z_np` and `np500` reach/C3 MRR@25 above `CoreDecorator-v1` and `analog_v4_24k`?

### Predictions (pre-run)
1. **Store build (`core_edit_v2_clean`):**
   - `guard_overlap_train_mol == 0`, `guard_overlap_synth_np == 0`, `s1_overlap_train == 0`.
   - `med_rem_heavy` rises from v1's `5.0` to `9.0–13.0` (`share_rem_ge10 >= 0.45`, `p95_rem >= 18`, `synth_share_mass_ge450 >= 0.45`, `synth_share_mass_ge550 >= 0.20`).
   - Cost: `~220k` mols x `4` cores -> `~750k–850k` pairs, `~400k–500k` unique cores (`adj.npy` ~`1.6–2.0 GB`); analytic CPU minimum `~18–25 CPU-min` (~`5–7 min` wall on 4 workers), peak anon `<= 3.5 GB` (`--mem 6G`).
2. **Training (`CoreDecorator-v2`, 6,000 WSD steps = 2 x 3,000 slices, `B=192`, `decay=1500`):**
   - Analytic GPU minimum per step (`B=192`, `L=96`, 68M params bf16): `~90–115 ms/step` -> `~5.5–6.5 min` per 3,000-step slice (`~12–13 min` total GPU, `~11 GiB` VRAM, `<= 7.5 GiB` anon; declare `--memory-max 9.5G --vram 14 --time-limit 15m` per slice).
   - S1 dev `edit_nll` converges cleanly below `0.45` with `ptr_acc >= 50%` and `smi_acc >= 93%` despite harder `deep_cuts` S1 cores (`med_rem` ~2x v1).
3. **Strictly non-oracle evaluation (`z_np` n=204, `np500` n=500; `min_frac=0.35, deep_strip=True, max_cores=8, draws=64`):**
   - **`z_np >= 550 Da`:** breaks `0/80` -> **`>= 3/80`** hits (target `4–8/80`).
   - **`z_np` overall:** standalone reach `>= 32/204` (vs v1 `27/204`, v4 `25/204`), rescues **`>= +6`** brand-new truths from `v4_24k@512` misses (vs v1 `+4`), union reach `>= 34/204` (`16.7%+`), standalone PMI C3 MRR@25 `>= 0.050` (vs v1 `0.0442`, v4 `0.0365`).
   - **`np500` overall:** union reach vs `v4_24k@512` (`205/500`) reaches **`>= 236/500` (`47.2%+`, beating v1's `233/500 = 46.6%`)**; standalone PMI C3 MRR@25 `>= 0.200` (vs v1 `0.1939`, v4 `0.1897`).
   - **Falsification condition:** if `z_np >= 550 Da` remains `0/80` AND `z_np` misses rescued `<= 4` AND `np500` union `<= 233`, then either non-oracle donor core coverage (`extract_non_oracle_cores`) lacks the true aglycone/core on heavy `z_np` or `rem > 24` single-anchor tree edits cannot express the missing heavy sugar/terpene modifications — inspect per-query core match rate vs decode hit rate before any further scaling.

### Treatment & Control
- **Control:** `CoreDecorator-v1` (`runs/core_decorator_v1/best.pt`, `eval/core_decorator_v1`, `core_edit_v1_clean`, warm-started from `analog_v4_24k/best.pt`) and flat-SMILES `analog_v4_24k@512` (`c3_portfolio_v4_24k`) + `analog_v5b_falsifier@512`.
- **Treatment:** `CoreDecorator-v2` (`runs/core_decorator_v2/best.pt`):
  - Backbone warm-start: `runs/analog_v5b_falsifier/best.pt` (`load_writer_for_decorator` strips unused `formula_head.*`/`formula_unknown`/`adduct_line`).
  - Edit store: `core_edit_v2_clean` (`synth_v5_clean` + `heavy_np_focus_rows.npy`, `--max-meas 85000 --max-synth-np 135000 --max-cores 4 --min-frac 0.35 --deep-cuts`).
  - Training recipe: `steps=6000, decay=1500, batch_size=192, lr=3e-4, muon_lr=5e-3, backbone_lr_mult=0.15, ce_drop_p=0.40, single_scan_p=0.25, aug_rate=0.65, synth_share=0.60, heavy_share=0.45, deep_rem_share=0.50`.
  - Eval: 4-stage strictly non-oracle (`prep --min-frac 0.35 --deep-strip --max-cores 8`, `decode --draws-per-core 64 --q-batch 32`, `canon`, `rescore` with `analog_v4_24k/best.pt` for exact apples-to-apples C3 MRR@25 comparison plus `analog_v5b_falsifier/best.pt` diagnostic rescore).

### Data & Code
- Worktree: `.worktrees/writer-analog` (rebased on `main 512752b6`).
- Guard cohort: `wpack2_p128_guarded` (`cohort_sha256: 9d905f2a1a8c01cdd4dff52b39226631e53e08aaead7c4170bddb259b1863da2`), `guard_keys.parquet`, `analog_store_v4_clean`, `synth_v5_clean`, `synth_analog_v5_clean`.
- Files: `src/casmi/aligned/core_edit.py`, `scripts/aligned/build_core_edit_store.py`, `scripts/aligned/train_core_decorator.py`, `scripts/aligned/eval_core_decorator.py`, `tests/test_core_decorator.py`.
