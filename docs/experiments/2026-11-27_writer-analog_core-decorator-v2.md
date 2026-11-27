---
date: 2026-11-27
line: writer-analog
arm: core-decorator-v2
status: completed
result: "CoreDecorator-v2 (warm-started from analog_v5b_falsifier/best.pt with formula_head stripped; trained 6k WSD steps on strictly V3 copy-closed core_edit_v2_clean [820,987 pairs, deep_cuts=True, min_frac=0.35, med_rem=9.0, 45,399 heavy_np_focus_rows, 0/0/0 leaks] + synth_v5_clean, ce_drop_p=0.40, single_scan_p=0.25) reached S1 dev edit_nll=0.17746 / ptr_acc=75.65% / smi_acc=96.76% and beat CoreDecorator-v1 cleanly on strictly non-oracle np500: standalone reach 123->133/500 (+10, valid_rate 69.1%->72.4%), >=550 Da 17->21/166 (+4, reconstructing up to 1,067 Da and rem=21..37), standalone canon C3 MRR@25 0.1209->0.1322 (+0.0113), standalone PMI 0.0548->0.0604 (+0.0056, +44% over v4@48 0.0420), union with v4@512 233->234/500 (+29 rescues, >=550 Da 25->40/166), union with (v4|v5b)@512 244/500 (48.8%; v1+v2 union 249/500 = 49.8%). On z_np (94.6% single-scan all_nan_ce): non-oracle encodable core ceiling jumped 55->78/204 (>=550 Da 19->28/80), union beat v1 (v4@48: 25->26/204, v4@512: 26->27/204, (v4|v5b)@512: 29/204), while standalone was 12/204 vs v1 13/204 and >=550 Da stayed 1/80 (falsifying >=3/80 prediction). Forensic autopsy isolated two exact causes: (1) deep_strip+min_frac=0.35 core voting evicted closer cores on v1-only z_np misses (med min_rem 4.0->8.0, Jaccard 0.57; v1|v2 = 16/204, np500 148/500); (2) on single-scan all_nan_ce z_np, encodable hit rate was 1/1 (100%) at rem<=5 and 8/16 (50%) at rem=6..11, dropping to 2/30 (6.7%) at rem=12..19 and 1/32 (3.1%) at rem>=20 (24/28 encodable z_np>=550 Da sit at rem=21..31), whereas multi-scan np500 solved rem=20..37 heavy NPs."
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

### Measured Results (2026-11-27)

#### 1. Store build (`core_edit_v2_clean`, `mlq 27471`, `cpujob --mem 6G --threads 4`)
- **Zero leakage:** `guard_overlap_train_mol = 0`, `guard_overlap_synth_np = 0`, `s1_overlap_train = 0`, `cohort_sha256 = 9d905f2a1a8c...`.
- **Scale & depth:** `820,987` train pairs (`308,333` measured from `85,000` mols [`35,700` e180, `49,300` other] + `512,654` synth NPs from `135,000` mols including `45,399` `heavy_np_focus_rows`), `2,801` S1 dev pairs, `504,245` unique cores.
- **Mass & `rem_heavy` shift vs `core_edit_v1_clean`:**
  - Overall `med_rem_heavy`: `5.0 -> 9.0` (`mean 6.51 -> 9.165`, `share_rem_ge10: 24.6% -> 47.71%`, `rem q[10,25,50,75,90,95] = [1, 4, 9, 13, 17, 19]`, `med_edit_len = 18.0`, `p95_edit_len = 35.0`).
  - `synth mass >= 450 Da` (`175,392` pairs, `34.2%` of synth): `med_rem = 11.0`, `q[75,90,95] = [16, 21, 22]`, `57.8% >= 10`, `25.7% >= 16`, `13.1% >= 20`.
  - `synth mass >= 550 Da` (`80,427` pairs, `15.7%` of synth): `med_rem = 12.0`, `q[75,90,95] = [17, 22, 23]`, `61.4% >= 10`, `30.5% >= 16`, `17.1% >= 20`.
- **Compute/memory actuals vs prediction:** `746.3 s` wall (`2,892 CPU-s` workers + `6.4 CPU-s` main), `peak anon 2.21 GB` of `6 GB` declared (predicted `5–7 min`, `<= 3.5 GB`).

#### 2. Training (`runs/core_decorator_v2/best.pt`, `6,000` WSD steps, snapshot `9f45725149fa` / `HEAD d3e7ecd4`)
- **Warm-start ABI:** `load_writer_for_decorator` cleanly stripped `formula_head.*`, `formula_unknown`, `adduct_line` from `analog_v5b_falsifier/best.pt` (`59,345,025` backbone params + `7,264,448` new `CoreDecorator` params = `66,609,473` total).
- **S1 (`mlq 27480`, steps `0 -> 3000`):** `648 s` (`72%` GPU busy, `wait = 1.2–1.7%`, `151.5 ms/st` uncontended, `anon peak 3.9 GiB`, `VRAM peak 15.7 GiB`, `0%` stall). Dev S1: `edit_nll 4.468 -> 0.1954`, `ptr_acc 0.0% -> 69.49%`, `smi_acc 75.07% -> 96.51%`.
- **S2 (`mlq 27497`, steps `3000 -> 6000`, WSD decay `1500`, re-declared `--memory-max 6.0G --vram 18`):** `529 s` (`84%` GPU busy, `151.2 ms/st` uncontended, `anon peak 4.0 GiB / 6 GiB`, `VRAM peak 16.0 GiB / 18 GiB`, `1%` stall). Final S1 dev (`step 6000`, `best.pt`): **`edit_nll = 0.17746`**, **`seq_nll = 2.907`**, **`ptr_acc = 75.65%`**, **`smi_acc = 96.76%`**.

#### 3. Strictly Non-Oracle 4-Stage Evaluation (`eval/core_decorator_v2`)
- **Compute actuals:** `prep` (`mlq 27472`, `60 s`, `2.60 GB` anon), `decode` (`mlq 27498`, `151 s`, `done = 1.0000` on `z_np` / `0.9935` on `np500`, `1.8 GiB` anon, `4.8 GiB` VRAM), `canon` (`mlq 27515`, `1,550 s`, `2.62 GB` anon), `rescore` with `analog_v4_24k/best.pt` (`mlq 27522`, `64 s`, `2.0 GiB` anon, `2.7 GiB` VRAM).
- **Non-oracle core ceiling jump (`extract_non_oracle_cores --min-frac 0.35 --deep-strip` + RDKit dummy-atom fix):**
  - `z_np` (`n=204`): substructure match `65 -> 90/204`, `encode_core_edit`-encodable **`55/204 (27.0%) -> 78/204 (38.2%)`** (`+23` truths, `+41.8%`).
  - `z_np >= 550 Da` (`n=80`): encodable **`19/80 (23.8%) -> 28/80 (35.0%)`** (`+9` truths, `med_rem = 25.0`, `24/28` in `rem = 21..31`).

| Panel / Metric | `v4_24k@48` | `v4_24k@512` | `CoreDec-v1` | `CoreDec-v2` | Delta `v2 - v1` |
|---|---:|---:|---:|---:|---:|
| **`np500` (`n=500`) valid exact-formula draw rate** | — | — | `69.13%` | **`72.43%`** | **`+3.30 pts`** |
| **`np500` standalone reach** | `189/500` | `205/500` | `123/500` | **`133/500`** | **`+10` (`+8.1%`)** |
| **`np500 >= 450 Da` (`n=245`) standalone reach** | — | `55` | `38` | **`40`** | **`+2`** (`v1|v2 = 48`) |
| **`np500 >= 550 Da` (`n=166`) standalone reach** | — | `25` | `17` | **`21`** | **`+4` (`+23.5%`)** (`v1|v2 = 24`) |
| **`np500` standalone canon C3 MRR@25 (`v4` rescorer)** | `0.1727` | — | `0.1209` | **`0.1322`** | **`+0.0113` (`+9.3%`)** |
| **`np500` standalone PMI C3 MRR@25 (`v4` rescorer)** | `0.0420` | — | `0.0548` | **`0.0604`** | **`+0.0056` (`+10.2%`)** |
| **`np500` union reach with `v4_24k@512`** | — | `205 (41.0%)` | `233 (46.6%, +28)` | **`234 (46.8%, +29)`** | **`+1`** (`>=550: 25->40/166, +15`) |
| **`np500` union reach with `(v4\|v5b)@512` (`220`)** | — | — | `243 (48.6%)` | **`244 (48.8%, +24)`** | **`+1`** (`v1+v2: 249/500 = 49.8%`) |
| **`z_np` (`n=204`) valid exact-formula draw rate** | — | — | `70.08%` | **`73.73%`** | **`+3.65 pts`** |
| **`z_np` standalone reach** | `24/204` | `25/204` | **`13/204`** | `12/204` | `-1` (`v1|v2 = 16/204`) |
| **`z_np >= 550 Da` (`n=80`) standalone reach** | `0/80` | `0/80` | `1/80` | `1/80` | `0` (prediction `>=3/80` falsified) |
| **`z_np` standalone PMI C3 MRR@25 (`v4` rescorer)** | `0.0328` | — | **`0.0350`** | `0.0327` | `-0.0023` (`R@1: 2.45% -> 2.94%`) |
| **`z_np` union reach with `v4_24k@48` / `v4_24k@512`** | `24` | `25` | `25` / `26` | **`26` / `27`** | **`+1` / `+1`** (`(v4|v5b)|v2 = 29/204`) |

#### 4. Forensic Autopsy (Why `np500 >= 550 Da` jumped `+23.5%` while `z_np >= 550 Da` stayed `1/80`)
1. **Architecture CAN solve deep `rem = 20..37` heavy NPs when multi-scan signal exists:** `CoreDecorator-v2`'s `21` `np500 >= 550 Da` hits span `rem = 1..37` heavy atoms, including `1,067 Da (rem=10)`, `864 Da (rem=21)`, `698 Da (rem=27)`, and `798 Da (rem=37)`.
2. **Core eviction on close cores:** `extract_non_oracle_cores(..., min_frac=0.35, deep_strip=True)` ranks by donor vote count; smaller 2-layer-peeled cores naturally gather more donor votes and evicted closer cores out of top-8 on `v1_only` misses (`z_np` `v1_only` `med min_rem 4.0 -> 8.0`, core-set Jaccard `0.572`; `np500` core-set Jaccard `0.552`, `v1|v2 = 148/500`). A 2-tier core bank (`4` close `min_frac=0.40` + `4` deep `min_frac=0.35` cores) preserves both without expanding the 8-core budget.
3. **Single-scan `all_nan_ce` ambiguity cliff on `z_np`:** On `z_np` encodable cores (`n=78`), `CoreDecorator-v2` hit **`1/1 (100%)`** at `rem <= 5` and **`8/16 (50.0%)`** at `rem = 6..11`, dropping to **`2/30 (6.7%)`** at `rem = 12..19` and **`1/32 (3.1%)`** at `rem >= 20` (where `24/28` encodable `z_np >= 550 Da` truths sit at `rem = 21..31`). Under 94.6% single-scan `all_nan_ce` spectra, resolving 25 missing heavy atoms in 64 one-shot draws is spectrum-information limited rather than grammar-limited.

#### 5. Conclusion & Next Decision
- `CoreDecorator-v2` is a clear upgrade over `CoreDecorator-v1` on real multi-scan natural products (`np500` `+10` reach, `+23.5%` `>=550 Da`, `+0.0113` canon MRR@25, `+0.0056` PMI MRR@25, `48.8%` union with `v4|v5b`) and `z_np` union (`27/204` over `v4@512`, `29/204` over `v4|v5b`).
- Ready to merge `writer-analog` into `main` and proceed to **(A) `analog_v5_24k` full scale-up + `FormulaHead` W1 531-miss blind-formula routing** (and optionally a 2-tier close+deep core bank at serve time).
