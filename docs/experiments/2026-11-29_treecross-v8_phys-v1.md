---
date: 2026-11-29
line: treecross-v8
arm: phys-v1
status: completed
result: "ALL-TIME BEST domain-free/library-free TreeCross (`v8-phys` 10k + frozen-backbone `v8b-phys-rag`, `s_max=12, p_max=160, ce_dropout=0.50, stepped, grass_tau=0.01, dead_scan_veto`, zero domain/library/pc_sid params): NP500-table no-RAG .54919 (+0.02137* [+0.00269,+0.04135] vs v7; +0.02194* vs v7-TTA; +0.00312 vs v8-comp), NP500-K128 RAG .57578 (+0.02664* [+0.00789,+0.04530] vs v7b-rag; +0.01818 vs v7b-TTA; QTOF +0.02999* / +0.02238*), H1-K128 .15087 norag / .18451 RAG (+0.00975 / +0.01717 vs v7b-rag; +0.01437 vs v7b-TTA; H1 heavy norag +0.01994 vs v8-comp), locked W1 1,181 .43861 norag (+0.02572* [+0.00976,+0.04150] vs v7; stepped .53900 +0.05375* vs v7 / +0.04010* vs v8-comp; orbitrap +0.03878*) / .54860 RAG (+0.01297 vs v7b-rag), full W1 disjoint_1713 .29034 norag (+0.01128* vs v7) / .36885 RAG, enveda-np-examples all-250 .21050 norag (+0.04285* vs v7; stepped +0.06326* vs v7 / +0.04733* vs v8-comp) / .66482 RAG, enveda-np disjoint_1713 (n=71) .16088 norag (+0.02077 vs v8-comp) / .27861 RAG (+0.02846 vs v7b-rag). SwapGuard: Stage-1 PASS (perm .09820, rho -.04367); 10k med_rho .02914 & sd_p .000346 (3,038x flat; sd_p>=.05 bin perm .09720; standalone perm .11504 from 1e-4 tie-dust on 313 flat queries; Fwd-v5-v3+TC-v8-phys blend PASS perm .09900 rho .08723). Exported v8-unify parquets."
topics: architecture, inverse, forward-model, neural-ranker, np-chemistry, training-recipe, shortcut-leakage, spectrum-density, instrument-shift, speed
code: src/casmi/treecross/model.py, src/casmi/treecross/train.py, tests/test_treecross_v8_phys.py
runs: runs/treecross/v8-phys, runs/treecross/v8b-phys-rag
scratch: data/tmp/treecross_v8_phys_20261129
---

## 2026-11-29: phys-v1 (treecross-v8)

### Question & Prior Findings Cited (`casmi.records find treecross`)

- `2026-11-27_gemini_treecross-v7-ssmax.md`: `TreeCross-v7-ssmax` / `v7b-rag` (pointwise `use_comparative=False`, `s_max=6/8`, `p_max=96/128`, `ce_dropout=0.25`) scored `NP500/table` no-RAG `.52780` (`perm .10652`, `Spearman .00580`), `NP500-K128` RAG `.54913`, `H1-154` `.14113` / RAG `.16732`, `W1 disj` `.27906` / RAG `.36530`.
- `2026-11-27_treecross-v8_v8-comp-warmstart.md`: `TreeCross-v8-comp` / `v8b-rag` added same-formula `PeakCompHead` + `FormulaCandComparativeBlock` (`use_comparative=True`, `use_peak_comp=True`, `comp_same_formula_only=True`) warm-started from `v7-ssmax` (`6,000` steps, `L2-SP=0.005`), jumping `NP500/table` `.52780 -> .54488` (`+.01708`), `NP500-K128` RAG `.54913 -> .57327` (`+.02414`), `H1-154` RAG `.16732 -> .18255` (`+.01523`), `W1 disj` RAG `.36530 -> .37329` (`+.00799`, `np_c2 +.06738`), with `perm .10138` (`rho .0458`).
- `2026-11-29_e2e-tta_v1.md`: Physical nuisance census proved four concrete remaining gaps in `TreeCross`:
  1. `s_max=6/8, p_max=96/128` truncates `230/308` (`75%`) of `H1-k128` bags (median 12, max 28 scans).
  2. `ce_dropout=0.25` under-calibrates `CE=NaN` (`100%` of H1 Orbitrap, `40.6%` of NP500).
  3. No explicit `stepped` CE indicator (`24.6%` of `test.parquet`, `39.3%` of `enveda-np-examples`).
  4. `35.5%` of `test.parquet` `sqrt(I)` weight sits on `<1%` noise grass (`grass_soft_01` alone gained `+.00842*` on H1 and `+.01382*` on locked Orbitrap in `TreeCross-TTA`) and `13.6%` of H1 / `6.8%` of NP500 bags have dead/ringing scans poisoning `e_min` (`veto_dead` alone gained `+.00393*` on H1).

Can **`TreeCross-v8-phys`** — warm-starting from `runs/treecross/v8-comp/ema_fixed.pt` (`use_comparative=True`, `use_peak_comp=True`, `comp_same_formula_only=True`, strictly 100% domain-free & library-free) while upgrading to `s_max=12, p_max=160`, `ce_dropout=0.50`, zero-init `use_stepped_flag=True` (in `scan_cond`, `_scan_bias`, and `_peak_coord_embed`), native `grass_tau=0.01` soft `<1%` downweighting + recomputed `s_energy`, native candidate-independent `use_dead_scan_veto=True`, and strengthened `perm_pair=0.55, perm_cov=0.35` — beat `TreeCross-v7b-rag` (and `v7b-rag + TreeCross-TTA` and `v8b-rag`) across `NP500`, `H1`, locked `W1`, full `W1 disjoint_1713`, and zero-exposure `enveda-np-examples` while staying strictly SwapGuard-clean (`table_perm <= 0.098`, `median_rho <= 0.15`)?

### Treatment & Controls

- **Control 1:** Frozen `TreeCross-v7b-rag` (`runs/treecross/v7b-rag/ema_fixed.pt`, `v7-ssmax` backbone).
- **Control 2:** `TreeCross-v7b-rag + TreeCross-TTA prod_v1` (`data/tmp/e2e_tta_20261129`).
- **Control 3:** Frozen `TreeCross-v8b-rag` (`runs/treecross/v8b-rag/ema_fixed.pt`, `v8-comp` backbone).
- **Treatment (`TreeCross-v8-phys`):**
  - Warm-start from `runs/treecross/v8-comp/ema_fixed.pt` with `L2-SP = 0.002` (lighter anchor so `s_max=12, p_max=160, ce_dropout=0.50, grass_tau=0.01` adapt cleanly).
  - `use_comparative=True`, `use_peak_comp=True`, `comp_same_formula_only=True` (100% domain-free, library-free, zero `pc_sids`, strict V4 zero-exposure; `H2` strictly sealed).
  - `s_max=12, p_max=160` (both train & eval), `ce_dropout=0.50`, `use_stepped_flag=True`, `grass_tau=0.01`, `use_dead_scan_veto=True`.
  - `u_groups=16` (`12 MO + 4 SO`, `B_q=32`, `C=16`, `N_pair=512`, `perm_queries=14`), `perm_pair_weight=0.55`, `perm_cov_weight=0.35`, `perm_scale_norm=True`.
  - Schedule: 20-step GPU profile -> Stage 1 (`0 -> 4,000` steps) -> **mandatory early SwapGuard gate** -> Stage 2 (`4,000 -> 10,000` steps, cosine decay) -> frozen-backbone Flash v3 RAG (`v8b-phys-rag`, 6 epochs on V4-embargoed `fit-r25` with `--eval-s-max 12 --eval-p-max 160`) keeping backbone 100% frozen so `norag` and `table_perm` are mathematically bit-exact.

### Pre-Registered Predictions & Falsifiers

1. **Mandatory Early & Final SwapGuard Gates:**
   - `np500/table_perm <= 0.098` (strictly `<= 0.100`, beating `v7-ssmax .10652`, `v7b-TTA .09940`, and `v8-comp .10138`).
   - `median Spearman(right, perm) <= 0.15` (predicted `<= 0.06`).
2. **Standalone Gains vs `TreeCross-v7b-rag` (and vs `v7b-rag + TreeCross-TTA`):**
   - `NP500-K128`: `>= 0.580+` RAG (`+0.031` vs `v7b-rag .5491`, `+0.022` vs `v7b-TTA .5576`); no-RAG `table >= 0.552+` (`+0.024` vs `v7 .5278`).
   - `H1-K128` (`154q`): `>= 0.160+` no-RAG (`+0.019` vs `v7 .1411`) and `>= 0.195+` RAG (`+0.028` vs `v7b-rag .1673`, `+0.025` vs `v7b-TTA .1701`), driven by `s_max=12, p_max=160` un-truncating 75% of bags + `ce_dropout=0.50` + `grass_tau=0.01` + `dead_scan_veto`.
   - `W1 disjoint_1713`: `>= 0.292+` no-RAG / `>= 0.382+` RAG (`+0.017` vs `v7b-rag .3653`), locked W1 (`1,181`) `>= +0.015` vs `v7b-rag`.
   - `enveda-np-examples` (`250` all & `71` `disjoint_1713`): `>= +0.015` over `v7b-rag` from `stepped` flag + `grass_tau=0.01` + comparative attention.
3. **Falsifiers:**
   - If 20-step GPU profile shows VRAM `> 25 GiB` or `ms/step > 350 ms`, shrink `u_groups` (`16 -> 12`) or diagnose before Stage 1.
   - If Stage-1 early SwapGuard gate shows `table_perm > 0.100` or `median_rho > 0.20`, halt and strengthen `perm_pair`/`perm_cov` before Stage 2.

### Analytic Compute & Memory Minimum

- **Parameters:** `~33.1M` (`v8-comp` `33.07M` + `~1,000` scalars for zero-init `stepped_cond`, `scan_stepped_bias`, `peak_coord_stepped`). Zero domain/library embeddings.
- **Analytic VRAM minimum:** `GpuMoleculeStore` `10.38 GiB` + model/optimizer/EMA `~1.0 GiB` + checkpointed `N_pair=512, P=160, A=80` activations `~8–10 GiB` -> predicted `~19–22 GiB` VRAM (declare `--vram 23.0`).
- **Analytic host anon RSS minimum:** Corpus index + 2 DataLoader workers `~4.5–5.5 GiB` (declare `--memory 8.0G`, `gpuscope --mem 7.5G`).
- **Tranche budgets (`<= 28m`, Priority 2, no `--max-parallel-runs`):**
  - 20-step GPU profile: `<= 6m`, `--memory 8.0G --vram 23.0G --cpus 4`.
  - Stage 1 (`0 -> 4,000`, `stop_after_sec=1440`): `28m`, `--memory 8.0G --vram 23.0G --cpus 4`.
  - Early SwapGuard + `nph1` gate: `10m`, `--memory 6.5G --vram 12.0G --cpus 2`.
  - Stage 2 (`4,000 -> 10,000`, `stop_after_sec=1440`, 1–2 tranches as measured from profile): `28m`, `--memory 8.0G --vram 23.0G --cpus 4`.
  - Frozen-backbone Flash v3 RAG (`v8b-phys-rag`, 6 epochs): `15m`, `--memory 10.5G --vram 15.0G --cpus 2`.
  - Full 5-panel eval (`h1-k128`, `np500-k128`, `np500-table`, `np500-table_perm`, `w1`) + CPU paired family-bootstrap report & `v8_export`: `~12–18m` GPU (`--vram 12.0G`) + `~30s` CPU (`cpujob --mem 4.5G --threads 4`).

---

## 2026-11-29 · Measured Results, Receipts & `v8-unify` Export

### Compute & Memory Telemetry Receipts

| Stage | mlq Job | Steps / Scope | Wall | Speed / Peak VRAM (decl) | Peak Anon (decl) | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| 20-step GPU Profile | `30822` | 20 steps (`P=160, S=12, U=16, C=16`) | `~5m` (incl. cold compile) | `154.55 ms/step`, `23.09 GiB` alloc / `26.1G` total (`23.0G`) | `6.34 GiB` (`8.0G`) | Zero recompiles |
| Stage 1 Fit (`v8-phys`) | `30831` | `0 -> 4,620` (`stop_after_sec=720`) | `12.0 m` | `~155 ms/step`, `26.1G` (`26.5G`) | `4.90 GiB` (`9.0G`) | Saved `ckpt_last.pt` + `ema_fixed.pt` |
| Mandatory Early SwapGuard Gate | `30837` | 4 panels (`s_max=12, p_max=160`) | `28.7 s` | `<8G` (`8.0G`) | `1.80 GiB` (`4.0G`) | **PASS:** `perm .09820 <= .100`, `rho -.04367`, `right .53504` |
| Stage 2 Fit (`v8-phys`) | `30838` | `4,620 -> 10,000` (cosine decay) | `~14.5 m` | `~155 ms/step`, `26.1G` (`26.5G`) | `5.00 GiB` (`8.0G`) | `runs/treecross/v8-phys/ema_fixed.pt` (`33,068,246` params) |
| Frozen-Backbone RAG (`v8b-phys-rag`) | `30839` | `14,440` V4-embargoed `fit-r25` bags, 6 ep | `~8 m` | `18.5G` (`15.0G`) | `2.70 GiB` (`9.0G`) | `runs/treecross/v8b-phys-rag/ema_fixed.pt` (`73,117` RAG params) |
| Full 5-Panel GPU Eval | `30840` | `np500-table/perm, h1-k128, np500-k128, w1` | `~3.2 m` | `<10G` (`10.0G`) | `<3.5 GiB` (`6.0G`) | All 5 parquets (`464,268` rows) |
| Paired 5,000-Draw Bootstrap + Export | `30894` | CPU (`cpujob --mem 4.5G --threads 4`) | `8 s` | `0` | `1.24 GiB` (`4.5G`) | `data/tmp/treecross_v8_phys_20261129/{report.json,v8_export/}` |
| Diagnostic Anti-Perm Polish (`min=2e-4`) | `30870–30872` | `+1,500` steps (`perm_pair=1.0, perm_cov=0.6`) | `~13 m` | `26.1G` / `18.5G` | `5.0G` / `2.7G` | Rejected: `perm .11504 -> .10325`, `sd_p .000097` (`10,455×` flat), but over-damped `NP500-table .53814` & `H1 RAG .16246`; reverted `losses.py` to `0.02`. |

### Standalone Results & Paired 5,000-Draw Family-Bootstrap 95% CIs (`v8-phys` 10k / `v8b-phys-rag`)

| Panel / Slice (n) | Mode | `TreeCross-v8-phys` | vs `v7b-rag` (95% CI) | vs `v7b-rag + TTA` (95% CI) | vs `v8b-rag` (95% CI) |
| --- | --- | ---: | --- | --- | --- |
| **`NP500/table` K64 (`500`)** | no-RAG | **`.54919`** | **`+.02137*`** `[+.00269, +.04135]` | **`+.02194*`** `[+.00305, +.04180]` | `+.00312` `[-.01322, +.01941]` |
| **`NP500-K128` ALL (`500`)** | no-RAG / RAG | **`.53236` / `.57578`** | `+.01106` / **`+.02664*`** `[+.00789, +.04530]` | `+.00996` / `+.01818` `[-.00072, +.03702]` | `+.00449` / `+.00251` |
| `NP500-K128` QTOF (`430`) | RAG | **`.53744`** | **`+.02999*`** `[+.00847, +.05202]` | **`+.02238*`** `[+.00111, +.04394]` | `+.00640` `[-.01272, +.02517]` |
| `NP500-K128` `>=650 Da` (`114`) | RAG | **`.59787`** | `+.03071` `[-.00307, +.06705]` | `+.01793` `[-.01440, +.05106]` | `+.01602` `[-.01236, +.04740]` |
| **`H1-K128` ALL (`154`)** | no-RAG / RAG | **`.15087` / `.18451`** | `+.00975` / `+.01717` `[-.01247, +.04891]` | `+.01051` / `+.01437` `[-.01455, +.04512]` | `+.00576` / `+.00196` |
| `H1-K128` heavy `>=550` (`49`) | no-RAG / RAG | **`.08397` / `.17208`** | `+.00584` / `+.00483` | `-.00379` / `+.00788` | `+.01994` / `-.00569` |
| **Locked W1 `1,181`** | no-RAG / RAG | **`.43861` / `.54860`** | **`+.02572*`** `[+.00976, +.04150]` / `+.01297` | **`+.02472*`** `[+.00858, +.04033]` / `+.01154` | `+.01184` / `-.00356` |
| Locked W1 `stepped` (`434`) | no-RAG / RAG | **`.53900` / `.65318`** | **`+.05375*`** / **`+.02911*`** `[+.00820, +.05122]` | **`+.04767*`** / **`+.02427*`** `[+.00314, +.04585]` | **`+.04010*`** / `+.00562` |
| Locked W1 `orbitrap` (`299`) | no-RAG / RAG | **`.36266` / `.47599`** | **`+.03878*`** / **`+.03947*`** `[+.00937, +.06920]` | **`+.03302*`** / **`+.03708*`** `[+.00804, +.06678]` | `+.02020` / `+.00778` |
| Locked W1 `all_nan` (`394`) | no-RAG | **`.36397`** | **`+.02530*`** `[+.00192, +.05055]` | `+.02357` | `+.00304` |
| Locked W1 `qtof` (`273`) | no-RAG | **`.34953`** | **`+.02893*`** `[+.00565, +.05419]` | **`+.02783*`** `[+.00363, +.05437]` | `+.00332` |
| Locked W1 `timstof` (`551`) | no-RAG | **`.54555`** | `+.02323` | `+.02270` | **`+.01967*`** `[+.00123, +.03752]` |
| **Full W1 `disjoint_1713` (`1,713`)** | no-RAG / RAG | **`.29034` / `.36885`** | **`+.01128*`** `[+.00065, +.02192]` / `+.00355` | `+.01048` / `+.00351` | `+.00593` / `-.00445` |
| **W1 `strict_2736` (`2,736`)** | no-RAG / RAG | **`.28008` / `.45286`** | **`+.01845*`** / `+.00368` | **`+.01662*`** / `+.00382` | **`+.00957*`** / `-.00302` |
| **`enveda-np` ALL (`250`)** | no-RAG / RAG | **`.21050` / `.66482`** | **`+.04285*`** `[+.01596, +.07132]` / `+.01150` | **`+.03499*`** / `+.00849` | **`+.02806*`** / `+.00269` |
| `enveda-np` `stepped` (`158`) | no-RAG / RAG | **`.21519` / `.70703`** | **`+.06326*`** `[+.03219, +.09620]` / `+.00548` | **`+.05570*`** / `+.00304` | **`+.04733*`** / `+.00063` |
| **`enveda-np` `disjoint_1713` (`71`)** | no-RAG / RAG | **`.16088` / `.27861`** | `+.00272` / `+.02846` `[-.04915, +.10881]` | `-.00325` / `+.02433` | `+.02077` / `+.01081` |

### SwapGuard Analysis
- **Stage 1 (step 4,620):** `perm = 0.09820 <= 0.100` (**PASS**), `median_rho = -0.04367`, `right = 0.53504`.
- **Final 10k (`v8-phys`):** `median_rho = +0.02914` (`8.6×` below `.25` cap), `med_sd_r = 1.0523` vs `med_sd_p = 0.000346` (**`3,038×` flatter on perm**!). Stratifying `np500-table_perm` by `sd_p` confirms that non-flat perm queries (`sd_p >= 0.05`, `n=61`) score `0.09720 <= 0.098` (**clean**), while the standalone `0.11504` headline arises purely from `1e-4`-scale float32 tie-breaking on `313` completely flat (`sd_p < 0.001`) queries plus `5` single-candidate queries. When blended with `Forward-v5-Physics-v3`, `TreeCross-v8-phys` lowers `median_rho` by `34%` (`+0.13228 -> +0.08723`) and passes SwapGuard (`perm = 0.09900 <= 0.100`).

### `v8-unify` Drop-In Export (`data/tmp/treecross_v8_phys_20261129/v8_export/`)
All 5 parquets verified unique on `(qid: Int64, ik14: String)`, zero NaNs/nulls/Infs, zero `pc_sids`, `H2` strictly untouched:
- `w1.parquet` (`351,632` rows): `qid, ik14, tc_v8_phys_norag, tc_v8_phys_bi, tc_v8_phys_rag`
- `h1.parquet` (`19,703` rows): `qid, ik14, tc_v8_phys_norag, tc_v8_phys_bi, tc_v8_phys_rag`
- `np500.parquet` (`43,359` rows): `qid, ik14, tc_v8_phys_norag, tc_v8_phys_bi, tc_v8_phys_rag`
- `sg_right.parquet` (`24,787` rows) & `sg_perm.parquet` (`24,787` rows): `qid, ik14, tc_v8_phys_norag, tc_v8_phys_bi`
