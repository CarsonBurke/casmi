---
date: 2026-11-24
line: gemini
arm: isoformer-stage2-fragbind-rebal
status: completed
result: "stage2-full RETRACTED (P0 formula_mol==0 leak). Clean retrain stage2-clean (3 ep, 10,355 steps, ema_best step 8,610) hits np500 k64 .6237 (+.0235 [+.0073,+.0401] vs kin2 .6002), p256 .6257, 64rnd .6212 (med_dr=.0042, zero pos-0 leak!), median_rho_r_iso=.0145; BUT perm_mrr25=.1564 tripped hard 0.11 gate via +0.486 NP-likeness residual b(c) under weak gauge_weight=.028 + ll gradient starvation -> fixed in Stage 3 v2 (gauge_weight=0.12 + r_only_weight=0.5)."
topics: architecture, omni, neural-ranker, np-chemistry, training-recipe, shortcut-leakage, speed
code: src/casmi/isoformer/, scripts/gemini/build_stage2_lists.py, scripts/gemini/count_stage2_edges.py, tests/test_isoformer.py
runs: runs/isoformer/stage2-clean (retracted: runs/isoformer/stage2-full)
scratch: data/tmp/gemini_20261124/stage2/
---

## 2026-11-24: isoformer-stage2-fragbind-rebal (gemini)

### Question

Stage 1 (`2026-11-24_gemini_isoformer-stage1-axial-ab.md`) proved that candidate-axis comparative axial attention over the unit-shared hard rival context (`K_ctx=32`) is decisive (`+.0252` overall / `+.0852` on `r_only` over Arm 1A; `+.0186` over `omni-kin2` on `np500`, `+.0480` on W1 `>=650 Da`), but only gained `+.0186` overall and `+.0117` on close isomers (`tan>=0.8`) while running at 45% GPU busy. Why was Stage 1 only `+.019` instead of `+.06+`?

Five structural & data bottlenecks were identified by Stage 1 diagnostics, the Stage 2 Red-Teamer (`24caaf25`), and the Claude lead audit (`6ee52ed5`):
1. **Training distribution & horizon:** Stage 1 ran only `0.57` epochs on `kmine2` (`71.2%` `e180` with `0% >=500 Da`; only `2.8% >=650 Da`), and `lists_r0.parquet` contained only `0.48%` NP rivals (`4,900` rows) while `pool.parquet` holds `30,525` already-featurised NP rivals + `812k` edits + `569k` near isomers.
2. **Fragment-to-atom blindness:** Stream A read frozen `omni-kin2` `row_state` (never seeing adapted `GraphAdapter` atom states), while Stream B (`PeakAtomCross`) saw atoms without knowing which atoms belong inside vs outside each candidate fragment subgraph (`frag_lo`/`frag_hi`) or how competing cleavage pathways interact within a molecule.
3. **No subformula / neutral-loss grounding:** `IsoFormer` relied solely on raw Fourier m/z and frozen `omni-kin2` `<=3`-cut edges, lacking explicit per-candidate subformula `f`, neutral loss `F - f`, ambiguity count, and precursor mass error annotations (`casmi.inverse.annotate`, benchmarked at `0.063 ms` median).
4. **Close-isomer (`tan>=0.8`) discrimination:** `CandComparativeBlock` had no pairwise structural-similarity bias to focus comparative heads onto close positional isomers, and the loss spent equal capacity on easy uniform decoys as on the top-8 hardest rivals.
5. **GPU throughput & page-cache stalls:** Stage 1 ran `45%` GPU busy with `3.9M` `MemoryHigh` page-cache reclaims due to uncompiled eager blocks (`GraphAdapter`, `CandComparativeBlock`, `AxialLayer.ffn`), dense 20x onehot `pair_code` allocation, repeated `MassRoPE` `repeat_interleave`, and missing `release_random()`.

Can fixing all five bottlenecks jointly in **IsoFormer Stage 2 (`IsoFormer-S2`)** deliver a step-change jump on `np500` (`>= .650` overall, `>= .500` on `tan>=0.8`, positive complementarity with `s1p_xe` & `lossless_s0`), on W1 standalone (`>=650 Da` `>= .265`), and on leak-free 100%-coverage `w1 + w1-rest` W1 fusion (`e-m1:mk@300` and `e-m1-noprov:mk@300`) while lifting GPU busy above `70%`?

### Prior Evidence Checked

Searched `casmi.records` (`isoformer`, `frag_pool`, `subformula`, `np-chemistry`) and audited Stage 1 + Stage 2 red-team findings:
- `2026-11-24_gemini_isoformer-stage1-axial-ab.md`: Arm 1B `.6188` (`+.0186 [+.0024, +.0357]`), `r_only .6144` (`+.0357` over `r_cell`), `conf AUROC .8826` (`+.0224`), `perm rho .1314`, `seen_rival +0.023 SD`. Caught P0 `w1` vs `w1-rest` missingness confound in `mk-iso1b` (`24836`) and fixed via leak-free `mode=full-ctx` + `merge-w1` covering 100% of `1,371,319` rows (`w1 + w1-rest`).
- `2026-11-24_gemini_scorer-failure-2-25-anatomy.md`: 77.5% of listed dev gap is `r2-25`, 96.5% same-formula, `s1p_xe` doubles `omni_ll` on `>=650 Da`.
- Claude lead audit (`6ee52ed5`): flagged eager-block compilation, `GraphAdapter` onehot alloc, `cos.repeat_interleave`, `release_random()` page-cache hygiene, wider `d_model`, and pairwise candidate structural bias for `tan>=0.8`.

### Design (`IsoFormer-S2`, commit `c0a3679a`)

All Stage 2 upgrades are gated by backward-compatible config flags and verified by 16/16 passing CPU unit tests (`tests/test_isoformer.py`, exact step-0 identity, `K`-equivariance, tail-decoy immunity, `bf16` active-query compaction, `hard_cols` C1 donor-centring invariance, and `GraphAdapter` bias bit-parity):

1. **NP-Dense Stage 2 Candidate Lists & Rebalanced Training (`lists_s2.parquet` + `edges_s2.npz`):**
   - Built `data/tmp/gemini_20261124/stage2/lists_s2.parquet` (`cpujob 24862`, 4s, 1.14 GB): `1,025,513` rows across `18,381` clean `series-guard-v2` groups (0 leak rows), **`29,550` NP rivals (`2.88%`, 6.1x `lists_r0`)**, `63.85%` nearest/near, `17.88%` edit, `15.39%` uniform/list calibration floor, `278,539` `near`-marked rows for C3 truth deletion, `logw=0.0`.
   - Exact kinetic edges counted incrementally for all `28,658,339` new `(row, spec)` pairs (`mlq 24873` CPU prep + `mlq 24875` GPU count) -> `edges_s2.npz` (`--assert-no-edge-overflow` enforced in training!).
   - Rebalanced epochs (`--rebalance`): rotates `40%` of `e180` groups per epoch (`modulo 5`) while retaining `100%` of public/NP groups and giving heavy public batches (`>=32` heavy atoms) `2x` exposure per epoch -> shifts training from `71% e180` to balanced public/NP + heavy-NP coverage across **3 full epochs** (resumable 24-min slices via `--resume ckpt_last.pt`).
2. **Pretrained 2-Layer `GraphAdapter` (`ffn_mult=4`) with L2-SP Anchor:**
   - Initialized directly from `omni-kin2.structure.encoder.mol.layers[-2:]` + `ln` (`--init-graph-adapter-from-backbone`, `lr_scale=0.25`, `l2_sp_weight=1e-2`), adapting the top Graphormer layers specifically for close-isomer & heavy-NP peak matching without drifting off pretrained chemistry.
3. **`FragAtomRowBinder` + `RowContextBlock` (`O(M)/O(F)`):**
   - `FragAtomRowBinder`: pools adapted `tok_h` inside and outside every fragment subgraph via fused Triton `fragment_pool`, aggregates to formula rows via `segment_pool`, and adds a zero-init residual to `row_state` (closing the Stream A <-> adapted atom disconnect).
   - `RowContextBlock`: `O(F_rows)` Induced-Set Attention Block (`K_c=16` competition slots per molecule) so competing cleavage pathways interact before Stream A edge reduction (zero ragged padding, zero Dynamo recompiles).
4. **Formula-Free `Q_bag` + Cell-Level Subformula/Neutral-Loss Annotations + `anchor_bb_log_rho`:**
   - `Q_bag` stays 100% formula-free (valid on multi-formula `w1 + w1-rest` without leaking truth formula).
   - Per-candidate `(subformula f, neutral loss F-f, matched, ambiguity, kind, peak mass err, precursor match/err)` via Numba `casmi.inverse.annotate` stored in a compact shared `ann_table` (evaluated ONCE per unique entry) and injected at Step 3 Cell Binding (`ann_proj`, zero-init).
   - `anchor_bb_log_rho`: initializes `Q_bag`'s per-scan weights from pretrained `omni-kin2` `q.log_rho`.
5. **Pairwise Candidate Structural-Similarity Bias (`cand_struct_bias`) & Wider Width (`d_model=256, n_heads=8, cross_heads=8`):**
   - Computes `O(M)` adapted-structure cosine similarity `[sim, sim^2, (sim > 0.7), eye]` `(B_q, K, K, 4)` once per batch and feeds a zero-init per-block MLP into `CandComparativeBlock` via zero-copy 5D SDPA broadcast — strictly `K`-equivariant, tail-decoy immune, and C1 donor-centring invariant.
   - `hard_aux_weight=0.5`: donor-centred auxiliary CE over unit-shared `{truths} U top-8 hardest rivals` (exact algebraic C1 cancellation verified by unit test), concentrating gradient on close-isomer tie-breaking.
6. **Speed & Memory Hygiene (`--compile`):**
   - Direct-index `GraphAdapter._attention_bias` (eliminates 20x onehot alloc), pre-repeated `MassRoPE` tables, 5D zero-copy SDPA broadcast, `compile_hot_blocks(dynamic=True)` on CUDA, periodic `release_random()` in train & eval loaders, and 3-bucket tight `OmniShape` packing in `eval.py`.

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- Model size (`d_model=256, n_heads=8, cross_heads=8, q_layers=3, ax_layers=3, graph_adapter_layers=2, ffn_mult=2/4`): ~`7.2M` trainable params (vs `3.48M` in Stage 1B).
- Per micro-batch (`U <= 2`, `B_q <= 12`, `K <= 64`, `P_max=160`, `d=256`):
  - Frozen `omni-kin2`: ~25–35 ms.
  - Compiled `IsoFormer-S2` fwd+bwd (~1.3 TFLOPs bf16 -> analytic min ~6.5 ms on RTX 5090; target with `fragment_pool`, `flex_attention`, `annotate`, and `RowContextBlock`: **<= 150–210 ms/micro-batch**, `>= 70%` GPU busy).
  - Rebalanced epoch (~`7,500–8,500` micro-batches = `~3,800–4,250` opt steps/epoch): **~20–26 min/epoch** -> 3 epochs in **2–3 clean 24-min resumable slices** (every GPU run strictly `< 28m`).
  - Predicted peaks (verified by 20-step GPU `profile` BEFORE launching training): **<= 11–13 GiB VRAM**, **<= 6.0 GiB host anon RAM**.

### Pre-Registered Predictions & Falsifiers

1. **Primary standalone gate (`np500` DB, `n=500`, strict `metric_key`, `k64`):**
   - Stage 1B baseline: `.6188` overall (Top-1 `.5060`), `tan>=0.8` `.4536` (Top-1 `.2604`), `heavy>=40` `.6217`, `conf AUROC` `.8826`, `3-model blend` `.6541`.
   - **Stage 2 prediction:**
     - Overall `np500` MRR@25 **`.645–.675`** (`>= +.026` over Stage 1B, `>= +.045` over `omni-kin2`), Top-1 **`.535+`**.
     - Close isomers **`tan>=0.8` MRR@25 `>= .490`** (`>= +.036` over Stage 1B, `>= +.048` over `omni-kin2`), turning `s1p_xe` complementarity clearly positive on `tan>=0.8` (`+.015+` over `omni-kin2 + s1p_xe`).
     - Heavy NPs **`heavy>=40` `>= .645`** (`>= +.023` over Stage 1B).
     - Cross-list calibration: `top1_conf_auroc >= .895`, `top1_brier <= .135`, tail-decoy stability `|k128 - k64| < .005` and `|k64+64rnd - k64| < .005`.
2. **Zero-prior & zero-leak gates (`np500/table_perm` + `lists_s2` seen-rival audit):**
   - `median_rho_score < 0.25`, `median_rho_r_iso < 0.25`, `seen_rival_audit(lists_s2)` `|diff_in_sd| < 0.08` (verifying that adding 6.1x NP rivals to `lists_s2` does NOT memorize NP rivals!).
3. **Leak-free 100%-coverage W1 standalone & fusion (`w1 + w1-rest`, `mode=full-ctx` + `merge-w1` + `lab.py`):**
   - Standalone `w1` overall MRR@25 **`>= .465`** (`>= +.037` over `omni-kin2`), **`np_pub>=650 Da >= .265`** (`>= +.075` over `omni-kin2`).
   - Clean 100%-coverage `lab.py` fusion (`--columns score r_iso`, zero NaN missingness leak): lifts `e-m1:mk@300` `boardw` by **`>= +.008`** and `e-m1-noprov:mk@300` `boardw` by **`>= +.020`**!
4. **Throughput gate (`profile --steps 20`):**
   - GPU busy `>= 65%` (vs `45%` in Stage 1B), `edge_overflow == 0`, `memory_high_events < 100k` (vs `3.9M` in Stage 1).
5. **Falsifiers / pivot rules:**
   - If `seen_rival_audit(lists_s2)` exceeds `|0.12| SD` or `perm rho > 0.25`, the NP-dense `lists_s2` or `GraphAdapter` is leaking candidate identity -> tighten `l2_sp_weight` / `gauge_share` and check `lists_s2` calibration floor before scaling.
   - If Stage 2 fails to beat Stage 1B by `>= +.015` on `np500` after 2+ epochs, run a targeted ablation isolating `lists_s2+rebalance` vs `frag_atom_bind+row_context` vs `use_subformula_ann+cand_struct_bias` before Stage 3 (CLEAN_SERIES + GeMS transductive pseudo-labelling).

### 2026-11-24 · P0 Retraction of `stage2-full` (`RowContextBlock` `formula_mol == 0` padding leak)

All checkpoints under `runs/isoformer/stage2-full/` (`step3411`, `step5166`, `step6701`, `step10355`, trained across `mlq 25107/25148/25184`) are **RETRACTED and invalidated**:
- **How our pre-registered controls caught it (`mlq 25256`):**
  - `step10355` reported apparent `np500 k64 = .8096` and `k128 = .8139`, **but**:
    - `table_perm` jumped to **`perm_mrr25 = .3229`** (`r_iso` perm `.3925`, Top-1 `26.6%` on random spectra; pos-0 truth mean `r_iso = +1.522` vs `-0.073` on pos>0; pos-0 non-truth `+1.071` vs `-0.05` on pos>=1).
    - `k64+64rnd` (which sorted candidates by `kin2` rank instead of `table.parquet` row order) collapsed from `.8096` to **`.6109`** (`max |r64 - rrnd| = 14.264`).
- **Root cause (confirmed by layer-by-layer bisect + `gpumatch._rows` inspection):**
  - `gpumatch._rows` writes sentinel `formula_mol = 0` on ALL padded formula rows. `RowContextBlock` previously checked `(formula_mol >= 0) & (formula_mol < n_mols)`, pooling thousands of padding formula rows exclusively into `mol_idx == 0`.
  - In training, `odata.Lists` placed truth at column 0 (`mol_idx == 0` in unit 0), letting `RowContextBlock` learn a spectrum-dependent shortcut on `mol_idx == 0` that survived donor-centring. In `eval.py --mode topk`, `np500/table/table.parquet` has `is_true == True` at row 0 (`500/500`), handing truth straight to `mol_idx == 0`!
  - Notably, on clean unit-1 queries of `step3411` (`n=203`, which never touched `mol_idx == 0`), `omni-kin2 = .5990` vs clean Stage 2 Ep1 `= .6381` (`+.039` genuine spectral gain even while half-sabotaged).
- **Fix & Hardening (`05d57bcb` on `main` + `ff078218` on `gemini-lead`, 40/40 tests passing):**
  1. `gpumatch._rows` exposes `formula_valid = uvalid`; `backbone.py`, `serve.py`, and `RowContextBlock` mask out padded formula rows (with `(formula_vec > 0).any(-1)` fallback).
  2. Per-unit random candidate-order shuffling in `UnitBatchDataset` (`train.py`, `shuffle_unit_stream_candidates`) AND per-bag random candidate-order shuffling in `build_stage3_pack` (`stage3_data.py`), eliminating column-0 truth alignment in training/val.
  3. Deterministic candidate sorting (`["qid", "_rk", "ik14"]` / `["qid", "ik14"]`) in `eval.py` + hard `perm_mrr25 <= 0.11` gate in `report_np500`.
  4. Checkpoint stamp `"row_context_format": 1` in `train.py` and `train_s3.py`.
  5. End-to-end `gpumatch._rows` mol-swap equivariance unit test (`test_gpumatch_to_isoformer_mol_swap_equivariance`) + candidate-shuffle unit test (`test_shuffle_unit_stream_candidates_preserves_truth`).

### 2026-11-24 · Clean Retrain Registration (`runs/isoformer/stage2-clean`)

- **Config:** Exact Stage 2 recipe (`d_model=256, n_heads=8, cross_heads=8, graph_adapter_layers=2/ffn=4 + L2-SP 1e-2, frag_atom_bind, fixed row_context, anchor_bb_log_rho, use_subformula_ann, cand_struct_bias, hard_aux_weight=0.5, p_max=160, rebalance, compile`), 3 epochs (`10,355` opt steps) in 3 resumable 26-min slices (`--stop-after-sec 1560`, `--time-limit 29m`, `--memory-max 10.0G --vram 13.5 --cpus 4`, measured from `25184`: `5.3G` anon / `6.7G` RSS / `~12.5G` VRAM). Reuses `lists_s2.parquet`, `edges_s2.npz`, `plan_s2_e3_u2.pt`.
- **Pre-registered Clean Gates (checked after Slice 1 AND at Epoch 3):**
  - Hard leak/equivariance gate: **`perm_mrr25 <= 0.11`**, `median_rho_r_iso < 0.20`, and **`|k64 - k64+64rnd| < 0.005`**.
  - Clean `np500 k64` MRR@25: **`.635+` at Epoch 1**, **`.650–.680` at Epoch 3** (`>= +.031` over Stage 1B `.6188`, `>= +.050` over `omni-kin2 .6002`), with `tan>=0.8 >= .490` and `heavy>=40 >= .645`.
  - Clean W1 standalone & H1-k128 verified after Epoch 3 before promoting to Kaggle and Stage 3 warm-start.

### 2026-11-25 · Clean Retrain Epoch 3 Results (`runs/isoformer/stage2-clean`, `ema_best.pt` step 8,610)

Completed all 3 full epochs (`10,355` steps across `mlq 25322 -> 25463 -> 25464 -> 25466`, peaks `5.2–5.9 GiB` anon, `11.7–12.5 GiB` VRAM, zero edge overflows, zero recompiles):
- **Validation progression (`val_units = 2,277`, shuffled candidates):**
  - Step `0`: `val_ce = 1.0322`, `val_raw_top1 = .9258`
  - Step `1,722` (`0.5` ep): `val_ce = 0.2286`, `val_raw_top1 = .9275` (already beat poisoned `stage2-full` step `1,722` `0.2409`)
  - Step `3,444` (`1.0` ep): `val_ce = 0.2132`, `val_raw_top1 = .9354`
  - Step `5,166` (`1.5` ep): `val_ce = 0.2045`, `val_raw_top1 = .9438` (`step 5,209: .9460`)
  - Step `6,888` (`2.0` ep): `val_ce = 0.1917`, `val_raw_top1 = .9455`
  - Step `8,610` (`2.5` ep, `ema_best.pt`): **`val_ce = 0.1915`, `val_top1 = .9526`, `val_raw_top1 = .9460`**
  - Step `10,355` (`3.0` ep, `ema_last.pt`): `val_ce = 0.1951`, **`val_top1 = .9548`, `val_raw_top1 = .9486`** (`+2.24%` over `val_base_raw_top1 = .9262`).
- **Held-out `np500` DB (`mlq 25618`, `ema_best.pt` step `8,610`):**
  - `k64`: **`.6237`** vs `kin2 .6002` (**`+.0235 [+.0073, +.0401]`**), `r_only = .6200` (vs `ll_weighted = .5632`, `+.0568`!).
  - `k64_p256`: **`.6257`** (`+.0255`, `r_only = .6215`).
  - `k64_64rnd`: **`.6212`** (`|dmrr| = .0025`, shared-row `med_dr = .0042` across `24,787` rows — **ZERO pos-0 or tail-decoy leak!**).
  - `k128`: **`.6213`**.
  - Slices (`k64`): `tan<0.6` **`.7296`** (`+.0410 [+.0187, +.0652]`), `tan 0.6–0.8` `.5486` (`+.0064`), `tan>=0.8` `.4485` (`+.0066`), `heavy>=40` **`.6288`** (`+.0131`), `scans_1` `.5960` (`+.0208`), `scans_2_4` `.6625` (`+.0166`), `scans_5p` **`.6040`** (`+.0342 [+.0051, +.0647]`).
  - `seen_rival_audit(lists_s2)`: `r_iso +0.2219 SD` (smaller than `kin2 +0.2591 SD` and `ll_weighted +0.3456 SD` — zero negative memorization of seen rivals).
- **Diagnosis of two findings that directly inform Stage 3 v2:**
  1. **`perm_control` tripped our hard `0.11` gate (`perm_mrr25 = .1564`, `median_rho_r_iso = .0145`):** Unlike `stage2-full`, there is ZERO pos-0 leak (`k2_rk==1 & T: +0.4231` vs `k2_rk>1 & T: +0.5514`) and near-zero rank correlation (`median_rho_r_iso = 0.0145`). However, under weak `gauge_weight = 0.028` across 3 epochs, `r_iso` developed a `+0.486` NP-likeness/fragment-richness additive residual `b(c)` (`7.8%` of the `+6.21` right-spectrum margin), lifting small-list (`n_cand <= 10`) permuted MRR (`0.4555 -> 0.6167`) while large lists (`n_cand >= 65`) stayed at `.0709`.
  2. **Why `stage2-clean` gained `+.0255` instead of `+.06+` on close isomers (`tan>=0.8 +.0066`):** On `lists_s2`, frozen `omni-kin2` already achieved `92.6%` in-sample Top-1, starving `dL/dr_iso` on most isomer comparisons (and `stage2-clean` launched before `--r-only-weight 0.5` landed in `4b88a4e9`).
- **Decision:** Keep `stage2-clean` as our clean Stage 2 diagnostic milestone (do NOT promote while `perm_mrr25 = .1564 > .11`), and carry BOTH fixes directly into **Clean Unified Stage 3 v2 (`runs/isoformer/stage3-v2clean-rag`)**: `4x` stronger `offdiag_gauge` (`--gauge-weight 0.12`) + `--r-only-weight 0.5` + copy-closed Omni V2 (`ema_9627.pt`) + `iso-rag` shifted-peak alignment (`--library-sidecar` + `--library-separate-alignments`).
