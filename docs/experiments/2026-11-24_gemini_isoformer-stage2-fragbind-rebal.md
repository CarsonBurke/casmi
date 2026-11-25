---
date: 2026-11-24
line: gemini
arm: isoformer-stage2-fragbind-rebal
status: planned
result: unknown
topics: architecture, omni, neural-ranker, np-chemistry, training-recipe, shortcut-leakage, speed
code: src/casmi/isoformer/, scripts/gemini/build_stage2_lists.py, scripts/gemini/count_stage2_edges.py, tests/test_isoformer.py
runs: runs/isoformer/stage2-full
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
