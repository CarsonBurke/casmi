---
date: 2026-12-11
line: v33
arm: t245-af3-template-probe
status: completed
topics: analogs, architecture, library-matching, neural-ranker, shortcut-leakage
result: PASS — pre-specified mixed_sym_both comb_cond +21 net flips (+0.0096 [+0.0018,+0.0164] panel-915 dMRR); post-hoc serving-pure shifted-analog (c1_share=0, |dM|>=0.05 Da) +35 flips (+0.0175 [+0.0050,+0.0276] dMRR, Perm AUC 0.5006); q_unif matches Forward-v8 posterior (0.6816 vs 0.6781 AUC, <15m CPU cache)
---

## 2026-12-11: t245-af3-template-probe (v33)

### Question & Pre-Registered Gate
Does AF3-style fragment-level peak-shift alignment against query-retrieved `reflib_v2` templates (`M=8`, matching unshifted fragments at `dmz=0` AND shifted complements at `dmz=dpmz` via posterior-weighted Morgan/WL fragment sketches) resolve same-formula positional-isomer losses on `eval_1012_v13cond` (`v32_zs_oof_scores.parquet`) without leaking structure priors?

- **Pre-registered pass bar:** `>= +15` net flips on all same-formula truth-vs-top-rival pairs (`n=906`: `859` C2+C3 = `575` wins + `284` losses, `47` C1), positive signal in BOTH Tanimoto bins (`>=0.6` and `0.4-0.6`), and permuted-template control flat (`dMRR < 0.01`, Perm AUC near `0.50`).
- **Pre-specified primary arm:** `mixed` (`c1_share=0.5`, Forward-v8 posterior `q_post`, `comb_cond`).
- **Post-hoc ablations (explicitly separated from primary):** pure-similarity retrieval (`c1_share=0.0`: `analog_sym_both`, `analog_dpmz_nz_serving` with `|dM|>=0.05 Da`), peak-centered `comb_cent` (cancelling whole-molecule similarity), `q_unif` (3-cut min-cut uniform over `mol_cache()` with zero Forward pass) vs `q_argmax` vs `q_post`, Morgan/WL radii, and folded `uint8` CountSketch.

### Code, Compute & Data
- Scripts & full report: `data/tmp/t245_template_probe_20261211/{stage1_retrieve.py,stage2_v8_sketches.py,stage3_align_and_eval.py,stage3b_symmetric_audit.py,report.json}`.
- GPU sketch pass: `mlq 35756` (BF16 RTX 5090, `176.7s`, `2.38 GiB` peak VRAM, `2,430/2,430` candidates + `11,623/11,643` templates).
- Critical red-team audit caught in Stage 3b: per-candidate `mask_self=True` creates asymmetric template sets when one candidate self-hits (`98/906` queries in `mixed`, `53/906` in `analog`). All headline numbers below use either **strict pairwise-symmetric (`sym_both`)** or **serving-pure shifted analogs (`analog_dpmz_nz_serving`, `|dM|>=0.05 Da`)** where self-hits are structurally impossible.

### Results (4-Fold Family-Disjoint OOF Add-On to `v32_zeroshot`, Paired Family-Cluster 95% CI on Panel-915)

| Arm (Pre-spec vs Post-hoc) | C2+C3 (`n=859`) Flips | C2+C3 Panel-915 `dMRR@25` [95% CI] | All SF (`n=906`) Flips | All SF `dMRR@25` [95% CI] | Permuted Ctrl (`real_w` / `refit`) |
|---|---:|---|---:|---|---|
| **Pre-spec primary:** `mixed_sym_both` `1p_comb_cond` | **+20** (+30/-10) | **+0.00904** `[+0.00153, +0.01561]` | **+21** | **+0.00959** `[+0.00177, +0.01639]` | +0 (`+0.00019`) / +1 (`+0.00055`) |
| *Post-hoc:* `analog_dpmz_nz_serving` `1p_comb_uncond` | **+33** (+49/-16) | **+0.01641** `[+0.00403, +0.02634]` | **+35** | **+0.01750** `[+0.00503, +0.02758]` | -2 (`-0.00137`) / +6 (`+0.00348`) |
| *Post-hoc:* `analog_dpmz_nz_serving` `1p_comb_cent` | **+30** (+53/-23) | **+0.01486** `[+0.00179, +0.02614]` | **+33** | **+0.01650** `[+0.00362, +0.02751]` | -3 (`-0.00191`) / +3 (`+0.00214`) |
| *Post-hoc:* `analog_sym_both` `2p_unsh_sh_cond` | **+38** (+58/-20) | **+0.01747** `[+0.00568, +0.02741]` | **+40** | **+0.01856** `[+0.00681, +0.02852]` | +0 (`+0.00019`) / +7 (`+0.00370`) |
| *Baseline:* `analog_dpmz_nz_serving` `1p_whole_wl_ONLY` | +28 (+52/-24) | +0.01110 `[-0.00036, +0.02067]` | +30 | +0.01219 `[+0.00071, +0.02198]` | -5 (`-0.00285`) / +6 (`+0.00236`) |

- **Against `ll_E` alone (`analog_sym_both`, C2+C3 `n=859`):** `1p_comb_cond` achieves **+183 net flips** (`+208/-25`), `dMRR = +0.1350 [+0.0850, +0.1946]` (permuted `real_w = +0.0080`, `refit = +0.0047`). Whole-mol WL leaked `+0.0181` on `ll_E` permuted control.
- **Per-Tanimoto-bin check (symmetric `max(T_t, T_r)`, C2+C3 `comb_cond`, 95% family-cluster CI):**
  - `>= 0.60` (`n=268`, 146 fams): **`AUC 0.7201 [0.6729, 0.7813]`** (`losses n=107: 0.6449 [0.5633, 0.8000]`, perm `0.4888 [0.4408, 0.5633]`).
  - `0.40–0.60` (`n=125`, 100 fams): **`AUC 0.6920 [0.6008, 0.7765]`** (`losses n=47: 0.6596 [0.5096, 0.8100]`, perm `0.4960 [0.4212, 0.5741]`).
  - `< 0.40` (`n=466`, 364 fams): `AUC 0.5397 [0.4911, 0.5856]` (`losses n=130: 0.5962 [0.5040, 0.6818]`).
- **Key ablations:**
  - `q_unif` (3-cut min-cut uniform over `mol_cache()`, ZERO Forward pass) matches Forward-v8 posterior (`0.6816` vs `0.6781` AUC; hard argmax drops to `0.6729`).
  - Morgan/WL `r1+r2` (`0.6182`) ≈ `r2` (`0.6217`) > `r1` (`0.5931`); folded `uint8` CountSketch matches/beats exact sparse hashes (`+34` vs `+31` flips).
  - Full `reflib_v2` (`285k` mols, `1.33M` spectra) cache profile: **`< 15 min` CPU** with `q_unif` (`1.60 GB` exact atom-posterior `u8` or `5.34 GB` dense `128d u8`) vs `~45 min` GPU with Forward-v8 posterior.

### Design Decision for `E-v33` & `JointForwardPairformerV33`
1. **GO** on learned AF3 template cross-attention (`(C, P) <-> (M=8, P_tmpl)`).
2. Retrieve top `M=8` templates by **pure spectral similarity across all non-excluded `reflib_v2`** (no forced `c1_share=0.5` quota AND no hard `|dM|>=0.05` filter in the learned model so non-excluded same-formula isomer templates remain available with continuous `dM` input).
3. Build the persistent once-ever `reflib_v2` per-peak sketch store using **`q_unif` + `r1+r2` WL folded sketches** on CPU (`< 15 min`, 0 GPU, 100% fold- and model-invariant).
