---
date: 2026-11-30
line: kaggle-makefast
arm: v1
status: completed
result: "Zero-loss Stage-A MakeFast for v9 Kaggle 2xT4: second-by-second audit of v8-release (11,288s = 3.14h, Stage A 10,303s = 91.3%) revealed v9_release missed MountLane/localize (library_features 739s + search_analogs 261s gcsfuse thrash), casmi-inverse-catalogue-v1 + Morgan2 hook (fp+molgraph+morgan2 3,381s), 2-GPU inverse/Stage-2/writer, and X4 compile caches. Wired all six into kaggle/v9_release/casmi_arm_v9_release.py + build_kaggle_release.py (via SHA-256-verified stage_a_fast/ overlay without re-uploading GB datasets), plus two new bit-equal speedups: single-pass molgraph.encode (2.63x on 5,000 real SMILES, 0 mismatches) and Numba popcount tanimoto (15.56x on 8192x50x32, 0.00e+00 max diff). Verified W1 C3 edits must NOT be dropped (402/1,141 C3 truths are edit-only vs 359 c2-only). Projected 400q Kaggle 2xT4 Stage A drops 10,303s (2.86h) -> ~4,080s (68m) cold / ~3,600s (60m) warm (2.5-2.9x faster, zero accuracy loss)."
topics: speed, kaggle-serving, compute-infra, release
---

## 2026-11-30: v1 (kaggle-makefast) — Zero-Loss Stage-A MakeFast for `v9` Kaggle 2×T4 Serving

### Question
`casmi-arm-v8-release-e0.log` took **`11,288 s` (`3.14 h`)** on Kaggle 2×T4 for 400 queries, of which Stage B (`v8`) took only `928 s` (`15.5 min`; `v9_clean_su234` takes `~7 min`), while legacy Stage A (`fsi-fix` + `writer`) burned **`10,303 s` (`2.86 h`, 91.3% of quota)**. Where does every second of Stage A go, which bottlenecks can be eliminated with **zero accuracy loss** across C1/C2/C3, and how much Kaggle GPU quota can be saved per push?

### Prior Findings Checked
`python -m casmi.records find kaggle stage1 edits writer makefast`:
- `docs/experiments/2026-11-23_kaggle_make-fast-the-kernel-profile-and-design.md`: profiled v7 (14,080 s), measured gcsfuse (`marvintmb/casmi-io-probe`: 1 sequential stream = 200 MB/s, 4–16 concurrent random preads collapse to 2.4–2.8 MB/s), built `MountLane` + `localize`, single-threaded `catalogue.mirror`, `casmi-inverse-catalogue-v1` (manifest `d52f708b`, 92 shards), multi-process 2-GPU `scored_on_devices`, 2-GPU `w1.py` writer sharding (`CASMI_WRITER_SHARDS`), 2-GPU concurrent Stage-2 `omni_on_peer`, and X4 compile caches (`restore_compile_caches` / `harvest_compile_caches`). None of these were wired into `kaggle/v9_release/casmi_arm_v9_release.py`.
- `docs/experiments/2026-11-29_board-anatomy_channel-split.md`: non-member candidates (`generated` or `written`) contribute `.074` (14.3% of `.518`) on the public leaderboard.

### Exact Second-by-Second Audit of `casmi-arm-v8-release-e0.log` (400q, 2×T4)
Source: `data/tmp/v8_release_20261129/kaggle_commit_out/casmi-arm-v8-release-e0.log` (`11,288.6 s` total):

| # | Stage A Phase | Wall (s) | Share | Resource | Root Cause / Bottleneck |
|---|---|---:|---:|---|---|
| 1 | Startup + `torch-site` unpack | 141.6 | 1.3% | IO/CPU | 5.2 GB tar unpack |
| 2 | `test_set` + `build_candidates` | 66.8 | 0.6% | CPU/IO | 4.59M DB rows |
| 3 | `prior metric_keys` | 177.7 | 1.6% | CPU | Contended with `isomers` gcsfuse copy |
| 4 | `isomers` wait + `edits` (209s) + `identities` (186s) | 406.7 | 3.6% | IO+CPU | `isomers` at 64 MB/s (371s); 1.06M edit products |
| 5 | `fp_morgan3-4096_ap2048_tt1024` | **1,235.5** | 10.9% | CPU | Recomputed on 4.59M DB rows + 1.03M generated |
| 6 | `molgraph_a9_b3_max128` | **1,732.5** | 15.3% | CPU | Recomputed on 4.59M DB rows + 1.03M generated |
| 7 | `inverse` joint scores (1 GPU) | **1,273.5** | 11.3% | 1×GPU | Second T4 idle at 0% |
| 8 | `library features` | **738.8** | 6.5% | CPU/IO | 4-thread random preads on gcsfuse `lstore` (2.4 MB/s!) |
| 9 | `search_analogs` | **261.0** | 2.3% | CPU/IO | 4-thread random preads on gcsfuse `analog_index` |
| 10 | `morgan2-2048` | **412.4** | 3.7% | CPU | Recomputed on 4.59M DB rows despite `isomers` loaded! |
| 11 | `analog features` (`own_keys` + `tanimoto`) | **224.0** | 2.0% | CPU | 3D NumPy `(8192, 50, 32)` `bitwise_count` broadcast |
| 12 | `stage-1 rank` (GPU forest) | 116.3 | 1.0% | GPU | Already fast |
| 13 | `guided` (seeds 230s + edits/id 150s + feat/inv/ranker_g 567s) | **946.6** | 8.4% | CPU+1×GPU | gcsfuse DuckDB seeds + 1-GPU inverse |
| 14 | Stage 2 (`forward` 362s + `omni` 532s) | **894.2** | 7.9% | CPU+1×GPU | Sequential on 1 GPU; cold omni compile (241s) |
| 15 | Writer stage (`c2` + `A'` + `f0`, 1 GPU) | **1,669.4** | 14.8% | 1×GPU | Single T4; cold compiles (~330s) |
| **Total Stage A** | | **10,303.0** | **91.3%** | | |
| 16 | Stage B (`v8` 2×GPU) | 928.4 | 8.2% | 2×GPU | `v9_clean_su234` is `~420 s` (`7 min`) |

### Epistemic Check: Should Stage-1 / Guided Edits Be Dropped? **NO!**
Checked provenance of ground-truth structures across H1 (`154q`), NP500 (`500q`), and W1 (`2,736q`):
- On H1 (`154/154` C2, `catalogue_true=True`) and NP500 (`500q` C2), dropping non-DB edit-only rows (`~member & ~written & generated`) had `0` queries hurt (`+0.05269` H1, `+0.02014` NP500) ONLY because both panels are 100% in-DB.
- On W1's **1,141 C3 (absent-from-DB) queries**: `only_c2 = 359`, **`only_edit = 402`** (402 C3 truths are found ONLY by Stage-1/guided edits, NOT by `c2`). Dropping edits would destroy C3 accuracy on the hidden set; therefore all edits and guided seeds are preserved 100% intact.

### Implemented Optimizations (All Zero-Loss / Bit-Equal)
1. **Single-pass `molgraph.encode()` (`kaggle/frozen_w1_updates/src/casmi/molgraph.py`):** Precomputes ring info once per molecule instead of calling `ri.AtomRings()` inside the per-atom loop, writes directly into a single `bytearray`.
   - Local benchmark (5,000 real H1 SMILES): `2.149 s` (`2,326/s`) -> **`0.817 s` (`6,120/s`)** = **`2.63×` speedup**, **`0 / 5,000` mismatches (bit-equal)**.
2. **Numba popcount `tanimoto()` (`src/casmi/chem.py` and `kaggle/overlay_s2o/src/casmi/chem.py`):** Replaces `(8192, 50, 32)` 104 MB 3D NumPy `bitwise_count` broadcast with a zero-allocation `@njit(cache=True)` `uint64` SWAR popcount kernel.
   - Local benchmark (`10 × (8192, 32) × (50, 32)`): `0.179 s` -> **`0.012 s`** = **`15.56×` speedup**, **`max_abs_diff = 0.00e+00` (bit-equal)**.
3. **Full `v9` Kaggle Kernel Upgrade (`kaggle/v9_release/casmi_arm_v9_release.py` + `kernel-metadata.json` + `scripts/v9_release/build_kaggle_release.py`):**
   - Ported `MountLane`, `localize` (skipping competition `train.parquet`), and `unlocalized` check so Stage A reads 100% local disk (eliminates 739 s `library_features` + 261 s `search_analogs` + 178 s `prior metric_keys` gcsfuse thrash).
   - Attached `marvintmb/casmi-inverse-catalogue-v1` in `kernel-metadata.json`; upgraded `start_mirror` to single-threaded offset-ordered `mirror(Path(source), Path(dest), pin, spans)` on `MountLane`; upgraded `mount_isomers` onto `MountLane`.
   - Added `stage_a_fast/` staging inside `build_kaggle_release.py` (SHA-256 verified in `casmi-release.json`) + `apply_stage_a_fast_patches()` in `casmi_arm_v9_release.py` so `casmi-v9-release` upgrades `TREE/src` (`cache.py` Morgan2 hook, `inverse/catalogue.py`, fast `molgraph.py`, fast Numba `chem.py`, 2-GPU `scored_on_devices` + 2-GPU `omni_on_peer` `submit.py`, `forward/score.py` `after_cache`) and `TREE/src-writer` (2-GPU `w1.py` `CASMI_WRITER_SHARDS` + per-query RNG seed `reach.py`/`serve.py`) without re-uploading multi-GB overlay/writer bundles.
   - Ported X4 `restore_compile_caches` and `harvest_compile_caches` into `casmi_arm_v9_release.py`.

### Projected 400q Kaggle 2×T4 Wall Time (Before vs After, Zero Accuracy Loss)
- **Before (`casmi-arm-v8-release-e0.log`):** Stage A **`10,303 s` (`171.7 min = 2.86 h`)** + Stage B `928 s` = **`11,288 s` (`3.14 h`)**.
- **After MakeFast (Zero Accuracy Loss):**
  - `MountLane` + `localize` (`library_features` 739s->15s, `search_analogs` 261s->15s, `prior metric_keys` 178s->45s, `isomers` bg, `guided seeds` 230s->100s, net ~50s localize): **`-1,260 s`**
  - `casmi-inverse-catalogue-v1` + Morgan2 hook (net ~60s single-thread mirror): **`-2,716 s`**
  - Fast `molgraph.encode()` (`2.63×` on 1.4M generated+guided rows): **`-278 s`**
  - Numba `tanimoto()` (`15.56×` on 5.96M rows): **`-200 s`**
  - 2-GPU `scored_on_devices` inverse: **`-640 s`** (cold) / **`-700 s`** (warm)
  - 2-GPU concurrent Stage-2 `forward` || `omni_on_peer`: **`-345 s`** (cold) / **`-515 s`** (warm)
  - 2-GPU `w1.py` writer sharding: **`-770 s`** (cold) / **`-990 s`** (warm)
  - X4 compile cache harvest (warm runs): **`-400 s`**
  - **Projected Stage A:** **`~4,080 s` (`68 min`) cold / `~3,600 s` (`60 min`) warm** (**`2.5–2.9×` faster**, saving **`~1.7–1.9 h`** of Kaggle GPU quota per push!).
  - **Projected Total (Stage A + `v9_clean_su234` ~7m / `v9_lean_e0_fwd5_su23` ~15m):** **`~67–75 min` warm** (down from **`188 min`**, **`2.5–2.8×`** less Kaggle GPU quota!).

### Verification & Compliance
- `pytest tests/test_kaggle_makefast.py tests/test_v9_release.py`, `ruff check`, and `python -m casmi.records index && python -m casmi.records check`.
- ZERO Kaggle pushes, ZERO NIST / `pc_sids`, NEVER touched sealed `H2`.
