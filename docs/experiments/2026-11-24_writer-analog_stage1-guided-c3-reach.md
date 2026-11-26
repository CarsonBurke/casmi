---
date: 2026-11-24
line: writer-analog
arm: stage1-guided-c3-reach
status: completed
result: lossless_s0 (w=0) doubles clean_z de novo reach@25 (.0393->.0786, z_other .0356->.0880, np500 .1720->.1980) and clean_z C3 MRR@25 (.0095->.0167); token-level PMI guidance (w>0) monotonically degrades reach and SMILES validity (53%->23% clean_z, 50%->13% np500) by subtracting chemical grammar prior
topics: writer, generation, c3-absent-truth, likelihood-q, np-chemistry, eval-protocol
---

## 2026-11-24: stage1-guided-c3-reach (writer-analog)

### Question

Before adding analog conditioning (Stage 2), how much novel C3 reach@25/100 and provenance-free C3 MRR@25 (generated structures competing against same-formula DB decoys with the truth strictly excluded from DB by `metric_key`) does:
1. the merged lossless evidence encoder (`lossless_s0`) buy over the matched-budget control (`ctrl_s0`, `c2` architecture) under unguided sampling (`w = 0.0`, `draws = 512`), and
2. autoregressive PMI-guided sampling (`p_w(y | S, F) ∝ p(y | S, F)^(1+w) / p(y | F)^w`, `w in {0.3, 0.6, 1.0}`, exact `GuidedDecodeWorkspace`) buy over unguided `lossless_s0` (`w = 0.0`)?

Prior records consulted (`python -m casmi.records find`):
- `2026-11-23_writer_lossless-evidence-encoder.md`: `lossless_s0` lifted `clean_z` spectral PMI `+0.981 nats` (`z_other +1.722`, `z_np` truth-rival canon `+0.45 nats`), `np500` PMI `+0.520/+0.729 nats`, and `clean_z` bucket RR@25 `+.0417`.
- `docs/one.md` & `runs/aligned/ab/novel-z-a1/holdout_reach/report.json`: SMILES writer `novel-z-a1` (15k steps, `draws = 512`) achieves `z_np` `reach@10 = .049`, `reach@128 = .098` (`clean z reach@25 = .112` on `docs/one.md`), `z_other` `reach@10 = .097`, `reach@128 = .191`.
- `2026-11-21_gen_biosynthetic-edit-arm-on-clean-z-np.md`: biosynthetic 2-edit arm on clean `z_np` reaches `.140` at median 19,571 hypotheses/query.

### Protocol

- **Checkpoints (both 9,000 steps, identical recipe & `holdout_z_np500.parquet`):**
  - `ctrl_s0`: `data/tmp/writer_lossless_20261123/runs/ctrl_s0/best.pt` (`w = 0.0`).
  - `lossless_s0`: `data/tmp/writer_lossless_20261123/runs/lossless_s0/best.pt` (`w in {0.0, 0.3, 0.6, 1.0}`).
- **Panels (strictly held out by `holdout_z_np500.parquet`):**
  - `clean_z`: `novel_z` `z_np` (`n = 204`) + `z_other` (`n = 534`), total `738` queries.
  - `np500`: `n = 500` clean NP-series queries (`data/tmp/verifier_20261122/np500`).
- **Sampling & Scoring (`draws = 512`, `width = 512`, `T = 1.0`):**
  - Pure-GPU decode (`scripts/aligned/stage1_guided_decode.py`, zero CPU RDKit stall) writes compact token/score `.npz` archives.
  - CPU evaluation (`scripts/aligned/stage1_guided_eval.py`, `cpujob --vram 0 --threads 3`) canonicalizes, matches truth via `skeleton_digest` + `metric_key`, computes pure de novo `reach@1/@10/@25/@100/@512` and generated-only MRR@25 (ranked by `score_cond` and `score_pmi`), and spells top-64 distinct `metric_key` generated candidates per query.
  - Canonical rescore (~15 s GPU) scores those generated structures with `ListReader(prior=True)` on **identical canonical footing** with `eval/{ctrl_s0,lossless_s0}/{clean_z,np500_db}.parquet` DB decoys (truth `metric_key` strictly excluded from DB -> true C3 provenance-free MRR@25).

### Pre-Registered Predictions and Probabilities

Before any Stage 1 GPU run:
- **`lossless_s0 (w=0)` vs `ctrl_s0 (w=0)` (`clean_z` all `reach@25` / `reach@100`):** predicted `+0.020 to +0.050` on `z_other` (following `+1.72 nats` PMI) and `+0.005 to +0.025` on `z_np` (`P(> 0 on clean_z all) = 0.85`).
- **`lossless_s0` PMI guidance (`w = 0.3–0.6` vs `w = 0.0`):**
  - Moderate PMI guidance (`w = 0.3` or `0.6`) boosts `reach@25` by `+0.015 to +0.045` on `clean_z` and `np500` by steering draws away from high-prior wrong scaffolds toward spectrum-consistent ions (`P(best w > w=0 by >= +0.015 on clean_z reach@25) = 0.65`, `P(best w > w=0 on np500 reach@25) = 0.65`).
  - Heavy guidance (`w = 1.0`) risks valid-SMILES drop / mode collapse (over-weighting noisy prior tail), so `w = 0.3` or `0.6` beats `w = 1.0` (`P(max(w=0.3, w=0.6) > w=1.0) = 0.70`).
- **Provenance-free C3 MRR@25 (generated + DB decoys, truth excluded from DB):** `lossless_s0` best `w` beats `ctrl_s0 (w=0)` by `+0.015 to +0.040` on `clean_z` and `+0.010 to +0.030` on `np500` (`P(> 0) = 0.80`), while still leaving a huge C3 gap on `z_np` (`reach@25` still `< 0.20` without analog conditioning — motivating Stage 2 `writer-analog`).

### Compute, Memory, and Analytic Minimum Estimates

- **GPU decoding (`snap_submit.py`, priority 2, `width = 512`, `draws = 512`, pure GPU, zero RDKit workers):**
  - `1,238` queries (`738 clean_z + 500 np500`) per arm; `novel-z-a1` decoded `1,424` queries in `287 s` (`0.20 s/q`) even with CPU RDKit stalls.
  - Pure-GPU analytic minimum: `ctrl_s0 (w=0)` ~`220 s` (~3.7 min); `lossless_s0` dual-cache ~`260 s` (~4.3 min) per `w` -> Job 1 (`ctrl_s0 w=0`, `--time-limit 10m`, `--memory-max 4G --vram 5`), Job 2 (`lossless_s0 w=0.0,0.3,0.6,1.0`, ~18 min, `--time-limit 26m`, `--memory-max 5G --vram 6`).
  - Target `gpulog busy`: **>= 80%** (zero CPU stall inside GPU lease).
- **CPU canonicalization & `metric_key` matching (`cpujob --mem 6G --threads 3 --vram 0`):** ~2–4 min wall across 5 archives (`~3.17M` raw draws, ~1.2M unique spellings).
- **GPU canonical rescore (`snap_submit.py`, `--memory-max 5G --vram 6`, `--time-limit 10m`):** ~30–60 s total across all 5 archives.

### 2026-11-24 Results (`stage1_full.json`)

Full evidence file: `data/tmp/writer_analog_20261124/stage1/stage1_full.json`. All 10 `(arm, panel, w)` archives decoded with `draws = 512`, `T = 1.0`, canonically rescored on identical footing with same-formula DB decoys (`truth metric_key` strictly excluded from DB).

| Arm / Guidance | `clean_z all` (n=738) r@25 / r@100 / C3 MRR@25 | `z_np` (n=204) r@25 / r@100 / C3 MRR@25 | `z_other` (n=534) r@25 / r@100 / C3 MRR@25 | `np500` (n=500) r@25 / r@100 / C3 MRR@25 | Valid SMILES (`z` / `np500`) |
|---|---|---|---|---|---|
| `ctrl_s0` (`w=0.0`) | `.0393 / .0610 / .0095 [.0051,.0150]` | `.0490 / .0490 / .0081 [.0020,.0169]` | `.0356 / .0655 / .0101 [.0046,.0171]` | `.1720 / .1980 / .0860 [.0647,.1092]` | `52.0% / 49.2%` |
| **`lossless_s0` (`w=0.0`)** | **`.0786 / .1057 / .0167 [.0110,.0234]`** | **`.0539 / .0588 / .0087 [.0030,.0167]`** | **`.0880 / .1236 / .0197 [.0119,.0284]`** | **`.1980 / .2260 / .0815 [.0627,.1013]`** | **`53.0% / 49.6%`** |
| `lossless_s0` (`w=0.3`) | `.0623 / .0921 / .0160 [.0103,.0225]` | `.0392 / .0490 / .0073 [.0018,.0148]` | `.0712 / .1086 / .0193 [.0118,.0277]` | `.1340 / .1520 / .0682 [.0502,.0872]` | `44.8% / 38.1%` |
| `lossless_s0` (`w=0.6`) | `.0542 / .0840 / .0183 [.0115,.0259]` | `.0147 / .0196 / .0057 [.0000,.0139]` | `.0693 / .1086 / .0231 [.0142,.0328]` | `.0700 / .0860 / .0415 [.0265,.0567]` | `35.2% / 25.5%` |
| `lossless_s0` (`w=1.0`) | `.0352 / .0556 / .0155 [.0089,.0231]` | `.0000 / .0000 / .0000 [.0000,.0000]` | `.0487 / .0768 / .0214 [.0125,.0318]` | `.0400 / .0460 / .0182 [.0085,.0285]` | `23.1% / 12.6%` |

**Findings & Mechanism:**
1. **Lossless evidence alone doubles pure de novo C3 reach@25 on `clean_z`** (`.0393 -> .0786`, `2.00x`; `z_other`: `.0356 -> .0880`, `2.47x`; `np500`: `.1720 -> .1980`, `r@512: .2060 -> .2420`) and nearly doubles `clean_z` provenance-free C3 MRR@25 (`.0095 -> .0167`), confirming pre-registered prediction #1.
2. **Token-level PMI guidance (`w > 0`) is cleanly falsified (`w=0.0` wins on every panel for reach):** subtracting `w * log p(y_t | y_{<t}, F)` at each autoregressive SMILES token subtracts the **chemical syntax, valency, and ring-closure grammar prior** carried by `p(y|F)`, collapsing valid SMILES share from `53.0% -> 23.1%` (`clean_z`), `48.2% -> 10.2%` (`z_np`), and `49.6% -> 12.6%` (`np500`). Similarly, ranking a de novo + DB candidate pool by raw `writer_pmi` drops `np500` C3 MRR@25 from `.0815` (`writer_canon`) to `.0092`, because rare low-prior de novo decoys exploit `-log p(y|F)`. Stage 2 C3 decoding therefore uses unguided `w = 0.0` (`use_prior=False`, 2x faster single-cache) and `writer_canon` ranking.
3. **Motivation for Stage 2 confirmed:** even with lossless evidence, unconditioned `z_np` de novo `reach@25` is only `.0539` (`.0087` C3 MRR@25), leaving massive headroom for analog conditioning.

**Hardware & `gpulog busy` (measured from `main`):**
- Initial `q_batch=1` jobs (`24808` `ctrl_s0 clean_z`: `39.3%` busy over `696 s` under 3-way GPU sharing; `24809` `lossless_s0 clean_z w=0`: `34.3%` over `596 s`, cancelled after saving `clean_z_w0p00.npz`).
- Upgraded `q_batch=2` + `use_prior=False` on `w=0` (`GuidedDecodeWorkspace`, 3.2–5.0x speedup): `24822` (`ctrl_s0 np500`: `206 s`, `6.1 GiB` VRAM, `55.1%` busy sharing), `24831` + `24832` (`lossless_s0` concurrent: `9.8–9.9 GiB` VRAM, `48.2% + 52.9% = 101%` combined busy), `24872` (`np500 w=1.0`: `435 s`, `9.8 GiB` VRAM, `58.0%` busy sharing).
- Canonical rescore: `24892` (`ctrl_s0`: `42 s`, `2.7 GiB` VRAM, `13.6%` busy), `24893` (`lossless_s0`: `98 s`, `3.3 GiB` VRAM, `28.6%` busy).
- CPU eval (`cpujob` `24885` after switching to `skeleton_digest`-gated `metric_key` + `write_candidates`): `355 s` wall across all 10 archives, `2.07 GB` peak anon (6 GB cap); final `--with-canon` merge: `12.4 s`, `1.42 GB` anon.
