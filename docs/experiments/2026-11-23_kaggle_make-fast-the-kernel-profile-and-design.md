---
date: 2026-11-23
line: kaggle
arm: make-fast-the-kernel-profile-and-design
status: running
result: profile measured on v7's T4 log (14,080 s; CPU featurisation 45%, CPU LightGBM 12%, GPU 25%); design registered at 1.4 T4-h [1.0, 2.0]; nothing implemented yet beyond step 2 (GPU forest, parity passed)
topics: kaggle-serving, speed, release, compute-infra
parent: 2026-11-22: kaggle, the e-m1:mk@300 release on the lean path (docs/experiments/2026-11-22_kaggle_the-e-m1-mk-300-release-on-the-lean-path-and-its.md)
---
### 2026-11-23 · make-fast: the 3.9 T4-h kernel, its profile and the fastest design · registered before any change

The lead's make-fast phase (`data/tmp/lead/makefast/TARGETS.md`) targets two things:
- this kernel: both T4s, no recompute, compile artefacts shipped in the dataset;
- X4: one AOT compile/load module, and a triage of the gpufast branch.

omnirow owns omni serving on `omni-serve-fast`. The kernel consumes it and doesn't duplicate it.

## Profile (M): v7 on Kaggle's T4 x2, 4 vCPU, 400 queries

The source is `data/tmp/kaggle_20261122/v7_out/casmi-w1-writer.log`. Every line carries the kernel's wall clock.
A progress bar's line is stamped when the bar closes, so a bar's stage is the gap to the previous line. The total
is 14,080 s.

| stage | s | share | resource | what it is |
|---|---|---|---|---|
| startup, torch wheel install | 225 | 1.6% | IO/CPU | 29 wheels pip-installed each run |
| test set, candidates | 101 | 0.7% | CPU | `build_candidates`: 4,588,463 DB/library rows |
| generation (seeds, edits, identities) | 430 | 3.1% | CPU (RDKit) | 1,064,210 products, 962,793 unique |
| **fp_morgan3-4096_ap2048_tt1024** | **1,457** | 10.3% | CPU | 5.60M pool rows, ~3,850 rows/s |
| **molgraph_a9_b3_max128** | **1,956** | 13.9% | CPU | the same rows, ~2,860 rows/s |
| inverse joint scores | 1,169 | 8.3% | GPU | 694 batches; the first, with compile, 66 s |
| library features | 762 | 5.4% | CPU | |
| analog features | 1,018 | 7.2% | CPU | morgan2-2048 of the pool is 761 of it |
| **stage-1 LightGBM** | **802** | 5.7% | CPU | 5.60M rows, model files set to 16 threads on 4 CPUs |
| **guided seeds** | **1,735** | 12.3% | CPU | morgan2 over about 33M window structures |
| guided products, identities | 168 | 1.2% | CPU | 412,700 products |
| guided pool: featurise + inverse | 350 | 2.5% | CPU+GPU | 366,067 new rows |
| guided library + analog | 86 | 0.6% | CPU | |
| **ranker_g LightGBM** | **940** | 6.7% | CPU | the whole 5.96M-row pool, ranked again |
| stage 2: forward (molstore 180) + readout | 420 | 3.0% | CPU+GPU | 200k shortlist rows |
| stage 2: omni | 480 | 3.4% | CPU+GPU | setup 55, graphs 225 (mostly compile, per omnirow), read 76 |
| writer stage, with metric keys | 1,758 | 12.5% | GPU | compile: first batches 70, 74, 96, 95 s; write 488 s |
| T4 qualification | 140 | 1.0% | GPU | fails at once on the two-GPU check; a working one would take longer |

By resource:
- CPU molecule featurisation, about 6,300 s (45%): fp, molgraph, morgan2 ×2, molstore, identities.
- CPU LightGBM, 1,742 s (12%).
- GPU, about 3,500 s (25%), of which compile is about 450 s.
- One T4 is used, and that one sits idle about 75% of the time. The second T4 does nothing.

The run is bound by CPU featurisation. 4 vCPUs is the hard ceiling, and featurisation already scales 3.6× on 4
workers (measured 2026-11-22). The way out is to stop recomputing catalogue molecules, not to parallelise further.

## Ceiling

Almost every featurised row is a catalogue structure:
- 82% of the pool rows (4.59M of 5.60M);
- every guided-seed window structure.

Their records depend only on the structure and the featuriser's code, not on the query. Computed once offline,
they become a read on Kaggle. The irreducible runtime work is then:
- featurising the ~1.4M generated and guided products;
- the GPU forwards: inverse, forward, omni, writer;
- generation itself;
- the GBDT walks;
- IO.

## Design, with each step's predicted saving (s, on v7's 14,080)

1. **Catalogue records offline** (`scripts/pipefast/build_inverse_catalogue.py`, whose reader is already in the
   frozen tree's `inverse/catalogue.py` and wired into the kernel by `inverse_catalogue_env`).
   - What it holds: fp_morgan3 and molgraph for all 91,048,415 catalogue structures, built *on the frozen W1 tree*
     (its cache.py and molgraph.py, not main's).
   - Extend the same layout to morgan2-2048. That serves analog features, library features and the guided seeds.
   - Size: 75–125 GB expanded (census 2026-11-20). The catalogue is mass-ordered, so each query's 10 ppm window is a
     contiguous read.
   - Saves fp+molgraph about 2,650 of 3,413 (the generated 18% remain), morgan2 (analog) about 600, guided seeds
     about 1,300, library about 400. **About 4,950.**
   - Gate: catalogue records byte-equal to runtime-featurised records on a 20k sample, and rank parity on the e2e.
2. **GPU forest + `num_threads` = affinity** (step 2, staged as `casmi-overlay-s2o-nbl-mk-em1-fast`).
   - The in-run forest parity is bit-equal. Its e2e differs from v7's only within v7's own run-to-run noise
     (control 23176: v7 against itself is 10/16 identical with 16/16 top-1; fast against v7 is 9/16 with 16/16).
   - **About 1,650.**
3. **Both T4s.**
   - Inverse joint scoring of the pool, sharded across two GPU processes: about 580.
   - The writer's buckets on two GPUs: about 600 of the 1,270 non-compile seconds.
   - stage 2's forward and omni on separate GPUs concurrently: about 300.
   - **About 1,450.**
4. **Compile artefacts shipped (X4).** One AOT compile/load module, with SM75 artefacts built on a T4 and shipped in
   the dataset, keyed by torch version and shape class. omnirow's fixed omni size classes make them hit.
   - Removes the inverse first batch (66 s), the writer's four compiles (about 330 s) and omni's (about 150).
   - **About 500.**
5. **torch as an unpacked site-packages dataset**, on PYTHONPATH with no pip: **about 190.**
6. **T4 qualification out of the release kernel** (its own kernel, run when serving code changes): **about 140**.
   A working qualification would add minutes to every board read.

Prediction: 14,080 → about 5,200 s, **1.4 T4-h [1.0, 2.0]**. That is 2.7×, so about 5 board reads a week in place of 2.
- Steps 1 and 3 carry most of the uncertainty: Kaggle's mount read rate on about 4 GB of windows, and whether the
  4 vCPUs feed two GPUs.
- Order, by seconds saved per hour of work: 2 (ready), 5 and 6 (small), 1 (largest; the build is CPU-hours, then a
  60–100 GB upload), 3, 4.
- Every step is gated by rank parity and the receipt guard. Its e2e must agree with v7's within v7's own
  run-to-run noise.

### 2026-11-23 · now the line's top priority; steps 2 and 6 into the next push, step 1 to maint · registered before the e2e

- **Priority (lead casmi-ce):** the user finds 4–5 h per board read unacceptable. Owners, working in parallel:
  - kaggle: steps 2, 5 and 6 now, then step 3;
  - maint: step 1, the catalogue records on the frozen W1 tree (brief:
    `data/tmp/handoff_20261123/maint-step1.md`);
  - omni-scale: step 4, after its W1 read.
- **Step 6 (412ed98d):** the release kernel no longer attaches `casmi-t4-qualification`. `qualify` returns when its
  manifest is absent, and a probe kernel can still attach it. Its defaults are now the safe writer and overlay, and
  `local_e2e.sh`'s defaults now match the release kernel's (they had lacked `casmi-torch`).
- **Step 2 on the safe code:** `casmi-overlay-s2o-nbl-mk-em1-fast-safe` = the fast overlay with the safe submit.py
  (`derive_bundle.py`). The fast overlay's submit.py is v7's byte for byte, and the derived one equals safe v7's.
  Beyond that, fast differs from v7 in `forest.py`, `rank.py`, `inverse/data.py` and `inverse/fingerprint.py` only.
- **e2e 23727** on fast-safe, the safe writer and torch; no qualification. Predictions:
  - passes, with rank parity bit-equal (the in-run forest check) and no fallback: p = .9;
  - against safe v7's receipt run (23642), identical answers 8–13 of 16 and top-1 16/16 (v7's own noise: 10/16);
  - local wall 1,065 s → 800–950 s. Locally the CPU LightGBM share is smaller than on the T4 host's 4 vCPUs, so
    the local saving understates Kaggle's ~1,650 s.
- **On Kaggle** (steps 2 + 6, when pushed): 14,080 → 12,100–12,600 s on the commit run. A scoring rerun never ran
  the qualification, so it saves step 2 only.
