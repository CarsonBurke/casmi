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

### 2026-11-23 · step 5 committed; the writer never raises on the recompile limit; one e2e pair for the next push · registered before the runs

- **Step 5 (3e2c5117).** The torch runtime is staged as one tar of an installed site directory, with bytecode
  compiled for the image's 3.12 (`build_assets.py --runtime casmi-torch-site`, staging job 23745). The kernel
  streams the tar through tar and sha256 in one read and puts the site first on every interpreter's path by a `.pth`.
  Bench (data/tmp/makefast5/bench.log): pip install of the 29 wheels 68 s locally (223 s on Kaggle), the tar unpack
  6.9 s, import 3.2 s. The tar is 5.2 GB against 2.9 GB of wheels: the upload is larger, and Kaggle reads 2.3 GB
  more from its mount. Prediction on Kaggle: −190 s [−150, −215].
- **The writer's recompile limit, finished.** The lead asked for fixed owner shape classes and no raise on the
  limit. The 2026-11-24 diagnosis in the release record holds on the frozen source (71db2af0):
  - `_pack` writes every spelling into one of `BUCKETS`' three fixed buffers (rows × length constant, `owner` of
    length rows), and a spelling past MAX_LEN is left unscored. So the compiled `Scorer` meets three shapes whatever
    the lists. New test: 168 distinct spelling lengths over 20 queries and two formulas reach exactly 3 shapes, and
    every readable spelling is packed.
  - The ninth specialisation came from several reader instances against Dynamo's per-code-object limit, fixed by
    the summed limit and one reader per (writer, prior) (5adaff67, 23613).
  - What remained: the patch still set `fail_on_recompile_limit_hit = True`, so an undeclared specialisation would
    still raise. The writer's fallback would then serve stage 2's ranking without the writer's gain.
  - The patch no longer sets it. Past the summed limit a new shape runs eager under Dynamo's logged warning.
    `Scorer`, `TokenScorer` and `Turn` compile without fullgraph, which raises regardless. f0 is AOT-compiled on a
    fixed wire.
  - New test: 12 distinct shapes against one declaration of 3. 71db2af0 raises at the ninth. The patched tree
    compiles 8 and runs the last 4 eager, every output equal to eager.
- **Bundle.** `casmi-writer-c2-slotfill-safe-nr` is derived from the uploaded `casmi-writer-c2-slotfill-safe`; only
  `src/casmi/cuda_graph.py` changes, byte-equal to 71db2af0 plus the patch. It is not uploaded. `derive_bundle.py`
  now makes its staging copy writable: a source mounted by a running e2e is read-only, and the derive failed on it.
- **One e2e pair for the next push** replaces 23727 (fast-safe on the old writer and the wheel runtime). Its
  candidate is steps 2 + 5 + 6 plus the no-raise writer: fast-safe overlay, assets, `-safe-nr` writer,
  `casmi-torch-site`, no qualification. If the pair passes, 23727 would only have repeated part of it.
  - **Base e2e (16), after 23745:**
    - passes with no fallback and the in-run forest parity bit-equal: p = .85 (the site runtime's first run end to
      end);
    - against 23642: identical answers 8–13/16, top 1 16/16 (v7's own noise 10/16);
    - wall 1,065 → 740–900 s (forest about −150, unpack about −60);
    - anon peak 7.5–9.0 GiB (23642: 8.2);
    - no "hit config.recompile_limit" in the log: p = .95.
  - **Risky cut (24, hidden-like adducts, strict commit run), after the base:**
    - 24/24, no fallback: p = .85;
    - wall 1,448 → 1,200–1,400 s;
    - anon 8.0–9.5 GiB (23613: 8.9);
    - no limit warning: p = .9.
  - **Analytic minimum.** Both runs are bound by CPU featurisation at 4 pinned CPUs. The GPU work is about 400 s of
    writer reads plus about 300 s of cold compiles on the risky cut. That gap closes only with step 1 (catalogue
    records) and X4 (shipped compile artefacts), not in this pair.
- **On Kaggle** (steps 2 + 5 + 6, if pushed): 14,080 → 11,900–12,400 s on the commit run.
- **Red-team of the no-raise patch** (an independent subagent, on the code):
  - No defect found. On torch 2.14, with the flag off and no fullgraph, a limit hit runs `RUN_ONLY`: cached graphs
    still serve, and a new shape runs eager. Nothing else in the process sets the flag or `error_on_graph_break`.
  - Served sites:
    - `Scorer`: three readers (c2 without and with prior, A′) × three buckets = 9 against a summed limit of 9. A
      tenth would now run eager.
    - F0's `fserve` read: plain compile, four fixed buckets.
    - The decoder's `encode` and `fast_decode`: fullgraph, one or two fixed shapes each.
  - An eager frame under CUDA-graph capture would run, by its reading: no host syncs in the writer's
    encode/read/decode. Not run on a device.
  - `_READERS` keeps c2's graphs alive into A′ and F0. Measured peak allocated: 2.2 GiB locally, 2.3 GiB on v7's
    T4. Not a risk on a 15 GiB card.
  - The fix only serves once the push names `casmi-writer-c2-slotfill-safe-nr` (`push_arm.sh --writer`).

### 2026-11-23 · step 3, the writer: one process per GPU, each query's decode seeded by its qid (e6a1bded) · registered before its parity run

- **Profile (v7's T4 writer report).** The writer stage is 1,645 s, mostly GPU:
  - decode 488 s (1.2 GPU-s a query);
  - c2's prior read 167 GPU-s, A′'s read 110;
  - f0 400 s, of which first-call compiles 96 + 95;
  - CPU: spelling pools about 100 CPU-s each and the distinct keying 143 s.
  - Per-query work throughout: the fusions are within (qid, formula), the slot fill within qid.
- **Design.**
  - `w1.py` splits the queries into parts of about equal cost (rows + 2,000 a query for its decode). It runs
    `casmi.aligned.serve` on each part at once, on its own device, with the workers split, and merges answers,
    written structures and reports.
  - Any part that fails fails the stage, and the stage falls back as before. `CASMI_WRITER_SHARDS` overrides the
    count (default: the visible GPUs, so 1 locally and 2 on T4×2).
  - The frozen `Decoder` seeded one stream for the run, so a query's samples followed from every query before it
    (its early stop makes the offsets data-dependent). `71db2af0-query-seed.patch` seeds each query's stream by its
    qid on the graph-registered generator. A split then changes no sample.
  - This changes the served samples against v7's: the same distribution, another draw.
- **Bundle:** `casmi-writer-c2-slotfill-parts` (safe-nr plus the split `w1.py` and the seed patch), staged, not
  uploaded.
- **Parity run** (writer stage alone on 23642's ranking, `data/tmp/kaggle_makefast3/writer_parts.py`): one process,
  then two parts on the one local GPU, and one process again only if those two differ.
  - Predictions, parts against whole: written structures identical p = .75; top 25 identical 16/16 p = .8; top 1
    16/16 p = .95; max |score difference| exactly 0 p = .5 (the reads pack different rows together).
  - Wall: about 330 s each (23642's writer stage: 331 s). Both parts share one GPU here, so this is not the T4×2
    timing. Host peak under 9 GiB.
- **On Kaggle:** the writer stage 1,645 → 1,050–1,250 s (two concurrent cold compiles share 4 vCPUs). The e2e for a
  push of this writer comes after this parity.

### 2026-11-23 · the stress chain retargeted to the next candidate (lead: approved) · registered before the run

- Cancelled 23643–23645: ood and faults, big writer-only, and big150, all on the old safe bundles at priority 3.
- **23770** (priority 2, after 23762 succeeds) runs `stress_e2e.sh` on the next candidate (fast-safe overlay,
  `-safe-nr` writer, `casmi-torch-site`). It keeps only what the base e2e and the risky cut leave open:
  - `ood`: 99 molecules, the ten adducts, no optional columns. It is the only run of those inputs, and it is a
    third size point (16, 24, 99) for peak RAM.
  - `fault:stage2` and `fault:kill-writer`: the only runs of the fallback chain, raised and SIGKILLed.
- **Dropped:**
  - `fault:guided`: the same fall-back mechanism as stage2's.
  - big writer-only: the writer's crash class is closed by fixed buckets and no raise. Its size is the hidden
    set's, which v7 and v8 ran on the T4.
  - big150: ood's 99 gives the RAM-size fit's third point.
- **Predictions:**
  - ood passes with no fallback: p = .8.
  - Both faults exit 0 with every row answered and the marker dropping the raising stage's share: p = .85.
  - ood anon peak 9–12 GiB (16: 8.2, 24: 8.9). Cap 14G.
  - Wall 60–90 min in all.

### 2026-11-23 · stress chain cut to ood's edge cases (23787, replaces 23770) · registered before the run

- **Why:** under the lead's 30-minute rule, 23770 would have run for about an hour: ood's 99 molecules, then two
  fault runs.
  - ood's 99 molecules alone would take 2,500–4,000 s, scaling from 16 molecules (860–1,070 s) and the risky cut's 24
    (1,448 s).
  - The fault runs check the kernel's fallbacks. Their unit tests cover these (test_kaggle_overlay_s2o, the fault
    parametrisations), and the fallback code is unchanged since safe v7.
- **The cut:** `data/tmp/kaggle_stress/ood-cases`, 37 molecules and 80 spectra, with 38 sample rows.
  - It holds every injected case of `cases.json` and one molecule of each of the three adducts unseen in the
    visible set.
  - It is a commit run without a receipt (`NO_RECEIPT=1`), and any fallback fails it. It is not the pinned ood set,
    so it writes no stress receipt.
- **Bundle and job:** the next candidate (fast-safe, safe-nr, torch-site); MEM 12G, time limit 40 min.
- **Predictions:**
  - passes with no fallback: p = .75;
  - 1,200–1,900 s;
  - anon peak 8–9.5 GiB.
  - A fallback, if one comes, is most likely on a null or huge precursor mass, or an out-of-vocabulary adduct, at
    stage 2 or the writer.

### 2026-11-23 · step 3 inverse across both T4s, step 1 part A (guided seeds' catalogue), part B wiring; the combined candidate's e2e trio · registered before the runs

- **Inverse across both T4s (57f65a48).**
  - What it does: `casmi.submit.scored_on_devices` splits stage 1's pool, and the guided rows, into runs of whole
    queries of about equal cost: candidates × (1 + the query's spectra). One thread per GPU runs its own copy of
    the model, with half the loader workers.
  - The molecule caches are filled first in the caller's thread, so the threads only read them (`rows()` appends
    under a lock).
  - Fallbacks: a failed split is rescored unsplit on cuda:0. Pools under 65,536 rows, or a single GPU, take the old
    path.
  - Each device compiles once. Dynamo's cache entries per code object come to five at most: pool ×2, guided ×2,
    peaks ×1.
  - Expected: v7's 694 blocks, about 1,170 s and GPU-bound, run in about 600 s. That saves about 500 s, less the
    second compile (about 50 s).
  - Bundle: `casmi-overlay-s2o-nbl-mk-em1-fast-split`, derived from fast-safe; only `src/casmi/submit.py` and the
    header differ.
  - Unit-tested: parts in order, a failure falls back, small pools and one GPU stay unsplit.
  - Locally `CASMI_INVERSE_DEVICES=2` forces two parts onto the one GPU, which exercises the threads.
- **Part A (f3c71937).**
  - Staging: `build_assets.py --isomers casmi-isomers-morgan2` stages maint's store, bound to the assets' database
    a5ae36bc. The digests equal maint's manifest.
  - The kernel copies the 23.6 GB to `tree/data/e2s/isomers` in one sequential stream, hashed as it is read, in a
    thread started after the inverse catalogue's mirror ends.
  - It drops the page cache behind the copy. It logs LOADED, IGNORED (database hash differs: maint's flag 2) or
    FAILED, and never raises.
- **Part B wiring (ea8c3f05 merges maint c09b1c16).**
  - When the overlay pins an inverse catalogue, the kernel mirrors the test's spans at 20 ppm of each molecule's
    median neutral mass. The spans come from the database's mono, by row group, and `catalogue.mirror` reads them
    on 8 threads.
  - This runs in a subprocess under the tree's source, from the start of the pipeline's try block.
  - The pipeline's env names the mirror only once the mirror has returned; w1.py waits for it.
  - A failed mirror leaves no catalogue: the records are computed. No served overlay pins a catalogue yet, so this
    is unit-tested only, until maint's dataset exists.
- **Flag 3 (first() alignment), 23784, queued.**
  - On the e2e cut's guided windows (20 ppm), at 4 and 16 DuckDB threads, it compares the SMILES at
    first(file_row_number) with first(smiles), and counts the Morgan bits that differ.
  - Prediction: 0 bits differ, p = .8. Both aggregates fold the same rows in the same order per group.
- **Replaced 23761, 23762 and 23787.** They were queued and not started, and `local_e2e.sh` runs the worktree's
  kernel at start, so they would have run the new kernel without the catalogue. The new runs pin a kernel snapshot.
  - **Bundle:**
    - kernel f3c71937+;
    - overlay fast-split;
    - assets;
    - writer safe-nr;
    - torch-site;
    - casmi-isomers-morgan2.
  - **Base e2e (DUMP=1, `CASMI_INVERSE_DEVICES=2`):**
    - passes p = .8;
    - isomers LOADED before the guided stage p = .9;
    - no "split failed" p = .85;
    - rank parity of the stage-2 dump p = .95;
    - identical answers against v7safe2-base 8–13/16 (its noise), top-1 15–16/16;
    - 780–1,000 s; anon peak 8–9.5 GiB.
  - **Risky cut (forced split):** 24/24 with no fallback p = .85; 1,250–1,500 s.
  - **ood edge cases (natural, unsplit):** as registered for 23787.
- **Jobs:**
  - base 23818, then risky 23819, then ood-cases 23820. Each starts only after the one before succeeds.
  - Kernel snapshot: `data/tmp/kaggle_makefast3/kernels/casmi_w1_writer-ceac9717.py`.
  - Worker pools: Kaggle's 4 workers throughout. The forced split runs two loaders of 2 workers each. The isomers
    copy is one thread.
- **Flag 3 (first() alignment): read (23811). It does not arise on this cut.**
  - Window structures: 2,073,829 on the e2e cut's guided windows at 20 ppm.
  - Groups of more than one SMILES: 0. Every (qid, edit, ik14) group holds one SMILES there.
  - SMILES at db_row ≠ first(smiles): 0 at 4 and at 16 DuckDB threads. Bits differ: 0.
  - Runtime: 11 s. It ran in a 4-CPU grant; the 16-thread pass predates the 4-worker rule.
  - It cannot arise unless a database ik14 has several SMILES within one mass window. None do on this cut. The
    hidden set reads the same database, so the exposure there is the same kind: groups of distinct SMILES. Their
    count on the hidden windows is unmeasured.

### 2026-11-23 · X4 as harvested compile caches (e1996f54) · registered before its runs

- **Design: one module, no served-code change.**
  - A commit run tars its compile caches into the output (`compile-cache/`) after its submission is written:
    - Inductor's default directory;
    - Triton's cache;
    - the frozen F0 trees' private Inductor caches under `TREE/data/cache/torchinductor_*`.
  - `build_assets.py --compile-cache` stages the harvest as a dataset.
  - A later run unpacks it into the same roots before any stage, and only under the same runtime: torch version
    and git sha, CUDA, triton, python tag, machine, and GPU names and capabilities.
  - Keys hash what is compiled, so an entry that does not apply is only a miss. Nothing raises.
  - The launcher sets no cache directory. `casmi.one.fread.frozen_cache_dir` and its `package_root` choice therefore
    see what they saw in v7.
- **Alternatives set aside:**
  - Per-site AOT (`aot_compile` and `save_compiled_function` for the inverse, the writer and omni) would also skip
    Dynamo, but it changes three served trees, each needing its own parity.
  - Setting `TORCHINDUCTOR_CACHE_DIR` would turn off omni's frozen-cache path.
  - The writer-only mega-cache archive (`compile_cache.py`) covers one stage, and its 2026-11-20 qualification never
    hit the serving keys.
- **No extra T4 run.** The harvest comes from the release's own commit run, and the push after it attaches it.
  - Local size: 0.45 GB of Inductor cache and 0.32 GB of Triton cache on the 16-molecule e2e (nopopsafe-base).
- **Review.** A red-team found one high-severity bug: `.tar` names, which Kaggle expands on upload. They are now
  `.bin`, and build_assets refuses archive extensions. Also fixed: a `find` that could raise when two manifests are
  attached, skipping a nested root, a merge that no longer follows symlinks, and a disk guard. 157 tests passed.
- **Predictions:**
  - **On Kaggle, the run after a harvest:** compile seconds 550 → 80–170. Dynamo tracing and cudagraph capture
    remain. That takes about 400 s [300, 470] off the wall.
    - The hidden set's data-dependent shapes outside the commit run's classes miss, and that is the main
      uncertainty.
  - **Restore:** under 15 s for about 1 GB.
  - **Harvest:** under 20 s.
- **The local check rides on the B+C e2e.**
  - Run 1, the B+C e2e itself, harvests.
  - Run 2 runs at the same path, cold, with the harvest attached:
    - LOADED p = .95;
    - no new FX graph entries in `$D/inductor/fxgraph` p = .7;
    - compile seconds on the inverse, writer and omni first calls down 60–85%;
    - rank parity against run 1 within v7's noise p = .9.
      - A hit reuses run 1's autotuned configurations, so bit-equality with a cold run is not expected.
  - Locally `local_e2e.sh` sets `TORCHINDUCTOR_CACHE_DIR`, so the tree roots are not exercised there. Only Kaggle
    runs them.

### 2026-11-23 · the threaded split fails in Inductor; the candidate goes without it (fast-safe + isomers)

- **The split failed in base e2e 23818** (fast-split, `CASMI_INVERSE_DEVICES=2`, both parts on the one local GPU):
  - Part 1 scored its 14 batches.
  - Part 0 failed on its first batch with `AssertionError('load_kernel() must be called before run()')` from
    Inductor's static Triton launcher (`torch/_inductor/runtime/static_triton_launcher.py:396`).
  - The fallback rescored unsplit, as designed, so the run went on. The registered "no split failed" (p = .85)
    missed.
- **Reading.** Two threads in one process run one compiled function. A Triton kernel object is shared between them,
  and one thread launched it before the other's lazy `load_kernel` had bound it.
- **Two T4s are worse, and the local GPU cannot show it.**
  - Kernels are shared by source across the per-device output modules.
  - A kernel is device-agnostic only when its compile metadata names no device (`triton_heuristics.py:3051`).
  - So on two devices a kernel loaded for cuda:0 may be launched on cuda:1.
  - Possible outcomes:
    - the same assertion, then the fallback, costing a lost first batch;
    - a sticky CUDA error, after which the unsplit fallback on cuda:0 fails too, and stage 1 falls back to the
      prior's level.
  - The host has one GPU. Only a Kaggle T4×2 run could show which.
- **Decision.**
  - The split overlay is not pushed. The candidate is the fast-safe overlay with the isomers store, and the kernel
    metadata now names it.
  - 23819 and 23820 (fast-split) are cancelled. Re-queued on fast-safe + isomers, same kernel snapshot ceac9717:
    - base 23903 (DUMP=1, with rank parity);
    - risky 23904;
    - ood-cases 23905.
  - Predictions are as registered for 23818, 23819 and 23820, without the split's:
    - base passes p = .85; isomers LOADED before guided p = .9; rank parity p = .95;
    - base 750–950 s;
    - risky 24/24 with no fallback p = .9, 1,250–1,500 s.
  - 23818's own isomers path held: LOADED at 106 s, 23.6 GB in 82 s (287 MB/s locally), before the guided stage
    at 242 s. The guided seeds read 1,326,898 window structures in 4 s.
- **The split, redone without threads.** One process per device, each pinned by
  `CUDA_VISIBLE_DEVICES` to its own GPU, scoring its runs of whole queries into a part file that the parent
  concatenates in order.
  - Nothing compiled is shared, and the local forced split (two processes on one GPU) runs the same code as two T4s.
  - Cost per extra process: a torch import (7 s), a model load and its own compile, which X4's harvested caches
    also cover.
  - The parent never touches a GPU before the parts end, so a part's sticky CUDA error cannot reach the unsplit
    fallback. It counts GPUs through NVML, and if an earlier stage (the GPU forest) left cached blocks, it releases
    them first.
  - Any failure stops the rest: a part's nonzero exit, the 3,600 s deadline across all parts, or an exception in
    the parent while splitting. All parts are then killed and the pool is scored unsplit, as v7 did.
  - Each part dies with its parent (PR_SET_PDEATHSIG, then a parent-pid check). It gets half the workers and half
    of Inductor's compile threads.
  - Scores match the unsplit ones up to the float rounding of each part's batches. They are not bit-equal, so
    parity is checked on the rank, as for every other change.
  - The threaded split (57f65a48) is deleted in the same change (f9fa2c74 plus its hardening).
  - After review, three more cases also fall back: a failure before any part starts (counting the parts, filling
    the caches), a part outliving its kill, and a scratch cleanup that fails (that one no longer discards a good
    result).
    - Each part runs in its own session, killed whole, because its workers do not inherit PR_SET_PDEATHSIG.
    - A GPU that a part outlived its kill on is skipped for the fallback.
    - `visible_gpus` returns none for an empty or "-1" `CUDA_VISIBLE_DEVICES`, stops at a duplicate entry, and keeps
      one GPU when NVML cannot count.
    - With fewer than two parts, or no GPU, the pool is scored unsplit.
    - A first test (the any()-over-poll() bug) and a mutant that dropped the session kill both failed under the
      tests, so the tests detect these faults.

### 2026-11-23 · the Kaggle input mount, measured (marvintmb/casmi-io-probe)

- **Mount.** On a T4 host, every `/kaggle/input/datasets/*` is gcsfuse. The host has 4 CPUs and 31 GiB of RAM
  available. Output: `data/tmp/kaggle_makefast3/ioprobe/out/io_probe.json`.
- **One stream is fast.**
  - Sequential 8 MiB reads over 24 GB, with the cache dropped behind: 200 MB/s overall, 320–363 MB/s per file.
  - A cold first read of 2.6 GB: 222 MB/s.
  - A reread after a cache drop: 368 MB/s. A warm reread: 3,044 MB/s.
- **One thread of random aligned 32 or 64 MiB preads:** 104–165 MB/s.
- **Concurrent random preads collapse.**
  - At 4, 8 and 16 threads, both chunk sizes: 2.4–2.8 MB/s in aggregate.
  - Median per-read latency: 49–110 s at 4 threads, 95–206 s at 8, 192–397 s at 16. It grows linearly with the
    thread count, so the mount serves one read at a time and parallel offsets thrash it.
  - This is not a throttle over time. 1-thread runs after the multi-thread ones still read at about 104 MB/s, and
    the final sequential pass read at 200 MB/s.
- **Consequences.**
  - Part A's isomers copy is one sequential stream: about 120 s for 23.6 GB on Kaggle. That holds only if nothing
    else reads the mount at random offsets during the copy, which is untested.
  - maint's 8-thread/100 MB/s assumption for the span mirror does not hold: 8 threads predicts about 2.7 MB/s. The
    mirror should read on one thread, in file-offset order, with neighbouring spans merged into reads of at least
    32 MiB, for an expected 100–200 MB/s.
  - Any thread-pooled reader of mounted files (DuckDB, pyarrow) is exposed in the same way.
- **Trio on fast-safe + isomers (kernel ceac9717), against the predictions:**
  - base 23903 passed in 709 s (predicted 750–950). Rank parity was bit_equal (p = .95), the receipt is
    7e9b3e93, and isomers LOADED at 94 s, before the guided stage (p = .9).
  - risky 23904: 24/24 with no fallback (p = .9), in 1,112 s (predicted 1,250–1,500). Both runs were faster than
    the band.
  - ood-cases 23905 failed: stage 1 fell back at 122 s on case `es_instrument_null`. Not pushed.

### 2026-11-23 · the ood failure: a null instrument becomes an out-of-range domain id · registered before the v7-fix runs

- **Cause, found on the CPU** (`data/tmp/kaggle_ood_diag/encode_cpu.py`, each test spectrum encoded alone, where a
  bad gather raises an IndexError):
  - `casmi.data.test_set` maps `instrument_type` with `map_elements(instrument_domain)`. Polars skips nulls by
    default, so a null instrument is a null domain, not the "unknown" that `instrument_domain(None)` returns.
  - `build_spectrum_store`'s `replace_strict(DOMAIN_INDEX)` keeps the null. `SpectrumStore` reads `domain_id` with
    `to_numpy()`, which turns the column into floats with a NaN. `pack_spectra`'s `astype(int32)` then makes it
    INT_MIN.
  - On the device this is an out-of-range embedding gather, which raises a device-side assert. That poisons the
    CUDA context, so stage 1 is lost whole, not only the one query.
  - Of the injected cases only `es_instrument_null` triggers it. The visible-derived sets (competition 63, big
    4,671, hidden-risky 101) hold no null instrument, which is why base and risky passed.
- **v7 on the board has the same code.** `spectra.py`, `data/test_set.py` and `inverse/score.py` are identical in
  v7's overlay, v7safe's and the overlay base. So a hidden spectrum with a null `instrument_type` makes the board's
  v7 lose stage 1 on every query, and its answers fall back to the next written level.
  - Mlq job 24168 runs v7safe on ood-cases to confirm this directly. Prediction: stage 1 falls back on
    `es_instrument_null`, p = .97.
  - **The public score does not bound how often this happened.** The submissions API lists 58747217 (v7) and
    58756070 (probe B) as COMPLETE with a blank public score, so there is no score to compare with v7's forecast
    of .518 [.503, .535]. Once a score is shown: a score inside the band says stage 1 ran on the public part. A
    score near the stage-1-less level says it fell back.
  - Prior on the hidden set: the competition describes it as Enveda timsTOF, like the 63 visible rows, all of which
    carry an instrument. P(at least one null instrument in hidden) is about .1. This guess is not measured.
- **Sweep of the served test path for the same class** (null input reaching an int cast or a lookup):
  - Fixed at the root:
    - `test_set.py`: `map_elements(..., skip_nulls=False)`, so a null instrument is "unknown".
    - `spectra.py`: `replace_strict(..., default=unknown)` for lib and domain. The adduct already defaulted to -1.
  - Safe, and why:
    - `molecule_id`'s `replace_strict`: harden drops a null id.
    - The adduct's charge `parse_adduct`: harden drops an adduct that does not parse.
    - `mode` and the precursor: harden drops a non-finite or non-positive precursor; `mode` is stored and never
      cast.
    - `ce`: `None` entries are skipped.
    - `n_peaks`: from the offsets.
    - The other `to_numpy().astype(int)` casts: on internal candidate columns (never null) or training-only.
  - Omni, the critic and the forward model read the store's `domain_id`/`lib_id`, so the store fix covers them.
- **Host-side guard (b), cb057be5:**
  - `SpectrumStore` checks every id table on load: `adduct_id` in [-1, vocab), `lib_id` in [0, 12),
    `domain_id` in [0, 8). A null or out-of-range id takes the table's unknown entry, and each such spectrum is
    logged with its id. A store whose peak offsets or collision energies do not match its spectra is refused
    (ValueError).
  - `inverse.score.query_batch` checks each encoder batch against the model's own tables before the batch goes to
    the device. An adduct past the table becomes the "other" row, and a domain or library past it becomes unknown;
    each is logged. A token or condition index out of range, or a non-finite precursor, raises on the host.
  - On the real stores the guard leaves the corpus store (2.18M spectra, 0.2 s) and v7safe2-base's test store
    unchanged. On fsi-ood-cases' store it logs and fixes exactly spectrum 30 (`domain_id=None`, set to 6).
  - Tests, all on the CPU:
    - Every one of the 12 input columns of the test parquet is nulled in one of each three rows, then hardened,
      converted, stored and encoded under the trained adduct table and under one too small for it.
    - The ood stress set is run through the same path.
    - Mutation checks: without the store fix the instrument case fails; without `query_batch` the small-table
      case raises IndexError.
  - derive_bundle's `--replace` kept only its last flag. It now extends (05bbf2c1); the earlier derivations each
    replaced one file or used one flag, so none was affected.
- **v7-fix** = `casmi-overlay-s2o-nbl-mk-em1-safe-fix`: v7safe with these three files replaced, on the board's
  kernel 84cb3b32 and the board's datasets. Predictions:
  - base 24165 (DUMP, the 2026-11-21 cut): rank parity bit_equal, and submission.csv byte-equal to v7safe2-base's,
    p = .95. The guard is the identity on a store without bad ids. Wall 1,065 s ± 150.
  - ood-cases 24166: no stage fallback, p = .85. The residual risk is another case behind the first failure. The
    store logs one spectrum's domain. Wall 900–1,500 s.
  - risky 24167: 24/24 with no fallback and answers equal to v7safe2-risky's, p = .93. Wall 1,448 s ± 200.

### 2026-11-24 · v7-fix's gates read: base, ood-cases and risky pass; the board's v7 loses every stage on a null instrument

- **24168, v7safe on ood-cases (the board's code):** stage 1 raised at 58 s on the same out-of-bounds gather
  (`vectorized_gather_kernel ... index out of bounds`). The ledger shows `fell_back ["stage1"]`, `reached ["prior"]`.
  So on a test set with one null `instrument_type` the board's v7 answers every query from the prior: guided, stage 2
  and the writer never run, since each builds on stage 1. The prediction was a stage-1 fallback, p = .97.
  - The same code is in nopop-safe (58801268, pending) and fast-safe: their `spectra.py` and `data/test_set.py` are
    v7safe's byte for byte.
  - **Public score check:** v7 (58747217) and probe B (58756070) scored nothing; their rerun raised on the writer's
    recompile limit (above). Safe v7 (casmi-w1-writer v8) is still on its commit run and unsubmitted. So no board
    score yet bounds how often the null case occurs. nopop's score will bound it weakly. A score inside its band says
    the public part has no null instrument. A score near the prior-only level says it has one.
- **24165, v7-fix base (2026-11-21 cut, board kernel 84cb3b32, DUMP):**
  - Passes: 16/16 answered, all four levels reached, rank parity `bit_equal` (8,000 rows), receipt ca9193aa.
    562 s, anon peak 8.5 GiB.
  - **The byte-equality prediction failed, and it was the wrong test.** submission.csv equals v7safe2-base's on
    8/16 rows, with top 1 16/16. v7safe's own A/A (v7safe-base 23479 against v7safe2-base) is 6/16 with top 1 16/16:
    the run is not deterministic, so p = .95 on byte equality was a modelling error.
  - What decides whether the fix is the identity on clean data:
    - the converted test set, the input of every GPU stage, is byte-equal (`diff -r` of `tree/data/test`: only
      `work/peaks/dens.npy` differs, and it differs in the A/A too);
    - `ranked.parquet` has the same 253,660 rows. Its max |score difference| is .099 against v7safe2 and .138
      against v7safe, while the A/A is .138. Top 1 is 16/16 in every pair.
- **24166, v7-fix on ood-cases:** passes, 38/38 answered, `fell_back []`, all four levels reached. 825 s, anon peak
  8.4 GiB. The root fix sends the null instrument to "unknown" before the store, so the store guard logs nothing; it
  is defence in depth. The prediction was no fallback, p = .85.
- **24167, v7-fix on risky:** passes, 24/24 answered, `fell_back []`. 934 s, anon peak 9.3 GiB. Against v7safe2-risky,
  answers are identical on 4/24 with top 1 24/24. The converted test set is byte-equal except the stage outputs in
  `work/peaks`. The prediction of equal answers (p = .93) failed for the same reason as the base's.
- In every run the T4 qualification fails locally, as it always does here (two-GPU check); the submission stands.
- **Gate read:** all three pass. Rank parity is bit-equal, the receipt is in hand, the inputs are byte-equal, the
  answers sit within v7's A/A, and the ood and risky cuts run with no fallback. v7-fix goes to the board as an arm
  (`casmi-arm-v7fix`). It runs on the board kernel 84cb3b32 with the board's datasets, its overlay replaced by
  `-safe-fix`. The pinned ood/big stress receipts are waived: ood-cases and risky are the gates.
- **Predictions for the submission:**
  - completes and scores: p = .9;
  - public score equal to safe v7's within the run-to-run term (≲ .002), so .515 [.500, .532], the safe-v7 forecast;
  - commit run 3.5–4.2 T4-h, as safe v7.

### 2026-11-24 · the fast candidate with the null fix (fast-safe-fix): a fresh trio · registered before the runs

- `casmi-overlay-s2o-nbl-mk-em1-fast-safe-fix` = fast-safe with v7-fix's three files replaced (`derive_bundle.py`).
  fast-safe's `spectra.py`, `data/test_set.py` and `inverse/score.py` were v7safe's byte for byte, and fast's
  `inverse/data.py` keeps the `pack_spectra` API that `query_batch` calls. It runs with the tested fast kernel
  (ceac9717 snapshot, sha 1f72f14c), `-safe-nr`, `casmi-torch-site` and `casmi-isomers-morgan2`, all uploaded.
- Each prediction is against fsi's own trio (23903–23905). By v7-fix's read above, answers are compared within the
  A/A, not byte for byte.
  - **base** (DUMP, the 2026-11-21 cut): passes with rank parity `bit_equal` and a receipt, p = .95. The converted
    test set is byte-equal to fsi-base's, apart from `work/peaks`. Top 1 is 16/16 against fsi-base. Wall
    709 ± 150 s; anon peak about 7.5 GiB.
  - **ood-cases:** no stage fallback, p = .88; the residual risk is a fast-only path behind the first failure.
    Wall 650–950 s; anon peak about 8.4 GiB.
  - **risky:** 24/24 with no fallback, p = .95; top 1 against fsi-risky 24/24, p = .8. Wall 1,112 ± 200 s; anon
    peak about 8.4 GiB.
- Then: upload the overlay and push as its own kernel (`casmi-arm-fsi-fix`, the push-fsi kernel with the overlay
  replaced). Submit under the gates once v7-fix's commit run is in and a slot stays free.

### 2026-11-24 · v7-fix's push refused by the receipt check: the local casmi-t4-qualification is not the uploaded one

- `push_arm.sh v7fix` refused. Receipt ca9193aa holds casmi-t4-qualification 30ec9d69 (the local
  `data/kaggle/casmi-t4-qualification`, 2026-11-21), but Kaggle serves 127b7d26, the
  `data/tmp/kaggle_20261122/stage/kaggle` copy that v7safe2-base and every 2026-11-22/23 receipt ran. The qualification
  fails at once locally and never changes the submission, so the answers above stand. The check is right, though:
  the receipt has to be of the exact bundle.
- **24222 (v7fix-base2):** the same base e2e on the uploaded copy. Prediction: it passes with rank parity `bit_equal`
  and a receipt whose bundle matches the push, p = .97. Wall 560–1,065 s.

### 2026-11-24 · size scaling on the fast-fix stack: the stratified big150, writer-only · registered before the run

- Lead: size scaling is the one gap left in the recompile coverage, so run the 3x big cut on the fast-fix candidate.
- **The full 3x writer-only (1,200 queries) breaks the 30-minute rule.** Scaling 24167's writer stage (309 s for 22
  queries, about 10k prior rows; the reads are per row) to about 600k rows gives 2.5–4 h. The writer is far from
  its analytic minimum (make-fast item), so it does not qualify.
- **Cut to what the decision needs.** The specialisations the recompile limit counts depend on shape buckets and
  reader instances, not on the number of queries. A set that reaches the shape extremes tests them. `big150` is
  big's stratified 150: every adduct, the 15 highest-mass molecules, and the 12- and 1-spectrum extremes. It also
  gives a third point (with 22 and 24 queries) for the writer's RAM against size.
- **Run:** `casmi-overlay-fsifix-writer-only` (fast-safe-fix's header in prior mode, test-only, never uploaded) with
  `-safe-nr`, `casmi-torch-site` and `casmi-isomers-morgan2`, on the fast kernel ceac9717, over big150.
- **Predictions:**
  - The writer stage runs on all 150 queries with no fallback and no recompile-limit warning: p = .9.
  - Writer-stage wall 900–1,600 s; the job's wall 1,300–2,100 s.
  - Anon peak 9–12 GiB. The writer share grows with the rows, so the extrapolation to 1,200 queries is linear
    from 22 → 150.

### 2026-11-24 · fsi-fix ood-cases passes; the writer's own spectra.py fixed; the catalogue packaged · upload registered

- **fsi-fix ood-cases (24201): passes.** 38/38 answered, `fell_back` [], reached prior, stage1, guided and stage2,
  in 584 s (predicted 650–950: faster). Anon peak 7.9 GiB (predicted about 8.4). The `es_instrument_null` case that
  lost fsi's stage 1 (23905) now runs through it. No stage fallback held (p = .88).
- **The writer bundle's `spectra.py`, fixed (lead: in the next version).** `casmi-writer-c2-slotfill-safe-fix` is
  `-safe` with `src/casmi/spectra.py` replaced (`derive_bundle.py`). It takes the overlay's fix: `replace_strict`
  defaults to unknown for lib and domain, and `SpectrumStore` checks its id tables and peak offsets on the host. It
  keeps the writer's own LIB_ALIASES and plain memmap views.
  - Check (`data/tmp/kaggle_stress/writerfix/check.py`): on fsifix-base's corpus store (2,184,776 spectra) and test
    store (63), every id array, mol_id, precursor_mz and high_res is equal to the shipped one's, dtype included. On
    a copy with a null domain_id, the shipped store gives NaN (an int cast makes it INT_MIN) and the fixed one
    gives unknown (6), logged.
  - So the writer's answers do not change; it rides in the next push (B+C+X4) without its own parity run.
- **Catalogue packaged (24205).** 92 shards in 47 ZIPs (46 of shards, 1 of keys), 40.4 GB to upload for 105.8 GB
  unpacked; manifest d52f708b, as sealed. 1,104 s, anon peak 0.08 GB.
- **Upload, registered.** One mlq job, alone on the uplink: `casmi-writer-c2-slotfill-safe-fix` (new dataset), then
  the catalogue as a new version of `marvintmb/casmi-inverse-catalogue-v1` (its v1 is a 9.9 MB, one-shard
  2026-11-20 test).
  - The analytic minimum is the uplink: 40.4 GB at the measured 8.5 MB/s (casmi-isomers-morgan2: 23.6 GB in
    2,773 s) is 4,750 s. The job therefore has a 4 h limit, past the 30-minute rule.
  - Predictions: the upload is sent in 4,000–6,500 s, p = .8. Kaggle reports ready within 2 h of sending, p = .7;
    its unpacking of 105.8 GB is unmeasured. Once ready, the served manifest is 72,934 bytes and has digest d52f708b,
    p = .9. The 47 archives unpack into their `payload-NNN` and keys directories, as v1's one archive did.

### 2026-11-24 · MountLane reviewed and fixed; B+C+X4's bundle and its local pair · registered before the runs

- **MountLane (9197c73b, with its review's fixes in b4ced71b).** Every read of the input mount takes one lane: the
  setup (`localize` copies the bundles the stages read to TREE/input), the catalogue mirror, the isomers copy and
  the qualification. Tests: two readers asking at once hold disjoint spans; an open of the mount outside the lane is
  a stray; the bootstrap's run reads the mount on the lane only and hands its stages local paths.
  - A review sub-agent found:
    - `find(ISOMERS)` globbed the mount beside the mirror. A glob raises no audit "open" event, so the test could
      not see it. It now runs in `_setup`, on the lane.
    - The qualification's hold could wait on a stalled mirror until the 9 h limit. It now waits at most 900 s, and
      a rerun takes no hold at all.
    - `localize` copied the competition's unread 3 GB train.parquet. It now copies test and sample only.
    - The inverse-only token probe read the mounted catalogue behind the lane. It now holds the lane.
    - `unlocalized` logs a stage handed a mount path. It does not refuse one, and the commit message overstated
      that.
  - Not changed: localize's cost. On Kaggle it reads about 10 GB, 1–3 min at the probe's 200 MB/s for one stream,
    and every later read of those files is local.
- **derive_bundle copied stray files (014e85f6).** fast-safe's staged directory holds 46 .pyc and 3 numba cache
  files, written by an import of its tree after publication. derive_bundle copied the directory whole, so
  fast-safe-fix's release lists them; it was uploaded and its trio ran so.
  - They are harmless: bytecode whose source mtime differs is recompiled, and numba's index is keyed by the source
    path.
  - derive_bundle now drops every file the source's release does not list, and refuses a listed one whose bytes
    changed.
- **B+C+X4's bundle:**
  - The overlay is `casmi-overlay-s2o-nbl-mk-em1-fsifix-cat`. It is derived from fast-safe (clean) with v7-fix's
    three files, pinned to catalogue d52f708b. Apart from its header, its release equals fast-safe-fix's less the
    49 stray files.
  - The writer is `casmi-writer-c2-slotfill-safe-nr-fix` (the fixed spectra.py above).
  - The rest: `casmi-torch-site` and `casmi-isomers-morgan2`, plus `casmi-inverse-catalogue-v1` (the local sealed
    directory; Kaggle unpacks the 47 archives into the same layout).
  - Kernel b4ced71b, snapshot `data/tmp/kaggle_makefast3/kernels/casmi_w1_writer-b4ced71b.py` (7a1f739d).
- **Local pair, on the 2026-11-21 e2e cut, DUMP=1** (X4's check as registered above):
  - **Run 1** (bcx-base) harvests. Predictions:
    - It passes with rank parity `bit_equal`, p = .9. The catalogue's records are gated byte-equal to the frozen
      featurisers.
    - The mirror is LOADED before stage 1's inverse, p = .9, and no stage logs a mount stray, p = .9.
    - Inverse `read_seconds.graphs` falls from 95.6 s (fsifix-ood) to under 40 s, p = .6. It is uncertain because
      the drawn-graph share the catalogue covers on this cut is unmeasured.
    - Top 1 is 16/16 against fsifix-base, with identical answers inside the A/A (6–13/16).
    - Wall 480–800 s; anon peak 7.5–9.5 GiB.
  - **Run 2** (bcx-warm): the harvest staged by `build_assets.py --compile-cache` and attached, cold otherwise.
    Predictions as registered for X4: LOADED p = .95; compile seconds down 60–85%; rank parity against run 1
    within the A/A, p = .9.
  - Then the risky and ood-cases cuts on the same bundle. Each passes with no fallback, p = .9.
- **The Kaggle push** waits on the catalogue upload (job 24267) and these runs. The local harvest cannot serve a T4
  (the keys include the GPU), so Kaggle's first commit run harvests and the push after it attaches the harvest.

- **Correction before any run: the first B+C overlay carried neither B nor C.** fast-safe's tree predates them: its
  `inverse/catalogue.py` has no `mirror` (the kernel's mirror subprocess would fail on import, and the run would
  compute every record), and its `cache.py` has no Morgan hook. Of the eight `kaggle/frozen_w1_updates` files, only
  these two differ from fast-safe's; the other six are byte-equal. Run 1 (24282) was cancelled before it started.
  - `fsifix-cat` is re-derived with the two replaced from `frozen_w1_updates` at eebd68f9. That copy includes
    maint's hardening (maint-catalogue 3f28c9aa, merged): any doubt about the isomer store computes.
  - The kernel is now eebd68f9 (snapshot `casmi_w1_writer-eebd68f9.py`). After maint's report, the isomers copy
    replaces a directory of overlay links with rmtree, where unlink raised IsADirectoryError.
  - Predictions as above, plus maint's mirror time on this cut: 49–58 s logged.

### 2026-11-24 · v7-fix and fsi-fix pushed

- **v7fix-base2 (24222) passed.** Rank parity `bit_equal`, and its receipt d2b9ba17 is of the bundle as uploaded
  (p = .97 held). Anon peak 8.3 GiB.
  - Pushed as `casmi-arm-v7fix` v1, its stress receipts waived on the lead's gates (24166, 24167).
  - Its submission is armed for when the commit run completes, keeping a slot free.
  - Prediction as registered: public .515 [.500, .532]; 3.5–4.2 T4-h.
- **fsi-fix risky (24202) passed.** 24/24 with no fallback (p = .95), top 1 24/24 against fsi-risky (p = .8), 6/24
  identical (inside the A/A). 849 s (predicted 1,112 ± 200: faster). Anon peak 8.5 GiB.
- With base, ood-cases and risky passed, fsi-fix is pushed as `casmi-arm-fsi-fix` v1 (kernel 1f72f14c, receipt
  e6c246c3, stress waived on the trio). Its submission waits for big150 (24246) and a free slot.
  - Prediction: no stage fallback on the hidden set, p = .85. 2.6–3.4 T4-h against v7's 3.9. That is v7's 14,080 s less the GPU forest (about 1,650 s), the site torch (190 s) and the isomers copy's guided seeds (about 1,300 s), about 10,900 s.
  - Public score within .01 of v7-fix's, p = .8: the same models, so only run-to-run noise separates them.

### 2026-11-24 · big150 writer-only failed in its harness; rerun with the prior's flag filled · registered before the rerun

- **24246 failed at 59 s, before any writer read.** In prior mode the overlay's ranking has no `generated` column.
  w1.py passes on only the flags present, and the slot fill (`casmi.aligned.serve`, line 407) reads `generated`, so
  it raised `ColumnNotFoundError`. That is a harness failure, not a size result: the writer never ran.
  - The same holds in a real run that reaches only the prior (stage 1 lost). There the writer fails as well and
    the run answers from the prior's ranking, which is what v7's design does. It does no harm, but the writer is
    lost on that path. I have not changed the release for it: a fix would change hidden-run behaviour untested.
- **Rerun:** the same job, with the writer `casmi-writer-c2-slotfill-safe-nr-fix-priorflags`. It is test-only,
  under `data/tmp/kaggle_stress/derived`, never uploaded. Its w1.py adds `generated = False` when the ranking lacks
  it, which is exact for the prior (every candidate is a database one); its serving code is the release's.
  - Predictions as registered for big150.
  - Declarations as queued (14G, 13G VRAM): the lead's lease rule applies from the next runs.
  - Its measured peaks set the next declaration: VRAM at the peak × 1.25.

### 2026-11-24 · the writer on a prior-only ranking (lead: in B+C+X4's writer) · registered before its runs

- **Fix (8ad86f18, kaggle/writer/w1.py):** when the ranking has no `generated` column, the writer stage gets it as
  False, which is exact for the prior's database candidates. A later level's ranking carries the column and is
  passed as it is.
  - Before this fix, a run that lost stage 1 also lost the writer, on exactly the path where the writer matters
    most.
  - Test: the writer runs on a prior-only ranking (flags False, no FALLBACK) and on a stage-2 one (its flags
    unchanged). The prior case fails without the fix.
- **In the bundle:** `casmi-writer-c2-slotfill-safe-nr-fix` is re-derived from `-safe-nr` with both fixes (spectra.py
  above, and w1.py with the same lines). The bundle's w1.py predates the repository's per-GPU shards, so the patch
  is applied to its own copy. Nothing was uploaded before the re-derivation; bcx-base (24311) was held during it.
  - The normal path's ranking has the column, so B+C+X4's base parity gate covers it (bit_equal, as registered).
- **Stress case `fault:stage1` (stress_e2e.sh):**
  - A raising stage other than the prior or the writer must leave the writer answering. The run fails if the writer
    falls back too or no writer stage report is logged.
  - It runs on the e2e cut, as a scoring rerun with the marker, on B+C+X4's bundle (kernel eebd68f9).
  - Predictions:
    - exit 0, `fell_back` = [stage1], the writer stage reports, p = .85. The residual risk is another column the
      prior's ranking lacks.
    - Wall 250–450 s, since stage 1's inverse is gone.
    - Anon peak 4–7 GiB; VRAM peak under 6 GiB (writer and F0 only).
  - Declared under the lease rule: VRAM 8G (the writer and F0 peaked at about 2.1 GiB each; no prior-only peak is
    measured yet); host 10G.
- **Every column the writer reads, against a prior-level ranking (lead).**
  - The writer stage reads the ranking once, in `casmi.aligned.serve.main`:
    `read_parquet(args.ranked, columns=[*RANKING, *FLAGS])`. Every later table is derived from that one.
    - `RANKING` = qid, ik14, smiles, formula, score.
    - `FLAGS` = in_pubchem, in_coconut, in_lotus, generated (read with a slot fill).
    - The bundle's serve.py and the repository's have the same constants and the same read.
  - w1.py hands the stage only `KEYS`, smiles, formula, score and the `FLAGS` present.
  - The overlay's prior mode gives qid, ik14, smiles, formula, score, in_pubchem, in_coconut and in_lotus (24246's
    log). So `generated` was the only column missing, and no other read can fail on the prior's level.
  - The probes' `in_library` filters read the release's own ranking, not the stage's. They run only under a probe
    dataset.
  - Test: a ranking with exactly the prior's eight columns gives the stage every `RANKING` and `FLAGS` column, with
    the flags Boolean and free of nulls. The column sets come from `casmi.aligned.serve` itself, not a copy.

### 2026-11-24 · B+C+X4 run 1 (bcx-base, 24311): passes; run 2 registered

- **The kernel's run passed:** 437 s with no fallback, reaching prior, stage1, guided and stage2. Anon peak 7.6 GiB;
  VRAM peak 12.5 GiB under the 15 GiB cap. The card was busy 9% of its lease.
  - The job still exited 1. `bundle_receipt write` refused the catalogue mount, which has no casmi-release.json.
  - A sealed catalogue's own manifest pins every shard file, and the overlay pins its digest. bundle_receipt now
    takes that manifest as the catalogue's identity, locally and as downloaded from Kaggle (tested).
  - The receipt (7a4dfe13) and rank parity were then run on the run's own scratch; the kernel was not rerun.
- **Against the predictions:**
  - Rank parity `bit_equal` (p = .9): held, 0 rows differ, and the writer's ranking order matches.
  - Mirror LOADED before stage 1 (p = .9): held. 2.7 GB of 16 spans in 3 s locally (911 MB/s). maint's 49–58 s is
    for Kaggle's mount, so it is read on Kaggle, not here.
  - No mount stray (p = .9): held. Lane: setup 16 s, mirror 3 s, isomers copy 37 s, qualification 8 s.
  - "Inverse graphs under 40 s" (p = .6): missed, and mislabelled. The 95.6 s I registered was omni's
    `read_seconds.graphs`, not the inverse's. Here it is 78.3 s (fsifix-base 93.6). The catalogue's records cover
    the inverse featurisation, which shows in the wall.
  - Top 1 is 16/16 against fsifix-base, 9/16 identical (inside the A/A). Wall 437 s against fsifix-base's 537
    (−19%), below the predicted 480–800 s.
  - The local qualification failed as it always does locally (no SM75). The submission stands.
- **Harvest:** 794 MB in 3 s (inductor 467 MB, triton 327 MB), staged as test-only
  `derived/kaggle/casmi-compile-cache-bcx-local`.
- **Run 2 (bcx-warm):** the same path (bcx-base, so the frozen trees' cache keys match), cold, with the harvest
  attached. Run 1's submission is kept at `bcx-base.run1.submission.csv`.
  - Predictions as registered for X4: LOADED p = .95; compile seconds on the inverse, writer and omni first calls
    down 60–85%; parity within the A/A, p = .9.
  - Wall 437 → 250–350 s.
  - Declared under the lease rule: VRAM 16G (12.5 × 1.25), host 12G.

### 2026-11-24 · big150, the stage-1 fault and B+C+X4 run 2, against their predictions

- **big150 writer-only (24363, the priorflags rerun): passes.** 150/150 answered in prior mode, no fallback, and no
  recompile-limit warning (p = .9: held).
  - Writer stage about 410 s against the predicted 900–1,600 s; job wall 469 s against 1,300–2,100 s; anon peak
    6.8 GiB against 9–12 GiB; VRAM peak 7.3 GiB. All three were overpredicted.
  - The miss is in my scaling. I scaled per query from 24167's ranker-mode ranking. Prior mode gives 148 rows per
    query (22,170 rows), and most of the stage's wall is fixed: 22 queries took 309 s, 150 take about 410 s.
  - Linear in queries, 1,200 prior-mode queries come to about 1,250 s for the writer stage. A ranker-mode ranking
    (500 rows per query) is not covered by this point.
- **fault:stage1 (24374): the kernel run passed, and my check failed it.** Exit 0 in 120 s; `fell_back` [stage1],
  reached [prior], marked (share .8); anon peak 1.1 GiB, VRAM 0.
  - "The writer stage reports" (p = .85) was wrong in its mechanism, not in its residual risk. A stage-1 raise ends
    w1.py (CalledProcessError), and the kernel answers from the prior's checkpoint with no writer pass. The writer
    runs on a prior-level ranking only in prior mode. The `generated` fill (8ad86f18) matters there, and the tests
    cover it.
  - So stress_e2e.sh now checks for the writer only on the faults that w1 catches (guided, stage2). It no longer
    checks after a stage-1 raise.
  - A writer pass on the prior's checkpoint after a stage-1 loss would need a kernel change: a second w1 call in
    prior mode. That is untested on hidden data and has not been made.
- **B+C+X4 run 2 (bcx-warm, 24398).**
  - Held:
    - LOADED: 794 MB in 4 s.
    - bit_equal against run 1; 13/16 top 1 identical.
    - F0 first calls 3.5 s and 2.9 s against 31.8 s and 30.2 s (−89%, past the predicted 60–85%).
  - Missed: the wall was 759 s against a predicted 250–350 s.
  - Most of the miss is host I/O and reclaim, not the caches.
    - Every stage the caches cannot touch was 3–4x slower than in run 1:
      - localize: 13 s at 693 MB/s, against 3 s at 2,952 MB/s;
      - test-set conversion: 8 s against 2 s;
      - catalogue mirror: 252 MB/s against 911 MB/s;
      - isomers copy: 55 s against 37 s;
      - lane setup: 38 s against 16 s.
    - The job was reclaimed at MemoryHigh 1,535,581 times, against 18,836 in run 1.
    - The same window's stage-1 fault run took 108 s for lane setup.
  - The stage-1 span (pool at 13 s, inverse scores at 499 s, against 10 s and 61 s) is where the wall went. Its
    progress bars total about 40 s of featurising and scoring. The other roughly 400 s print no line, so the stall
    is not located.
  - So X4's wall gain is not measured here. It needs a run 2 on a quiet host, with the stage-1 span timed.
