---
date: 2026-11-22
line: kaggle
arm: v5-s-failure-on-kaggle-the-restaged-bundle-and-a-pre
status: legacy
result: unknown
parent: 2026-11-21: crosshead, a peak x atom cross readout over omni's explanations (agent crosshead; brief: the lead's crosshead brief, archscout REPORT.md §3 rank 3; design `docs/crosshead-design-2026-11-21.md`; code `src/casmi/omni/crosshead.py`; runs `runs/omni/crosshead/`; scratch `data/tmp/crosshead_20261121/`)
moved_from: ABLATIONS.md line 31265 at b2b89c7b
---
### 2026-11-22 · kaggle: v5's failure on Kaggle, the restaged bundle, and a pre-flight over each tree's import closure · CPU only; e2e queued, registered before it runs

- **v5 (S2o-nbL bundle) failed on Kaggle**, ERROR at 01:19 UTC, about 10,600 s into the run, with no submission.
  - Stage 1 completed (ranked_g at 10,217 s). The omni serve import then died with
    `TypeError: compile() got an unexpected keyword argument 'recompile_limit'`, from casmi.optim:82 via
    serve → evaluate → e2s.ktrain → forward.train → forward.graph → training → optim.
  - The image has torch 2.10.0+cu128 (kaggle/image-requirements.txt). The earlier local e2e passed because it ran
    under the project's torch 2.14.
  - Fix: 1ccc6571 compiles the Muon steps on first use.
- **The same bug sits on two more served paths.** The red team found it; I verified it, against my earlier claim
  that the writer's path was clean (I had read only top-level imports).
  - Writer (casmi-writer-c2-slotfill, 1b2afba): slot_fill → fserve.load's deferred `from casmi.one.ftrain import`
    → training → optim. The rerun of v5 would have died in the writer stage.
  - Qualification f0 arm (src f2cf390): the same chain. It's diagnostic only, so the submission would stand.
- **Restaged.** Each differs from what it replaces only in `src/casmi/optim.py` and its receipts or header.
  - casmi-overlay-s2o-nbl: omni src at 94d89b8e (982efda + the fix).
  - casmi-writer-c2-slotfill: from 71db2af0 (1b2afba + the fix), with checkpoint, A′, F0 and slot_fill weights
    identical by sha256.
  - casmi-t4-qualification: omni arms at 94d89b8e, f0 at d5999457 (f2cf390 + the fix). The inverse arm's snapshot is
    unchanged.
- **The pre-flight** (scripts/kaggle/preflight.py, 6da7db23) imports each tree's static import closure under the
  image venv, function-level imports included.
  - *Negative control* (shipped writer and the f2cf390 qualification): it fails on the writer's and f0's
    casmi.optim chains. The entry-module version of the same check had passed both.
  - *Fixed set*: every reachable module imports in all seven trees: W1 77, omni 118, writer 107, inverse 68,
    omni128/512 118, f0 101. Receipts and the qualification preflight pass, and nothing was written into any
    dataset.
  - *Off-path cuts*: 8 deferred imports read and recorded as off-path in OFF_PATH, each named by its function.
  - *Latent failures outside the closures*: writer 3 of 307 modules, the inverse snapshot 59 of 374.
- **e2e 22746 (registered before it runs; 22744 failed before the kernel started: no user bus in the job's environment).** The mirror venv, 16 molecules, cold compile caches, all four restaged
  mounts. Pass criteria:
  - the submission is written;
  - every stage is reached: omni serve and the channel join, the S2o-nbL rerank, the writer's slot_fill stage, and
    the qualification;
  - the qualification's f0 arm runs.

  Prediction: it passes, and its stage times are within 1.5× of 22546's (614 s total, before cold caches). Failure
  modes this run can't see: sm_75 compilation, 4 workers instead of the local 8, fp16 instead of bf16 for A′ and F0,
  and full-scale time and memory.

  Result: **failed; the prediction missed.** W1 ranked its guided pool and the forward stage scored (453 s), then
  omni serve died in Inductor compiling its edge count (`gpumatch.EdgeCount`, `torch.compile(count, dynamic=False,
  fullgraph=True)`): `InductorError: TypeError: list indices must be integers or slices, not NoneType`
  (`data/tmp/kaggle_20261122/e2e/run.log`). The cause is torch 2.10's Inductor, not the bundle:
  - `TritonSymbols.get_block_shape` indexes the block shape by `tree.tensor_dim`. That is None in a no-x-dim kernel,
    which a split scan is: here the `torch.cumsum(valid.T.to(int32), 1)` over (1,605,312 × 42) in `peak_edges`.
    torch 2.14 returns an empty shape for it. Whether a scan is split depends on `config.split_reductions` and the
    device's SM count, so the failure on the T4 is likely but not shown.
  - Omni serve alone on the e2e's tree (`data/tmp/kaggle_20261122/inductor_repro/`): the mirror venv fails the same
    way twice, and the project's torch 2.14.1 passes (`t214.log`). With 2.14's handling patched into 2.10
    (`hooks/backport`), the compile got past it; that run, and one with split reductions off, then died for
    unrelated reasons (a numba cache that torch 2.14's LLVM wrote; the job's limit). Neither was rerun to completion.
    A synthetic arange-plus-cumsum did not reproduce the failure under 2.10.
  - Every import passed the preflight: this broke at compile time, on the GPU only.

  **The image, read on its own T4** (private kernel `casmi-gpu-env-probe`, the writer's image):
  - driver 580.178.04, which supports CUDA 13.0; 2× Tesla T4 (sm_75); 4 CPUs; glibc 2.35;
  - torch 2.10.0+cu128 imports in 7.1 s; site-packages are writable.

  **Decision: serve the project's torch, not a backport.** The lead's order was to weigh the root fix first: serve
  what dev measured. torch 2.14.1+cu130 is the exact dev build. Its kernels start at sm_75, and CUDA 13 needs
  driver ≥ 580, so it runs on the image. It ships as the runtime dataset `casmi-torch`: `build_assets.py --runtime`
  stages torch's uv.lock closure for the image, 29 wheels and 2.9 GB, each checked against the lock's sha256. The
  writer kernel installs it after the assets' wheels, then checks each pin and the device's kernels in a fresh
  interpreter (e6a2254e, 99f6dd6d). The skew is now a preflight failure: a bundle without the runtime reads "the
  image serves torch 2.10.0+cu128, uv.lock 2.14.1+cu130". With it, every reachable module of the fixed bundle
  imports under 2.14.
- **e2e 22848 (registered before it runs; 22836 died 35 s in on the kernel's runtime report, which called a
  `torch._C` function that does not exist).** 22746's mounts plus `casmi-torch`. Pass criteria: 22746's, plus the
  runtime check logs torch 2.14.1+cu130 with every pin met. Prediction: it passes. omni's compile is cold under 2.14,
  so its stage times are within 1.5× of the `t214` repro (graphs 230 s), and the install adds under 2 minutes. The
  T4's sm_75 compile is still unseen here: the 5090 runs this build's sm_120 kernels.

  Result: **cancelled under the HOLD at 139 s, before omni serve, so the question is still open.** It ran as an
  ad-hoc `systemd-run` scope in agents.slice at 8 workers, outside the new caps, so it was stopped. It read to
  there:
  - the runtime installed in 32 s, and every pin is met: torch 2.14.1+cu130, triton 3.8.0, arch sm_75..sm_120,
    driver 13050, import 2.04 s;
  - W1's pool, 241,212 rows, and the inverse scores (130 s).
- **e2e (rerun of 22848 on 000a04e4, the GPU rules of 2026-11-21).** Same mounts, test set and pass criteria as
  22848. What changed:
  - 4 workers, as Kaggle runs (`CASMI_WORKERS`), where 22848 used min(affinity, 8);
  - run under `gpuscope` in mlq-jobs.slice (`--mem 16G --vram 14`), not agents.slice;
  - priority 2, max-parallel 6 (gpuscope admits by memory).

  Prediction:
  - it passes;
  - omni's cold 2.14 compile is within 1.5× of the `t214` repro (graphs 230 s);
  - the total is under 25 minutes.

  It is a 16-molecule run with mostly CPU stages and short GPU bursts, so it can't fill the card. Predicted:
  - mean power under 150 W, peak VRAM under 10 GiB;
  - host anon peak under 12 GB at 4 workers, from 22848's 16 GB at 8;
  - the declaration is 16G because a kill on an under-declaration wastes the run. It holds that for about 25 minutes.

  It is not a make-fast target: the run is the gate, Kaggle times the real scale, and a bigger batch would not be
  the run that ships. Decision: if it passes, the fixed bundle and `casmi-torch` go to Kaggle (pending `kaggle auth`
  login) for the commit run, with the T4 probe first. If omni fails under 2.14, read the log before deciding
  anything.
- **servecut parity 22883 (resubmits 22747 under gpuscope).** Serve at the branch point 7d6de16d against servecut
  732c8b6c, on the parity table (2,500 rows), fp16, with the same checkpoint (`ema_2822.pt`). Decision: merge
  servecut ("serve imports none of the training stack") to main for the next release's bundle if it holds.
  Prediction:
  - the channels are bit-identical: the refactor moves definitions and changes no op;
  - each side takes under 5 minutes, mostly cold compile;
  - host anon under 6 GB, VRAM under 6 GiB, so the job declares 8G and 8;
  - mean power under 100 W. Each side is one short serve, and compiling the code at both commits is what the
    test needs.

  Result: **not bit-identical, so the prediction missed.** 26,074 rows on each side, with equal columns.
  - Six channels differ on 89–97% of rows: score, ll, r_cell, spec_max, spec_mean, spec_min. Max abs diff is 0.018
    (score), 0.0061 (ll), 0.017 (r_cell) and ≤ 0.0076 (spec_*). The relative diffs are large only near zero. No
    NaN disagrees.
  - Measured peaks: anon 3.68 / 3.58 GB (memory.peak 6.4 GB with page cache), VRAM 7.86 GiB, against 8G and 8
    declared. Wall 145 s and 192 s.
  - That size, at fp16, fits run-to-run nondeterminism (atomics in the scatter reductions, autotuned kernel choice)
    as well as a real numeric change from the refactor. I read neither cause yet.
  - The control 22921 serves base twice. Bit-identical means servecut changed the numbers, and the next step is to
    bisect its three commits. The same order of diff means bit parity is the wrong criterion for this serve, so the
    check becomes the diff distribution against the control's, plus per-query rank agreement.
  - Servecut doesn't merge until then.

