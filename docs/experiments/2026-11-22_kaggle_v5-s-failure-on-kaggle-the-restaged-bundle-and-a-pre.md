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

