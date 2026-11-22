---
date: 2026-11-21
line: ranker
arm: the-lab-on-lightgbm-s-cuda-learner-build-profile-pre
status: legacy
result: unknown
parent: 2026-11-21: crosshead, a peak x atom cross readout over omni's explanations (agent crosshead; brief: the lead's crosshead brief, archscout REPORT.md §3 rank 3; design `docs/crosshead-design-2026-11-21.md`; code `src/casmi/omni/crosshead.py`; runs `runs/omni/crosshead/`; scratch `data/tmp/crosshead_20261121/`)
moved_from: ABLATIONS.md line 30691 at b2b89c7b
---
### 2026-11-21 · ranker: the lab on LightGBM's CUDA learner · build, profile, pre-registration (lead, bda80b92)

Build:
- LightGBM 4.7.0 from source with `USE_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=120` (RTX 5090; the default arch list
  includes archs nvcc 13.5 dropped) and `BUILD_WITH_SHARED_NCCL=ON` against the system's libnccl 2.32.
- Wheel: `data/tmp/ranker_20261121/wheels/` (`lab.CUDA_WHEEL`). Jobs run it as `uv run --with WHEEL`, so the
  project's environment is untouched.
- Its CPU path equals the PyPI wheel's bit for bit: 100 rounds on inc fold 0, max |Δ| 0 (`prof/wheel_parity.py`).
  So every lab job, CPU or CUDA, now runs this build.

Profile, one fold of `inc` (877k rows, 184 features, 600 rounds; `prof/profile_cuda.json`, mlq 22685):

| phase | CPU learner | CUDA learner |
|---|---|---|
| boost, 600 rounds | 255 s wall / 186 CPU-s | 11.2 s wall / 8.3 CPU-s |
| per round, p50 | .39 s | .016 s |
| booster creation | .4 s | 2.6 s |

That is 23× wall and 22× CPU on the boost, which was 94% of a fit.

Caveats, all measured:
- Not bit-exact with the CPU learner: raw scores differ by up to 12.9 at 600 rounds; their ranking is what a read
  tests.
- Not deterministic run to run: two fits on one set differ by 1e-5 at 50 rounds.
- A fresh in-memory Dataset and its binary reload diverge by .11 at 50 rounds. So `fit` now always builds on the CPU,
  saves, and trains every arm on the loaded binary; on the CPU that is bit-identical to before.
- The CUDA learner has no monotone constraints: only the CPU serial learner implements them, and CUDA would drop
  them silently. `fit` refuses them on CUDA. `e-m1-addprior` and `e-m1-addroutes` stay on the CPU and read against
  the CPU `e-inc`.

Design:
- Every e180-setup arm without constraints has a CUDA twin, named g-* for e-*. Seeds 1–7 of `g-inc` give the CUDA
  seed SD.
- Each learner gates against its own incumbent (`GUARD_REFS`: `e-inc`@600 on CPU, `g-inc`@600 on CUDA).
- CUDA folds train one after another on THREADS host threads, one mlq job per fit. The `--time-limit` is twice
  `lab.py plan`'s predicted wall: 272 s at 600 rounds, 555 s at 2,000.

Registered predictions, `g-inc` against `e-inc` (both @600, + 2q best-of), before any CUDA read:
1. Every population (np·member, np·non, pub·member, pub·non, e180·non) and e180 C2 within 1.5 single-seed delta SDs
   of the CPU incumbent. A float-order change should be chaos-level, the same size as a seed change.
2. The CUDA seed SD per population (8 seeds) within a factor of 1.5 of the CPU held-out setup's 8-seed SD
   (np·non .0072, pub·non .0020).
3. A 600-round CUDA fit takes under 300 s wall.

If prediction 1 fails, the CUDA learner is a different model, and the lab stays on the CPU until the cause is found.

