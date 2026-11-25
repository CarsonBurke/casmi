---
date: 2026-11-24
line: hwopt
arm: kaggle-stage2-devices
status: completed
result: "stage 2 dispatches forward and Omni to separate devices after the shared cache opens; fixture evidence and ranks match bit-for-bit in 3/3 serial/peer comparisons, including peer launch and child failures; parent-death guard passes; B+C+X4 overlay staged with 532/535 receipts identical; physical T4 runtime unmeasured"
topics: kaggle-serving, speed, compute-infra
---

## 2026-11-24: kaggle-stage2-devices (hwopt)

Can stage 2 use both T4s while preserving the frozen Stage 2 evidence and ranks?
`records find 'separate GPUs'` found the design's projected 300 s saving. The
[make-fast record](2026-11-23_kaggle_make-fast-the-kernel-profile-and-design.md)
already records inverse sharding (57f65a48, later revised to one process per part), writer sharding (e6a1bded),
and B+C+X4's 16-query bit-exact ranker check (8,000 rows). It records the released catalogue, runtime packaging,
and GPU forest. The later Kaggle branch appendix (4e9b28bf) measured 655 versus 4,547 s for stage-1 library features
in the old mount-reading v7-fix and fsi-fix kernels. HEAD already localizes those assets before parallel readers.

Prediction registered before tests. On the frozen-overlay fixture, score and rank bits are identical between
serial stage 2 and a run simulating two devices, including a failed peer process retried serially. Forward
and Omni each use their existing scoring code and shortlist. The second GPU starts after forward's shared
molecule-cache append and mapping, preserving forward's packing order and worker count. The test's analytic
minimum is about 10 CPU-s to import the frozen dependencies and run three fake Omni child processes. The full
affected test file is estimated at 60–120 wall s, 60–150 CPU-s, peak anon 1.3 GiB and 0 GPU-s/VRAM/SM busy.

Existing timing anchors (no new GPU benchmark here): v7's T4 stage 2 forward plus readout took 420 s and Omni
took 480 s. A pure overlap could hide up to 420 s. Shared cache prep and join are serial and the two scorers
share four CPUs, so predict 200–350 s saved on that workload. The local 16-query bcx-base log puts the opportunity
at at most 21 s (the complete forward span), versus 124 s of stage 2. Those measurements cannot establish
two-device wall or peer VRAM peaks. Only one local GPU is available and no Kaggle run is requested.

## 2026-11-24: first test job and focused rerun prediction

The whole overlay file, mlq 24898, reached 23 completed tests before its 240 s limit. It used 161 CPU-s and
peaked at 1.88 GiB anon with 26,069 MemoryHigh events. The wall prediction omitted the unfocused, subprocess-heavy
inverse tests. Run the six Stage 2 and Omni tests directly. Expect 30–70 wall s, 25–55 CPU-s, 1.3 GiB peak
anon, VRAM 0 and GPU busy 0; analytic minimum is the child process imports and four mock score calls.

The first focused read (mlq 24912) passed six tests in 73 wall s including startup, with 1.18 GiB peak
anon. Independent review identified two additional failure cases. An Omni launch failure now retries
serially and a lightweight guard reaps the scoring process group if submit dies. Recheck those cases
and the success path before staging. Predict 25–65 wall s, 25–50 CPU-s and 1.4 GiB peak anon, with
0 GPU-s/VRAM/SM busy. The minimum work is three isolated frozen submit imports and the Omni child
imports plus a stdlib-only process-lifetime check.

Staging gate prediction: use `derive_bundle.py` against the existing B+C+X4 frozen overlay with exactly
the revised submit and forward files. Expect a matched inverse catalogue pin and unchanged models,
features and entropy reference. The staged bundle is local scratch, with no upload. Expected 8–30 wall s,
10–22 CPU-s, peak anon 0.2 GiB, GPU-s and VRAM and busy 0. Two streaming digest passes over the existing
bundle's files are the minimum for verifying source receipts and sealing new ones.

The three evidence/rank cases passed in mlq 24922, including both fallback branches. The process
lifetime fixture stopped before spawning its driver because its outer pytest module did not import
`os`. Added the import and made the stub an explicit package. For that single regression, predict
3–9 wall s, 3–6 CPU-s, 0.7 GiB peak anon and 0 GPU-s/VRAM/SM busy. Nearly all the work is the test
module's imports; the driver and its descendant commands use only the standard library.

## 2026-11-24: results

- **Dispatch and exact join**, mlq 24922. Three comparisons kept every joined input column, score
  bit and final rank identical on a six-candidate, two-query fixture through frozen forward scoring
  with a stub checkpoint and an isolated Omni scorer. The peer case started before the forward score
  call returned. Both peer errors retried serially and cleaned the work directory. The job, including
  the lifetime fixture's import failure, took 73 wall s and 33.58 CPU-s and peaked at 1.15 GiB anon
  (5,672 MemoryHigh events, GPU usage 0).
- **Process lifetime**, mlq 24927. The scorer and its worker were gone after the fixture sent SIGKILL
  to the submit process. One test passed in 10 s including startup, with 4.15 CPU-s, 0.36 GiB peak
  anon, 0 MemoryHigh events and GPU usage 0.
- **Staging**, mlq 24924. The local derived release
  `data/tmp/hwopt_20261124/kaggle-stage2/kaggle/casmi-overlay-hwopt-stage2` holds 2.27 GB logical in
  535 receipts (manifest sha256 `948a047f3cb29efceb5fe7a78e7a7e32c976eb4ce8db27bfa9de6d336b26e195`).
  The two source files and provenance header are the only changed receipts. The forest, checkpoints,
  entropy reference and catalogue pin `d52f708b...` match B+C+X4. The new submit activates the existing
  separate-process inverse sharding, unavailable in the B+C+X4 staged submit. This leaves writer draws
  on the selected writer release. The stage took 17 wall s and 4.55 CPU-s, peaked at 0.16 GiB anon and
  used no GPU.

The saved time on T4, physical peer score parity and the complete kernel's 1.4 T4-hour gate are unresolved.
