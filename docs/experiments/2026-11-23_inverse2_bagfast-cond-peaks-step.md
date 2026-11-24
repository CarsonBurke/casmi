---
date: 2026-11-23
line: inverse2
arm: bagfast-cond-peaks-step
status: completed
result: negative: no lever fits cond's step with the 8.24 GiB store in 23 GiB. W1 extrapolates to 18.0 GiB (26.2 with the store). Chunks cost +0..2 GiB at 2.8-3.5x the time, a lower activation budget +2..3 GiB, regions nothing unchunked. The one fix that landed: capture's gc (cuda-graph-gc)
topics: speed, inverse, compute-infra
brief: bagfast2 for inverse2 (lead brief data/tmp/lead/brief_20261123/common.md: finish make-fast, land on main)
code: branch inverse-fast (MoleculeRuns cross head e85537ab, narrow-head pad 268cc3c9, density cut after announce 3823efb1/44e7e1b0, critical-path bench 228fd168, main merged e2d4efde, bench pipeline fix 30f230b9)
scratch: data/tmp/inverse2_20261121/bagfast/ (PLAN.md: the design notes and earlier measurements; v2/: this job)
---

## 2026-11-23: S1-B's cond and peaks training step on the cross head over molecule runs (pre-registration)

**Question.** Do S1-B's bag arms cond and peaks (configs data/tmp/inverse2_20261121/s1b/{cond,peaks}-short.json;
arms registered in `docs/experiments/2026-11-22_inverse2_s1-b-bag-model-pre-registration.md` on branch inverse2)
fit on the card with the molecule store on the device (molecules_on_host off), at what activation budget and step
time, and is their training loop GPU-bound? They were never measured: on the base model both OOMed between 20 and
23.3 GiB allocated (step bench on held batches, no store; data/tmp/inverse2_20261121/bagfast/base/*-step.log), on
(11680, 65, 1024) bf16 cross-head tensors (11680 = 730 spectra x 16 candidates).

Searched first (`records find bag step`, `find cross head molecule runs`, `find bagfast`): no record measures the
bagged step; the measurements so far are in bagfast/PLAN.md (ctrl replay 183.9 -> 164.6 ms with runs; one cond cross
layer 50.7 ms / 11.4 GiB -> 20.1 ms / 4.9 GiB; cond host collation 120.7 ms/batch before the density-cut fix) and
main's use_blocking_sync record (52143a03: S1-A host CPU 173.6 -> 35.3 ms/step).

**Treatment.** inverse-fast with main merged (e2d4efde + 30f230b9). No control arm is rerun: base cond/peaks do not
fit, and ctrl's base (183.9 ms, 13.47 GiB) and runs (164.6 ms, 13.05 GiB) are in PLAN.md. Contention on the shared
card is normalised within each process: the step bench and the pipeline both print the replay alone (resident
batch), and the pipeline's wall and loader wait are read against it.

**One GPU job** (job.sh in scratch): the inverse GPU tests; the cond step on held batches at budget 0.4 and 0.2
(0.6 too if 0.4's peak leaves room); the chosen budget is the highest whose step-bench peak reserved is <= 14.2
GiB (the bench holds 8 cond batches = 1.3 GiB; training holds instead the 8.24 GiB store and a two-batch ring, so
this is about 21.5 GiB in training); peaks at that budget (0.2 fallback); cond's regional profile at it; then the
pipeline (fresh batches, stores on the device, 200 steps, --vram 22) for ctrl and cond (0.2 fallback).
Declarations: host 5G (the earlier step/pipeline jobs' anon peaks 2.6-4.0 GiB x 1.25), VRAM 22 GiB. Predicted wall
30-45 min (cold compiles: each budget is a new graph), limit 70 min. Analytic minimum: the GPU work is the steps
themselves (about 200 x 0.35 s per pipeline plus 2 x 20 x 0.4 s per step bench, ~3 GPU-min); the rest is compile
and store loading, which the trainer pays too.

**Predictions.**

| quantity | ctrl @0.9 | cond @0.4 | cond @0.2 | peaks (chosen budget) |
|---|---|---|---|---|
| replay ms/step (step bench) | 160-175 | 340-430 | 380-470 | cond's +-10% |
| step-bench peak allocated GiB | 12.5-13.5 | 13-17 | 10-13 | cond's +-10% |
| step-bench peak reserved GiB | 13.5-14.5 | alloc + 0.5-1.5 | alloc + 0.5-1.5 | |
| pipeline peak reserved (store on device) GiB | 21.5-23 | bench - 1.3 + 8.6 | bench - 1.3 + 8.6 | |
| pipeline host plan + collate ms/batch | 30-45 | 70-110 | same | |
| loader wait share of the pipeline wall | < 3% | 2-8% (35% on > 5%) | | |
| pipeline host CPU ms/step (all threads) | 30-50 | 80-140 | | |

- Budget: 0.4 fits the 14.2 GiB bench limit (60%), else 0.2 (my bet: 0.2 fits at <= 13 GiB, 90%).
- Component split of cond (profile, regional, eager device ms): cross head 55-65% (it scales with pairs, 2.85x
  ctrl's), graph tower 15-25% (same 4097 molecules as ctrl), spectrum encoder with bag layers 12-20%.
- GPU tests: all pass, 0 unexpected skips (the 10 that failed on narrow heads are fixed by 268cc3c9).
- Recompiles: the model forward once (eval vs train), as ctrl.

**What follows from the read.** If the cross head is > 50% of cond's step, the next exact lever is in its per-pair
query stream (the keys are already per graph token): see the result section. If the loader wait is > 5%, the host
path (collate.py's memory-mapped reads, X3 area) is critical instead.

## 2026-11-23 15:00: job v2 (23760 OOM-killed at its 5 GiB host cap; rerun split as 23806 tests, 23807 measurement)

23760 was killed loading the held batches (anon 4.2 GiB with the compile workers; the 1.4 GB held file was read
into anonymous memory, now memory-mapped, 6ce16da7). The GPU tests moved to their own lease (23806: 146 s, 27
passed, 4 failed, 3 skipped; the skips are opt-in or need an absent artefact). The failures and fixes (bb2b7cb3):
narrow test heads padded for flex failed Inductor's lowering (they now take SDPA under the dense run mask), and
two bf16 tolerances (flex vs SDPA gradients by norm; cross-last's read-out GEMM rounding in the frozen-head check).
Rerun 23830 queued.

Measured (23807, snapshot a21c345d29de; scratch v2/):

| | ctrl @0.9 | dens @0.9 | cond @0.4 | cond @0.2 | peaks @0.2 |
|---|---|---|---|---|---|
| step bench (held, no store), cap 21 | | | OOM (train call 0 peak 20.46 alloc) | OOM at 20.65 alloc | OOM at 20.75 alloc |
| pipeline replay ms (store on device) | 150.4 | 144.7 | | OOM at 22 | |
| pipeline wall ms/step | 150.6 | 166.0 | | | |
| loader wait share of the wall | 0.0% | 11.3% (p90 0: rare long stalls, 82 major faults/step) | | | |
| host plan + collate ms/batch (main thread) | 27 (plan 17.4 + collator.plan 9.8) | 89 (43.9 + 45.3) | | | |
| host CPU ms/step (all threads) | 25.2 | 38.1 | | | |
| peak reserved GiB (store on device) | 21.48 | 21.13 | | | |

Read:
- The predictions for cond's memory were wrong: budget 0.2 saves nothing against 0.4 (OOM at the same ~20.6 GiB
  allocated, step only). The allocator history at the OOM (oom_live.py on v2/cond-b0.2.pickle, in the first
  backward kernel, the last block's attention): 20.65 GiB live, of it the cross head's (11680 x 65)-token tensors
  ~10.5 GiB (14 bf16 (P, 65, 256) = 5.1 GiB, six fp32 ones = 4.3 GiB, the qkv (P, 65, 768) 1.1 GiB), graph tower
  fp32 states 28 x 115 MiB = 3.1 GiB, held batches 1.3 GiB. What is saved is the attention kernels' inputs and
  outputs (SDPA with dropout is a random op the partitioner never recomputes) and the fp32 residual stream; the
  budget's knapsack has little left to drop.
- ctrl and dens are GPU-bound on the merged code (ctrl replay 150.4 ms here against 164.6 in job 23582: a quieter
  card or the merge; same bench). dens is host-critical 11% of the wall, in rare long stalls (p50 wait 0, mean
  18.7 ms) on a host swapping hard (load 300-400 during the run): the density cut's intensity reads page-faulting.
- cond's critical path and host CPU are not measured (OOM).

Predictions for v2c (23909: cond and peaks step at a 25 GiB cap, cond's profile, cond's pipeline with
molecules_on_host): cond step-only peak allocated 21.5-24 GiB, replay 330-430 ms; peaks within 10%; cond with the
store on the host: peak reserved 22-24.5 GiB, loader wait 2-10%, host CPU 60-120 ms/step.

## 2026-11-23 15:20: cross_chunks (6f055d50) and job v2d, predictions

v2c (23909) was cancelled before it started: inverse2 prefers an exact memory fix to molecules_on_host, whose page
cache reads stall on this host (molhost: 2-10 s/batch under pressure). `model.cross_chunks` k runs the cross head over
k chunks of the batch's spectra, each under torch.utils.checkpoint: the backward recomputes a chunk with the forward's
draws (Inductor's partitioner functionalises the RNG of recomputed random ops). Chunking itself changes the dropout
draws against the unchunked head (other kernel calls), the distribution unchanged. Parity: CPU tests bitwise
(checkpointed vs plain chunks, dropout 0.3) and to 1e-5 (chunks vs unchunked, dropout 0); the GPU test compiled in bf16.

Predictions for v2d (k = 5, budget 0.4):
- cond unchunked, step only, 25 GiB cap: peak allocated 21-24 GiB, replay 330-430 ms.
- cond k5 step only: peak allocated 11-14 GiB (the cross head's ~10.5 GiB of saved tensors down to one chunk's
  ~2.1 plus its recompute); replay +5-10% over unchunked (one more forward of the head: ~25-35 ms).
- peaks k5: within 10% of cond k5.
- cond k5 pipeline, store on the device: peak reserved 19-22 GiB; loader wait 2-10% of the wall; host plan +
  collate 70-110 ms/batch; host CPU 60-120 ms/step.
- cond profile k5: cross head 45-60% of device time, graph tower 15-25%, spectrum encoder 15-25%.

## 2026-11-23 16:00: keys hoisted (5fcd04fc), the GPU tests redone (c5ade3f7); v2d replaced by v2e, predictions

23959 (GPU tests on 6f055d50): 30 passed, 3 skipped, 3 failed: the chunk test's checkpoint stub lacked the
keyword arguments dynamo passes (`preserve_rng_state`); the flex test failed a fixed tolerance by norm (a tower
bias, 3.8e-2 against 3e-2); the frozen-head check's captured state kept the old tolerance. A red-team read of
6f055d50 found more: (H1) with 8-wide test heads no GPU test ran flex attention any more; (H2) under compile a
checkpointed region's random ops draw from their own generator states (AOT's graphsafe RNG functionalisation,
seeded once from the CPU generator), so checkpointed and plain chunks draw differently and cannot be compared under
dropout; (M2) every chunk re-projected all graph tokens' keys, ~1 TFLOP of cond's 13 at k = 5. v2d (23960) was
cancelled before it started, to measure the hoisted keys instead.

Changes: the cross layers' keys are projected once per graph token, outside the chunks (5fcd04fc); chunks are
near-equal splits (any count). Tests (c5ade3f7): 16-wide heads in the GPU tests (flex); each fast path within 2x the
plain bf16 path's own error against an fp32 eager reference (flex runs vs per-pair, chunked vs unchunked); with
dropout 0.3, compiled, each backward is its own forward's gradient (score.weight's gradient dotted with
score.weight equals sum(w * (logit - bias)) only if the recompute saw the forward's draws), at the plain head's floor
and > 20x from another forward's, and the same in a captured CUDA graph across two replays, which must draw anew.
CPU suite (cpujob 24011): 329 passed, 0 skipped (161 s, peak anon 1.04 of 3 GB).

Predictions, GPU tests v3 (own lease): all pass (noise-floor tests 85%, compiled replay check 75%, the captured
replay 60%: if the cloned generator states are not registered with a manually captured graph, replays reuse one
mask, a training bug this would catch).

Predictions, v2e (k = 5, keys hoisted; job_e.sh):

| quantity | cond k5 @0.9 | cond k5 @0.4 | peaks k5 (chosen) | cond unchunked @0.4, cap 25 |
|---|---|---|---|---|
| replay ms/step | 280-380 | 0.9's +3-8% | cond's +-10% | OOM (60%), else k5's -8 to -15% |
| step-bench peak allocated GiB | 12-16 | 11-14 | cond's +-10% | 21-24.5 if it fits |
| step-bench peak reserved GiB | alloc + 0.5-1.5 | alloc + 0.5-1.5 | | |

(The replay: ctrl's 150 ms at 61 ms of minimum scaled by cond's 1.71x FLOPs is ~260 ms, plus the head's recompute
~+15%.) Chosen budget 0.9 if its reserved peak is <= 14.2 GiB (55%), else 0.4. cond pipeline at the chosen
budget, store on the device: peak reserved bench - 1.3 + 8.6 GiB (20-22.5); loader wait 2-10% of the wall; host
plan + collate 70-110 ms/batch; host CPU 60-120 ms/step. Profile: cross head 45-60% of device time, graph tower
15-25%, spectrum encoder 15-25%. Declarations: host 6.5G (23807's anon peak 4.8 GiB with the store loaded, x1.35),
VRAM 25 GiB (the last arm's cap), 4 CPUs; wall 18-26 min (cold compiles of 5 graphs, one store load), limit 30 min.
Analytic minimum: ~2 GPU-min of steps (5 x 23 bench steps at ~0.35 s, 200 pipeline steps); the rest is compile and
loading, which training pays once.

## 2026-11-23 16:45: GPU tests v3 (24022) and the fixes; main merged again (a9f8b3dd); v4 predictions

24022 (snapshot eb8d3a68e86f) hit its 15 min limit thrashing at its 5 GiB cap (anon 4.6 GiB, 24k reclaims; one
CPU): 23 passed before it, including the three flex noise-floor checks, the three chunked-vs-unchunked ones and the
frozen-head check; the replay check failed, as a second red-team read predicted from the code: each arm compiled
afresh from one seed, and the compiler seeds a checkpointed region's generator states from the CPU generator, so
both arms drew alike (a test bug, not the model's). The same read found the library dropout (0.1, live in every
arm) drawing from other generators in eager and compiled arms, which weakened the noise floors and would have hidden
a captured graph whose checkpointed draws never advance. Fixed (fb897180): seeds apart, lib_dropout 0, the replay
floor the checkpointed head's own without dropout, each tensor's floor at least the median relative one; the
replay check runs on the head with every path only (d4738d39). The bench's regional profile now compiles and
ranges the cross head's keys with it (e8424ca8; v2e's snapshot predates this: its keys land in the glue, eager).

main merged again (a9f8b3dd): score.py's bag serving moved onto main's JointFunctions (the captured spectrum call
takes packed arrays; a graph per bag row size, a peaks-mode bag model declaring two shapes). CPU tests (cpujob
24031, inverse + cuda_graph + batchring + aligned_serve): 400 passed, 0 skipped (185 s, anon 0.82 of 3 GB).

Predictions, GPU tests v4 (24056, snapshot 2a12535e17c6; declared 6G host from 24022's 4.6 GiB anon, 20 min
limit for a predicted 10-16): 34 pass, 3 skips (opt-in or absent artefacts); the compiled replay check passes (80%);
the captured one passes, each replay drawing anew (65%; the alternative is a real finding: frozen dropout masks in
captured chunked training).

## 2026-11-23 17:15: GPU tests v4 (24056) and the float32 replay check; v5 predictions

24056 (snapshot 2a12535e17c6, 664 s): 34 passed, 3 skipped, 1 failed: the bf16 replay check. Identity residual
(`_replayed`): checkpointed without dropout 1.7e-4 (the floor), with dropout and its own forward's logits 1.4e-3,
with another forward's 2.1e-2. So the backward tracks its own forward 15x better than another's, but sits 8x over
the no-dropout floor: either bf16 rounding is larger with dropout's 1/(1-p) scaling, or one of the region's random
ops is not replayed. In bf16 the two cannot be told apart. aa9fa8f8 runs the check in float32 (rounding ~1e-7;
a partial replay stays ~1e-3), the capture included. VRAM declarations stay <= 24 GiB (the card offers 24.5;
inverse2 redeclared v2e 24023 from 25 to 24, so its unchunked before-arm can reach about 24).

Predictions, v5 (24106, the fast-path GPU tests alone, snapshot c77df00c37ba): the float32 replay residual with
its own forward <= 1e-5 and > 100x under another forward's (75%); if it stays ~1e-3, a random op of the
checkpointed region is not replayed, a real defect of chunked training to find before any arm uses it.
Captured: each replay draws anew and satisfies the identity (65%).

## 2026-11-23 18:30 (bagfast3): what v2e measured, a memory model, the fix, and the sweep's predictions

**v2e (24136, snapshot 524fce869626, k = 5, keys hoisted) as found.** Every step-bench arm OOMed: cond k5 @0.9 at
20.42 GiB allocated (cap 21), cond k5 @0.4 at 20.35, peaks k5 @0.4 at 20.47, the cond k5 pipeline (store on the
device) at 22.84 (cap 23). The GPU tests v6 (24135, the fast-path file on 524fce869626) passed: 7 of 7, the float32
replay check included. Read with care: an allocated total at an OOM is the cap less the allocator's slack, not the
step's peak, so "k5 did not come down from unchunked" is not what these show; they show that both need more than
21 GiB. What says why is the live set at the OOM (live_split.py, cond k5 @0.4, in the backward's recompute of the
first chunk, the cross head's): 20.35 GiB, of it

| component | in the forward graph (saved) | in the backward graph |
|---|---|---|
| graph tower | 2.46 | 5.32 (fp32 LN / RMS-norm outputs and residual states 115 MiB x 25, bf16 57.5 MiB x 18, the bias one-hot 825 MiB) |
| spectrum encoder | 1.74 | 2.55 (69.5 MiB fp32 x 27, 34.8 MiB bf16 x 12) |
| cross head | 0.28 (keys) | 6.07 (a chunk's recompute; every chunk's queries; 6 + 6 fp32 gradient accumulators of the tower states and encoder tokens) |
| held batches, parameters, optimizer, EMA | 1.74 (eager) | |

The backward graph holds 7.87 GiB of the two stacks' activations while it is still in the cross head, long before
either stack's own backward. The reading, which R5 below tests (torch 2.14, `torch._functorch.partitioners`): compiled whole, the step's
backward is one graph. What the partitioner did not save it recomputes in the backward, and
`reordering_to_mimic_autograd_engine` inserts each recomputed node just before its first backward user. The
cross head's backward reads the tower's states and the encoder's tokens (its keys' source, its queries' source).
Saved neither (budget 0.4 or 0.9), they are rebuilt there, and with them each stack's residual chain, whose
intermediates the stacks' own backward reads later, so all of it stays live until then. Chunking cannot touch this:
it shrinks only the cross head's term.

**The memory model** (memmodel.py, from the shapes: Ne = rows x 136 = 47,464 encoder tokens at d 384, Ng = 866 x 136
= 117,776 graph tokens at d 256, Q = 730 x 16 x 65 = 759,200 query tokens at d 256, 6 layers each). Per layer and
token, in bytes per channel: F (forward-saved; the qkv and FFN pre-activation GEMM outputs, 14, plus the rest the
forward graph returns) 17.1 encoder, 14.6 tower; R (re-materialised in the backward) 25 for both stacks, plus the
tower's bias one-hot (866 x 27 x 136^2 bf16) and bias; X, the cross head's saved set unchunked, 14,848 bytes per
query token (14 bf16 and 6 fp32 (Q, 256) tensors and the qkv, from 23807's history at its OOM). F and R are
calibrated at one point (24136's OOM, above) and X at another (23807's), so at full size the model restates them;
the sweep tests whether they extrapolate. Whole, peak = fixed + batches + F + R + (X + transients unchunked, or the
chunk's live set chunked). In regions (the fix below), the stacks' R is live only in the tower's own backward:
peak = max(fixed + batches + F + one chunk + 2 accumulators, fixed + batches + F + R_tower + transients).

| cond, bench step (held batches), GiB allocated | W1 whole, unchunked | W5 whole, k 5 | R5 regions, k 5 |
|---|---|---|---|
| full size (8 held), model | 26.4 | 20.5 | 12.2 (tower's backward; cross head's 10.3) |
| full size, measured | OOM at 20.46 (cap 21, 23807) | OOM at 20.35 (cap 21) | |

At full size, W1's 26.4 has 10.5 GiB of cross head, 7.9 of re-materialised stacks, 4.2 forward-saved stacks and
2.1 held batches with fixed state. W5's 20.5 sits at the 21 GiB cap and is a lower bound, since the chunk had not
finished. With the store on the device (8.24 GiB) in place of the held batches, W5 is ~27 GiB against the
pipeline's 23 cap (measured: OOM at 22.84). So the "before", unchunked, is ~26 GiB for the step alone and ~33 with
the store. That much cannot fit on a 32 GiB card shared with others.

**The fix: the training forward in regions** (`casmi.inverse.model.Regions`, `InverseModel.compiled_regions`,
`train.training_forward`, used by the trainer and the bench; `bench --whole` keeps the whole compile for the
before). The spectrum encoder, the molecule tower, the cross head's keys and each cross-head chunk are compiled
alone, joined by the forward's eager glue. Autograd keeps the region outputs that the next region reads (the encoder's
tokens, the tower's states: 0.18 GiB) and runs each region's backward when the engine reaches it. So the stacks
re-materialise only in their own backward, after the cross head's has freed its chunk, and each chunk is a call of
its own whose backward recomputes that chunk alone. Exact in semantics: the same arithmetic and the same graphs per
region. Numerically it is other kernels and fusions, so within bf16 rounding (tests below). Dropout draws: the
chunks' checkpointed regions draw from the compiler's graph-safe generator states, as before. Each chunk call
advances them, and a chunk's backward replays its own forward's (`test_cross_chunks_recompute_replays_...`, now on
the regional path, float32, compiled and captured).

**Predictions, sweep job (sweep.sh; snapshot below; cond-short.json at batch_mols 64 / 128 / 192, 4 held batches
dumped at each size, budget 0.4; bench step train call 0 peak allocated, GiB).** The shapes are the full one
scaled by batch_mols / 256. The dumped shapes will differ by their quantiles, and the model is re-read at them
(memmodel.py HELD.pt).

| batch_mols | W1 | W5 | R5 |
|---|---|---|---|
| 64 | 6.9 | 5.4 | 3.4 |
| 128 | 13.2 | 10.3 | 6.1 |
| 192 | 19.5 | 15.1 | 8.8 |
| slope GiB per 64 batch_mols / intercept GiB | 6.3 / 0.6 | 4.8 / 0.6 | 2.7 / 0.6 |

- Tolerances: slopes within +-15% of the model's (W5's +5 to +20%: its calibration point was a lower bound);
  intercepts 0.4-1.2 GiB (parameters, gradients, EMA and optimizer state, 0.64, plus allocator rounding).
- The mechanism, read from the histories at each W peak: the stacks' backward-graph blocks (R) live while the cross
  head's backward runs, at 7.9 x batch_mols / 256 GiB +-20%. In R5, at the cross head's backward, < 0.2 GiB of them.
- R5's peak is in the tower's backward (60%), else the cross head's, the two within 20% of each other.
- Replay ms, R5 against W5 at each size: 0.92-1.08 (the same budget and recompute; regions lose the fusions at
  their boundaries).

Job: sweep.sh, one process per arm (9 step benches and one dump process; the dump loads the stores once). Wall
18-24 min (10 cold compiles of ~1.5-2 min each, the stores' load), limit 30. Declared host 5G (24136's anon peak
3.9 GiB with the stores, x1.25), VRAM 21 (W1 at 192, the largest, predicted 19.5 allocated; per-process cap 23),
4 CPUs (compile workers; snap_submit caps a job at 4). Analytic minimum: the GPU work is ~10 s of steps. The rest is compile and the store
load, which a sweep cannot avoid.

GPU tests v7 (own lease, gputests7.sh: tests/test_inverse_fast.py -m gpu, the chunk tests now on the regional path):
7 pass (80%; the failure I fear is the per-call RNG state of one compiled chunk region called k times under capture,
which the replay check would show as a residual ~1e-3 instead of < 1e-5). Wall 9-12 min (24135: 503 s, plus one
compile per parametrisation), limit 15. Declared host 5G (24135's anon peak 3.9 GiB), VRAM 7.

**Result, GPU tests v7 (job 24256, snapshot 36663962c209, 279 s, host anon peak 3.3 GiB): 3 pass, 4 fail; the
prediction (7 pass) failed, and not on the feared RNG residual.**

- The three `test_cross_chunks_on_the_gpu_compiled_are_the_unchunked_head` parametrisations fail on the gradient key
  sets in `_at_noise_floor`: the regional path and the whole-compiled path report gradients for different
  parameter sets. The logits and gradient values were never compared.
- The replay test passes its eager-stream half (the dropout draws are live, and each backward is its own
  forward's). It fails at capture with "autograd node 'torch::autograd::AccumulateGrad' has a stale reference to
  the default stream (stream 0) from warmup", plus torch's warning that an AccumulateGrad node made before the
  current iteration was kept alive.

A CPU probe (probe/leak.py, aot_eager, jobs 24314 and 24317, the toy model with and without flex) tags each
parameter's AccumulateGrad node at the start of a forward. No node survives an eager, a whole-compiled or a
regional call, and the regional forward does not graph-break. So the leak is not in the regional glue as it runs
on the CPU.

**Predictions, GPU probe (probe/gpuprobe.py, own lease).** The probe runs the test's fixture on the GPU with the
flex model.

- Gradient keys: the regional path gives an all-zero gradient where the whole-compiled path gives None, for the
  parameters behind region outputs that the cross loss does not read: the encoder's and the tower's output
  projections, about 4-8 tensors (70%).
- Capture, which tells a test artefact from a trainer problem:
  - (A) a fresh model, 3 side-stream warm-ups then capture, as GraphedStep runs: captures (75%).
  - (B) one default-stream regional call first: fails as v7 did (70%), and its tagged nodes survive the call.
  - (C) B whole-compiled: captures (85%; v6's replay test passed this way).
- Wall 3-5 min (about 8 cold compiles of the toy model, ~20 s each), limit 8. Declared host 5G (v7's 3.3 GiB),
  VRAM 4 (the toy model; v7 ran 7 tests in 7).

**Result, GPU probe (job 24323, 196 s, host anon peak 4.0 GiB).** On the test's fixture (flex model, (2, 12,
shared)), the whole-compiled and the regional paths both give 158 gradients, 4 of them all-zero, on the same
parameters. All three capture scenarios capture and replay: (A) side-stream warm-ups alone, (B) a default-stream
regional call first, (C) B whole-compiled. No tagged node outlives any call. The predictions for A and C held;
those for B and for the gradient keys failed. So GraphedStep's pattern captures on the regional path, and the
trainer and the bench are not affected. v7's capture failure comes from something in the test's own sequence that
the probe does not reproduce.

The key-set failure: the probe shows the whole and regional paths agree, so the mismatch is against the eager fp32
reference, which leaves a parameter the loss does not reach with no gradient. `_run` now leaves out an all-zero
gradient as it leaves out a missing one, and the assertion names the difference.

**Predictions, GPU tests v8 (gputests8.sh; own lease).**

- The replay test alone captures and passes (65%). If it does, the v7 capture failure came from the tests before it
  in the process.
- In the file run, the 3 chunk tests pass (75%; the bound is the bf16 noise floor, unchanged). The replay test
  passes in the file run as it does alone (50%).
- Wall 7-10 min (v7's 279 s plus the replay test alone, ~90 s), limit 14. Declared host 5G (v7 3.3 GiB, the probe
  4.0), VRAM 7.

**Result, GPU tests v8 (job 24343, snapshot a33194aacd83, 391 s, host anon peak 3.8 GiB): 6 pass, 1 fails.** The
3 chunk tests pass at the bf16 noise floor: the regional path, unchunked and in 3 checkpointed chunks, is as close
to the fp32 reference as the whole-compiled path is. The replay test fails at capture, and it fails alone too
(21 s), so the tests before it are not the cause. The other predictions held. The difference from the probe's
scenario B is still open. The probe has a forward pre-hook that fetches every parameter's AccumulateGrad node at the
forward's start, and it makes one default-stream call where the test makes three.

**Predictions, GPU probe 2 (probe/gpuprobe2.py, own lease).** Four scenarios, each on a fresh model: `test` (the
test's sequence without a hook), `test-hook` (with gpuprobe's pre-hook), `one` (one default-stream call), `none`
(GraphedStep's pattern). Each phase's surviving nodes are tagged.

- `test` fails as v8 did, and `test-hook` captures (55%). The hook's fetch places every node on the forward's
  stream at its start, so the hook is the difference.
- `none` captures (90%; the probe's A).
- Wall 3-4 min, limit 8; host 5G, VRAM 4.

**Result, GPU probe 2 (job 24355, 51 s, host anon peak 2.7 GiB).** `test` captured, `test-hook` failed as v8 did,
and `one` and `none` captured. So the prediction (hook fixes) was the wrong way round, and the capture outcome is
not the finding. The tags are the finding. In `test` and `test-hook`, 95 of the 159 parameters' AccumulateGrad nodes
outlive each warm-up call, are reused by the next, and die only when that one replaces them. The surviving names
start at `cross.cross.0.kv`. In `one` and `none`, no node outlives its call. So in some sequences something holds the
last step's autograd graph until the next step: the nodes, and whatever tensors that graph keeps. Under `test-hook`
the survivors of the default-stream calls reached the capture, which is v8's failure. This is a defect to find,
not a test artefact: a held graph also holds memory between steps.

**Prediction, GPU probe 3 (gpuprobe2.py `test`, with the gc referrers of every live CUDA tensor with a grad_fn at
the first survival).** The holder is Python-visible (60%), in the cross head's chunk path. Wall 1-2 min, limit 6;
host 4G (probe 2's 2.7 GiB), VRAM 2 (probe 2's lease peaked under 0.1 GiB of its 4).

**Result, GPU probes 3-5 (jobs 24361, 24366, 24368-24373; each under 30 s of GPU work, VRAM under 0.1 GiB).**

- Probe 3 (24361): the survivors are exactly the parameters of the encoder, the tower and the cross head's keys,
  the regions upstream of the chunks. One `gc.collect` freed them.
- Probe 4 (24366): no graph breaks. The same scenarios gave other outcomes than in probe 2: `one` now held the
  default-stream nodes into the capture and failed. So the survival depends on when the cyclic collector runs.
- Probe 5 (24370, 24373: gc under DEBUG_SAVEALL after each step, regions compiled once, no reset):
  - the compiling call left 203,391 unreachable objects, among them Dynamo's tracing state (tuples, cells,
    functions, FX nodes, TensorVariables) and 6 real tensors with a grad_fn;
  - every later call left none.

The mechanism: a compile's garbage is a reference cycle that holds the call's real inputs. Compiled whole, those
inputs are batch tensors without a graph. Compiled in regions, the later regions' inputs are the earlier regions'
outputs (tokens, states, keys). Their graph keeps those regions' AccumulateGrad nodes alive until the collector
runs, on the stream the compiling call ran on. torch 2.14's capture no longer collects first
(`torch.compiler.config.force_cudagraph_gc`, off by default). A compile on the default stream, followed by a capture
before the next collection, therefore fails. The CPU probe missed it because it collected before it looked. In
training the exposure is GraphedStep's first warm-up, which compiles on the side stream. Its nodes are not on the
default stream, so it captures (probe A), but the cycle also holds that call's region outputs on the device until a
collection.

**The fix.** `casmi.cuda_graph.capture` runs `gc.collect()` before it captures: once per captured graph, and
the trainer, the bench and the tests capture through it. The replay test now warms up and captures through
`casmi.cuda_graph.eager` and `capture`, as GraphedStep does. A new GPU test in tests/test_cuda_graph.py plants a dead
cycle that holds a default-stream graph, with the collector off, and captures. Its control (probe/control.py) is the
same sequence through `torch.cuda.graph` alone.

**Predictions, GPU tests v9 (gputests9.sh, own lease; -m gpu of test_cuda_graph.py and test_inverse_fast.py):**

- The control fails at capture with the stale default-stream error (85%).
- Every test passes (80%): 5 + 1 in test_cuda_graph, 7 in test_inverse_fast.
- Wall 7-9 min (v8's file run 362 s, plus test_cuda_graph's GPU tests, ~1 min), limit 13.
- Declared host 5G (v8's anon peak 3.8 GiB x 1.25), VRAM 1 (the toy models; the probes and v8 peaked under 0.1
  GiB).

**Result, sweep (job 24257, snapshot 36663962c209): cancelled at 18:36, during W1-bm192, by capwatch on its host
cap.** Anon was 4.73 GiB against the 5G declared, with memory-full pressure at 57%
(~/.local/state/casmi/capwatch.jsonl; rss.py's sampled anon peak, 3.87 GiB, missed the spike). The cause: the
declaration was 24135's peak x 1.25, but this job also ran Inductor's compile workers on graphs up to bm192
and held a dumped batch file in memory. Its 21G VRAM declaration was also against the 20:00 rule (measured or
predicted peak x 1.25). The held batches and two W1 arms finished. Train call 0,
GiB (live at the peak from live_split.py, by component and graph):

| arm | peak allocated (model) | reserved | replay ms | cross bwd | cross fwd | tower fwd | encoder fwd | batches, state | stacks' bwd |
|---|---|---|---|---|---|---|---|---|---|
| W1-bm64 | 5.06 (6.93) | 5.93 | 80.3 | 1.68 | 1.26 | 0.92 | 0.62 | 0.76 | 0.00 |
| W1-bm128 | 9.38 (13.21) | 10.11 | 158.7 | 3.52 | 2.15 | 1.82 | 1.13 | 0.96 | 0.00 |

- The slope is 4.32 GiB per 64 batch_mols against the model's 6.3: 31% low, outside the +-15%. The intercept is
  0.74 GiB, inside 0.4-1.2.
- The mechanism prediction failed for W1. At its peak no stack re-materialises: there are no backward-graph blocks
  of the encoder or the tower, where the model put 7.9 x 128/256 = 3.95 GiB. The peak is the cross head's backward
  over its own saved set, as for any one-graph step.
- What the model got wrong for W1: it added R, the stacks re-materialised early. Without R it gives
  1.04 + 0.87 + 1.23 + 0.17 + 5.25 + 0.72 = 9.28 GiB at bm128 (measured 9.38). The cross head's saved set and
  backward, 5.67 measured against 5.97, holds.
- The stacks' forward-saved sets are 1.40-1.47x the model's F: tower 1.82 against 1.23, encoder 1.13 against 0.87
  at bm128.
- So the early re-materialisation that v2e's OOM showed (W5, budget 0.4) belongs to the checkpointed chunks. The
  likely path: a checkpointed chunk's recompute in the backward reads the encoder's tokens and the tower's states;
  the partitioner did not save them and recomputes them from the stacks; it places that recompute before the first
  chunk's recompute, the first backward node that reads it. Unchunked, the cross head's backward reads only its own
  saved set. Sweep 2 tests this on W5.

**Predictions, sweep 2 (sweep2.sh, snapshot 32e6e34d389c with the capture fix; held batches from 24257; budget
0.4).** Train call 0 peak allocated, GiB. The model is revised: W1 without R, F scaled by the measured 1.43; W5 keeps
R, per the reading above; R5 is the model plus the F correction.

| arm | bm64 | bm128 | slope per 64 |
|---|---|---|---|
| W5 | 5.9 | 11.1 | 5.2 |
| R5 | 3.9 | 6.9 | 3.0 |

- W5's peak holds the stacks' backward-graph blocks while the cross head's chunks run their backward: 1.9 (bm64) and
  3.9 GiB (bm128), +-25% (70%). If it holds none, the v2e reading is wrong, and the chunks pay for something else.
- R5's peak is in the tower's backward (60%). At the cross head's backward it holds < 0.2 GiB of the stacks'
  backward blocks (85%).
- Replay, R5 against W5 at each size: 0.92-1.08.
- Wall 8-11 min (4 cold compiles of ~2 min; the held batches load in seconds), limit 15.
- Declared host 6.5G (24257's 4.73 GiB anon at its cancel, x 1.25, plus margin; the first submit, 24379 at 5G, was
  cancelled before it started), VRAM 14 (W5-bm128's
  11.1 x 1.25), and the bench's own cap is 14.
- GPU busy will be low, ~10%: the job is 4 compiles of 2 min around ~10 s of steps. The compile needs the card for
  its first real call, and the measurement is the reason for the lease.

**Result, GPU tests v9 (job 24376, snapshot 32e6e34d389c, 115 s, host anon peak 3.7 GiB): 11 pass, 1 fails.**

- The control failed at capture as predicted. The new capture test and the 3 chunk tests pass.
- The replay test now captures, and then fails on what it was written for: under capture, a backward's gradients
  are 5.2% from its own forward's (`_replayed` 0.052, bound 1e-5; its eager-stream half passed, floor 5.8e-8).
- With a region per chunk, the one compiled chunk is called 5 times before any backward. On an eager stream each
  backward replays its own call's dropout draws. Under capture it does not. A captured training step would then
  apply gradients of other draws than its forward's.
- S1-B trains the cross head at dropout 0.1 under capture, so the per-chunk design is wrong, not merely
  unproven. This is the failure the v7 prediction named.
- Compiled whole, with the chunks' checkpoints in one graph, it passed under capture.

**Redesign: the cross head is one region.** `InverseModel._cross_head` (the keys and every chunk, each
checkpointed) is compiled alone, as the encoder and the tower are (`Regions(spec, mol, cross)`). Within it the
partitioner sees only the head: its inputs (tokens, states) are region inputs, saved as such, so the stacks it
re-materialised early compiled whole are not in its graph. Each chunk's recompute goes before that chunk's
backward, its first user. The cost against a region per chunk: every chunk's queries and pooling saved together
(0.17 X) and k+1 gradient accumulators of tokens and states (memmodel's W5 cross terms). The cross phase at full
size, by the model with the F correction: 9.67 + 1.2 + 1.78 + 0.72 = 13.4 GiB. That is now above the tower phase
(12.4).

The gc fix went to its own branch for a separate merge (cuda-graph-gc 88dc6758, cherry-picked here as 4a1c186c;
job 24422, control failing and test passing; cpujob 24425). CPU suite of the touched files after the redesign:
49 pass (cpujob 24417).

**Predictions, sweep 2 revised (sweep2.sh, a new snapshot with the one-region head; R5 is now that).** Train call 0
peak allocated, GiB:

| arm | bm64 | bm128 |
|---|---|---|
| W5 | 5.9 | 11.1 |
| R5 | 4.0 | 7.3 |

- R5's peak is in the cross head's backward (55%). There it holds < 0.2 GiB of the stacks' backward blocks (85%).
- The W5 predictions and their mechanism test stand as written above.
- Replay, R5 against W5: 0.92-1.08.
- Wall 8-11 min, limit 15; host 6.5G, VRAM 14 (W5-bm128 x 1.25).

**Predictions, GPU tests v10 (gputests9.sh on the new snapshot):** all 12 pass (75%; the replay test passed this
way compiled whole). Wall 2-4 min (v9 115 s), limit 8. Host 5G (3.7 GiB x 1.25). VRAM 6.5: job 24422 measured
test_cuda_graph's GPU tests at 5.1 GiB, which the earlier leases' "0%" readings had missed.

**Result, GPU tests v10 (job 24428, snapshot f65816a66227): stopped at its 8 min limit after 11 passes.** The 6
test_cuda_graph tests passed, and so did 5 of test_inverse_fast's 7. It was still in Inductor's backward compile,
Triton's make_ptx, as cpujob 24415's hang dump of the same test showed. That run had pulled a GPU test into a
CPU job without `-m "not gpu"`. The one-region head unrolls its chunks into one graph, so a cold compile builds
every chunk's kernels, as the whole compile did (v6's file run, 24135: 503 s). A region per chunk compiled one chunk.
So v10's prediction failed on the wall time, not on a test.

Rerun (v10b): limit 15 (v6's 503 s, plus test_cuda_graph's 40 s, plus margin), all 12 pass (75%).

**Result, sweep 2 (job 24433, snapshot f65816a66227, 768 s, host anon peak 4.1 GiB; GPU busy 9.0% of 770 s by
gpulog).** Budget 0.4 throughout. Train call 0, GiB, with live_split.py at the peak; W1 from 24257:

| arm | bm64 peak (pred) | bm128 peak (pred) | slope per 64 | replay ms 64 / 128 | at bm128's peak: cross bwd / stacks' bwd / stacks' fwd |
|---|---|---|---|---|---|
| W1 (whole, unchunked) | 5.06 (6.9) | 9.38 (13.2) | 4.32 | 80 / 159 | 3.52 (+2.15 cross fwd) / 0 / 2.95 |
| W5 (whole, 5 chunks) | 7.13 (5.9) | 11.40 (11.1) | 4.27 | 260 / 561 | 5.54 / 2.58 / 2.20 |
| R5 (regions, head one region, 5 chunks) | 5.30 (4.0) | 9.46 (7.3) | 4.16 | 331 / 449 | 5.63 / 0 / 2.82 |

- The v2e mechanism holds for W5, and only there. At W5's peak the stacks' backward-graph blocks are live during
  the cross head's backward: 2.02 GiB at bm64 (predicted 1.9), 2.58 at bm128 (predicted 3.9 +-25%, so 15% below
  the band). W1 has none.
- R5 has none either (predicted < 0.2): the regions remove the early re-materialisation.
- The chunking itself does not bound the head. In one graph the 5 checkpointed chunks' backward holds 5.6 GiB at
  bm128, as much as W1's whole head (3.52 + 2.15), in ~370 blocks, about 5 chunks' worth.
- So R5 is W1's memory to 1% at both sizes, and the slopes of all three arms agree within 4%. The R5 predictions
  failed by 30%. They assumed the chunks' recomputes run one at a time; in one graph they do not.
- Chunking costs time, heavily: W5 is 3.3-3.5x W1's replay, R5 2.8-4.1x. The recompute alone would be ~1.3x. The
  rest is not yet explained.
- What this means for the lever: chunking, as built, is the wrong lever. Compiled whole it re-materialises the
  stacks; in one region it bounds nothing; in a region per chunk it does bound the head (the v2e regional profile
  ran at full size), but breaks dropout under capture. Every form costs about 3x the step.
- Unchunked W1 extrapolates to 5.06 + 3 x 4.32 = 18.0 GiB at batch_mols 256, which is 26.2 with the 8.24 GiB store
  on the device: over the 23 GiB goal by about 3 GiB. The excess is the cross head's saved set (X, 11 GiB at full
  size).
- The levers for X that need no recompute of whole chunks:
  - the partitioner's budget, measured below;
  - packing the head's live queries (59.6% of query tokens are live);
  - saving the fp32 residual in bf16.

**Predictions, sweep 3 (sweep3.sh, bm128, unchunked).**

| arm | peak allocated GiB | replay ms |
|---|---|---|
| W1 at budget 0.2 | 8.0 (7.0-9.0) | 175 (160-200) |
| W1 at budget 0.05 | 7.0 (6.0-8.5) | 200 (170-240) |
| R1 (regions) at budget 0.4 | 9.4 +-0.3 (as W1: the regions change nothing unchunked) | 150-175 |

- If budget 0.05 reaches <= 7.2 GiB at bm128 (<= 14.4 at full size, so <= 22.7 GiB with the store) at <= 1.3x
  W1's replay, the config lever is enough, and the code change is not needed for the goal.
- Wall 7-9 min (3 cold compiles), limit 12.
- Declared host 6.5G (sweep 2's anon peak 4.1 x 1.25, and 24257's 4.73 GiB spike), VRAM 12 (W1's 9.38 x 1.25).

**State at 21:40.** Sweep 3 (job 24476, snapshot d6ee9467d3b2) is queued behind higher-priority work on a loaded
host. GPU tests v10b (24438) were cancelled before they started: the regional design's merge waits on sweep 3,
because unchunked the regions are expected to change nothing (R1). Review fixes from the red team (compile-mode
validation, region ownership, the regional profile) are in 8a17c0bd; CPU suite of the touched files: 113 pass
(cpujob 24464). GPU busy shares by gpulog:
- 24433 9.0%, 24376 1.9%, 24422 4.0%, 24428 4.9%, 24370 and 24373 0.0%, 24257 0.0% of its 140 s sampled;
- 24256, 24343, 24323 and 24355-24366: no per-job samples.

**Result, sweep 3 (job 24476, snapshot d6ee9467d3b2, 335 s, host anon peak 3.4 GiB, VRAM peak 15.4 GiB against 12
declared (128%); GPU busy 8.9% of 340 s by gpulog).** bm128, unchunked, train call 0:

| arm | peak allocated GiB (pred) | reserved | replay ms (pred) |
|---|---|---|---|
| W1 at budget 0.4 (24257, for reference) | 9.38 | 10.11 | 159 |
| W1 at budget 0.2 | 11.43 (8.0) | 12.29 | 337 (175) |
| W1 at budget 0.05 | 12.36 (7.0) | 13.58 | 832 (200) |
| R1 (regions) at budget 0.4 | 9.57 (9.4 +-0.3) | 11.18 | 797 (150-175) |

- The budget lever fails in the wrong direction. Below 0.4, the partitioner's peak rises, by 2.0 GiB at 0.2 and
  3.0 at 0.05, and the step slows 2-5x. Its recompute materialises more at once than the saved set it replaces.
  The prediction failed. Budget 0.05 does not meet the goal.
- R1 holds W1's memory to 2%, as predicted: unchunked, the regions change nothing.
- The replay times of this job are not comparable with 24257's. The card was shared: the lease's VRAM peak
  of 15.4 GiB is above this process's 13.6 reserved. The chunked arms' ~3x in sweep 2 came from one job and
  stands; R1's 797 ms against W1's 159 needs a quiet card before anything is read from it.

## Conclusion (bagfast3)

S1-B's cond step does not fit the goal by any lever tried. At batch_mols 256 every configuration's step peak
extrapolates to 18.0 GiB or more, or 26.2 with the 8.24 GiB store on the device, against <= 23 reserved.

What each lever bought, at bm128 against W1 (9.38 GiB, 159 ms):

| lever | memory | time | why |
|---|---|---|---|
| cross head in 5 checkpointed chunks, whole graph (W5) | +2.0 GiB | 3.5x | the partitioner re-materialises both stacks before the first chunk's recompute (2.6 GiB live there) |
| the same in regions, head one region (R5) | +0.1 | 2.8x | no early re-materialisation, but in one graph the chunks' backward holds all 5 at once (5.6 GiB) |
| a region per chunk (the first regional design) | not measured in the sweep (the v2e regional profile ran at full size, uncaptured) | | gives wrong gradients under CUDA graph capture with dropout (24376: 5.2% from its own forward's) |
| regions, unchunked (R1) | +0.2 | not comparable | nothing to remove: W1 has no early re-materialisation |
| activation budget 0.2 / 0.05 | +2.0 / +3.0 | 2.1x / 5.2x | more recompute, materialised together |

The memory model, as it stands after the sweeps:

peak = intercept 0.74 + per 64 batch_mols 4.3 GiB.

At the peak the cross head's backward and saved set are 5.67 GiB at bm128 (X, 14848 B per query token, holds to
5%). The stacks' forward-saved sets are 1.4-1.47x the first model's F. The early re-materialisation R exists only in
the chunked whole graph. The first model's error was to put R in every whole-graph arm. Corrected, it explains W1 to
1% and W5 to 2-4%.

The remaining lever is the cross head's saved set itself: packing its live queries (59.6% of query tokens) and
keeping its fp32 residual in bf16. Not started, by the lead's decision (no make-fast work on the S1-B bag model
without a named hypothesis).

What this record leaves as fact for main:
- the memory model and its measured terms;
- that the chunks, the budget and the regions are not levers for this step;
- the capture defect, merged separately (cuda-graph-gc 88dc6758).

The regional code on inverse-fast (a226e44c .. 8a17c0bd) is not proposed for main. It buys nothing unchunked
(R1), and chunked it buys nothing over W1.

Not run, by the lead's decision: the full-size after jobs (step, pipeline, parity) and the GPU tests of the
one-region head (v10b, 24438, cancelled before it started). S1-B's configs keep `cross_chunks` unset (genrank's
note).
