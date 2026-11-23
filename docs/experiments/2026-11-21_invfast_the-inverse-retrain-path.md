---
date: 2026-11-21
line: invfast
arm: the-inverse-retrain-path
status: unknown
result: unknown
---
## 2026-11-21: invfast, the inverse retrain path (agent invfast; code `src/casmi/inverse/{store,collate}.py`, `src/casmi/kernels/fragment_match.py`; scratch `data/tmp/invfast/`)

Status: phase A (data path) implemented and measured once (mlq 22682); not merged. Baseline (lead, common.md "A price is a performance
claim"): about 30 GPU-min (2,653 GPU-s) per arm, plus 4k CPU-s and a 37.5 GB spool per arm. Main's trainer had no
staged path.

Phase A replaces the DataLoader's host collation with content-keyed batch stores, built once on the CPU and shared
by every arm whose batches have the same contents. The device collator assembles each batch on the GPU, byte for
byte the batch of `InverseShape.collate` (the CPU parity tests in `tests/test_inverse_collate.py`; the Triton fragment
matcher is bit-exact against numba, ties included). Phase B (step kernels) is separate.

**Predictions, written before the measurement** (S0 of inverse2: inverse-prepared-v2 config, 1,027 steps/epoch):
- Store build: one-time, about 25-40 CPU-min at 4 workers for S0. S1 reads the same parts (it differs only in
  domain dropout and the served domain), as do other arms with the same split and sampled kinds. Size about 13 GB:
  spectra 4.2 GB, formula decoys 7.5 GB (4.4 GB of it fragment masks), the rest small.
- Per arm: no spool and no per-arm CPU staging.
- Pipeline wall per step within 5% of the step on resident batches: collation runs on a side stream, two batches
  in flight, at about 10-20 ms of GPU work against a step of about 300+ ms.
- Host CPU per step at most about 20 ms: planning, plus host annotation of slots whose formula is not the spectrum's.
- GPU-s per 1k steps is therefore set by the step itself, about 330-380. Phase A is not expected to cut an arm's
  GPU-s much below 2,653 if that figure was mostly step time. Its gain is removing the 4k CPU-s and 37.5 GB per arm,
  and the GPU stalls when the host is loaded. Cutting GPU-s is phase B.
- Peak GPU memory: the step's peak plus about 13 GB of resident stores. If that exceeds the card,
  `spectra_on_host` moves 4.2 GB to pinned host memory, the only switch kept by design.

**Measured** (mlq 22682, `python -m casmi.inverse.bench pipeline --set spectra_on_host=true --batches 200`, S0 config,
log `data/tmp/invfast/bench-s0-pipeline-hostspec.log`; one run, no repeat):
- Store build: 898 CPU-s scoped (prediction 25-40 CPU-min: under it), 11.7 min wall at 4 workers, 9.8 GB host peak.
  Size 13.4 GB (prediction about 13: hit): spectra 4.45 GB, mols1 8.0 GB (f_lo 4.36 GB), the rest under 1 GB.
- Memory: with spectra on the device the run OOMed at CUDA-graph capture (mlq 22676: 14.18 GiB at rest, a train call
  peaks at 26.2 GiB allocated, 27.2 reserved on a 31.4 GiB card). With `spectra_on_host=true` it fits: peak 22.33 GiB
  allocated, 23.80 reserved, evaluation capture included. The prediction (step peak plus about 13 GB) was right in
  kind; it does not fit with device spectra, so `spectra_on_host` must become the default or fragments must move.
- Step: 183.7 ms replay alone, 184.5 ms with the batch copy (prediction 300+: the step is faster than assumed).
- Pipeline: 203.9 ms/step wall, 11% over replay (prediction within 5%: miss). 204 GPU-s per 1k steps (prediction
  330-380: lower, because the step is). An arm of 7 epochs x 1,026 steps is about 1,470 GPU-s of steps, plus
  evaluation and 44 s of warm-up and capture, against the 2,653 baseline; the arm total is not measured.
- Host CPU: 147.7 ms/step summed over all threads (prediction at most about 20: large miss, unexplained). Not yet
  split between planning, host annotation, and driver/sync threads; it is the likely cause of the 20 ms wall gap.


**The host-CPU miss: hypothesis and A/B, predictions written before it ran** (mlq 22718, snapshot b16a96065b6e,
S1-A config, `data/tmp/invfast/profile_job.sh`; log `.snap/logs/invfast-hostcpu.log`):
- Hypothesis: the 147.7 ms/step is mostly the main thread spinning in the upload ring's `torch.cuda.Event`
  synchronize, which defaults to non-blocking (a busy wait). Real planning is about 40-60 ms. The upload event now
  blocks (`blocking=True`).
- Arms:
  - collate mode: device ms/batch of collation, for the 11% wall gap;
  - pipeline with every Event forced to spin (`data/tmp/invfast/spin_bench.py`), the old behaviour;
  - pipeline as committed, under py-spy (`--nonblocking --threads --idle`), with page faults per step (spectra
    are now memory-mapped, `spectra_on_host` the default).
- Predictions:
  - spin arm: about 140-150 ms/step host CPU;
  - blocking arm: about 40-60 ms of main-thread CPU, wall unchanged;
  - collation: 10-20 ms device per batch;
  - about 0 major faults and a few hundred minor faults per step.
  If blocking does not cut the CPU figure, the spin hypothesis is wrong.
- Store rebuilds since (split- and key-dependent parts only):
  - novel-z splits: mols2 and mols3, 2.6 GB anon;
  - the spectrum key now digests the adducts' parsed values (red-team finding): 384 worker CPU-s, 9.2 GB anon at 4
    workers.
  - The first full build after streaming peaked at 7.7 GB anon against a predicted 5.5 GB. The miss: I left out the
    workers' RSS (1.1-2.9 GB each).

**Measured** (mlq 22764, the same A/B rerun on snapshot fe577487373b after 22718 failed at startup on a bare python;
log `.snap/logs/invfast-hostcpu.log`, py-spy raw `data/tmp/invfast/profile/pipeline-block.raw`; one run per arm):
- collation: 59.3 ms device per batch on the collation stream (prediction 10-20: miss, 3-6x). It overlaps the step.
- spin arm: 199.5 ms/step wall, 160.3 ms/step host CPU, 160.0 of it on the main thread (prediction 140-150: close).
  Main-thread wall per step: plan 25.7 ms, collator.plan 29.5, issue 141.1, step 0.4. Replay alone 194.2 ms.
- blocking arm, under py-spy at 50 Hz: 198.5 ms/step wall, 171.2 ms/step host CPU, 170.6 on the main thread
  (prediction 40-60: large miss). Main-thread wall: plan 22.0, collator.plan 23.4, issue 149.8. Replay 191.9 ms.
- Page faults: 23.2 (spin) and 38.2 (blocking) major per step (prediction about 0: miss, though small next to the
  311 ms and 1,163 faults per batch of unannounced planning).
- Verdict: the spin hypothesis is wrong. Blocking the upload event did not cut the CPU figure. The pipeline is 2.7-3.4%
  over replay, so the GPU is close to saturated. What remains is the main thread's 140-150 ms per step inside issue.
- Where issue spends it: py-spy puts 1,398 of issue's 1,497 main-thread samples, 93%, on one line, the first
  statement of `DeviceCollator._graphs` (`v["g_kind"][base] = 1`, collate.py:703). It is the first indexed write
  after the upload and the spectrum, annotation and fingerprint stages. Python frames only, so the C-level wait is
  not seen. The wall time it takes, about the step minus the host's own work, says the main thread is waiting for
  the GPU there while burning CPU, not doing work. The upload event, the obvious wait, sits elsewhere and is now
  blocking. Candidates: a synchronizing op inside the indexed write, a caching-allocator free (cudaFree syncs the
  device), or a full launch queue (the driver spins whatever the event flags). Diagnostic queued: mlq 22777
  (`data/tmp/invfast/sync_job.sh`): issue under `torch.cuda.set_sync_debug_mode("warn")`, the allocator's
  device-free and retry counts, and py-spy with native frames.

**S1-A, phase A's timed arm and merge gate** (mlq 22728 after 22718, snapshot ecc2a3ea57a9; config
`data/tmp/invfast/s1-a/config.json`: inverse's novel-z S1-A, `select=val_mix_mrr`, EMA selection at epochs 5 and 7):
- Prediction: about 7.2k steps at 0.19-0.20 s, so about 24 GPU-min of steps plus two EMA evaluations and about 1 min
  of warm-up, about 27 GPU-min in total.
- Parity read by inverse: np113 and e180 joint_mean within ±.02 of f844f216's.

**Host copies in the inverse stores (AUDIT 2026-11-21, assignment 3; 64d4ba0c), measured under cpujob:**
- Trainer store start, S1-A config, onto the meta device (`data/tmp/invfast/store_start_probe.py`; old code from
  snapshot 7d963b7afddf vs new): peak anon 6.59 → 2.36 GB (−4.2; the audit predicted −4.9). MoleculeStore had
  concatenated every part's maps on the host before its upload; f_lo alone is 4.85 GB.
- Spectrum part build, S1-A recipe, 4 workers, streamed (`data/tmp/invfast/spectrum_build_probe.py`): peak anon
  5.41 GB, 168 s wall, 405 worker CPU-s, largest worker 1.54 GB. The earlier spectrum-only rebuild (whole-array path)
  peaked at 9.2 GB, so −3.8 against the audit's predicted −6.5. Every array is identical to the live part
  spectra-3568efedfe5270271ac5.
- GPU memory per trainer (bench 22764, before this fix): peak allocated 22.40 GiB, reserved 23.89. Allocator cache is
  about 1.5 GiB. About 10.2 GiB stays allocated between steps, of which about 8.2 GiB is the molecule store (fp 2.1,
  g_data 1.0, fragments 5.8). Two trainers need about 36 GiB even with a shared store, so one per card.

## 2026-11-22: S1-A measured; selection over every epoch; chain rechained; contention-robust sync A/B

**S1-A (mlq 22902, snapshot 4947fe1a7a1c), measured:** 6,685 steps in 1,486 s of run wall (2,036 s minus 550 s of
admission wait; prediction about 27 GPU-min: met). Host anon peak 5.1 GiB (declared 9), VRAM peak 23.9 GiB. EMA
val_mix_mrr by epoch 1..7: .7062 .7507 .7701 .7892 .7838 .7840 .7811. Selected .7838 at epoch 5 (window [5, 7]). The
peak, epoch 4, lay outside the window, and its weights weren't saved (only ema-step4775/6685), so S1-A's selection lost
.005. Not rerun (lead). The parity read (phase-A merge gate) is with inverse.

**Selection rule (lead, 2026-11-22): no window.** Every arm from now on selects over every evaluated epoch:
`ema_selection_epochs` = 1..epochs and `ema_eval_epochs` empty, so each epoch's EMA is a candidate and is saved as
ema-step*.pt. Applied to W2/W8/NC/MP, S1-P, S1-PF and S1-APF (b0/b1 already were 1..3). S1-A's [5, 7] stays as the
record of what ran. The trainer has no window of its own: the windows lived only in configs. For a comparison with
S1-A, read the max of its logged curve (.7892), not its selected .7838. Cost: about +1 GPU-min for each extra eval
and +150 MB for each extra checkpoint.

**Rechain:** b0/b1/S1-P/S1-APF no longer wait on the exclusive diagnostic. They are now 22962/22963/22964 and
22965 (held, after b0+b1). W2/W8/NC/MP are 22951-22954, redeclared from S1-A's measurement (6.5G, MP 7G; VRAM 24).
All at max-parallel 8.

**Sync A/B, contention-robust (mlq 22966; replaces 22903, which needed an exclusive window):** `data/tmp/invfast/
sync_ab.sh`, read by `sync_ab_read.py`. The S1-A pipeline bench, 200 batches, spin (default auto) vs blocking-sync
scheduling, one fresh process per arm in ABBA order on a shared card. pipeline / replay-alone (same process,
adjacent windows) normalises for the card's other load.
- Prediction: blocking host CPU 40-60 ms/step against spin's about 160 (22764: 160.3), a ratio of .25-.40;
  wall/replay ratio, blocking over spin, at most 1.01. If both hold, the flag ships in train and bench (lead-approved).
- Prediction (anon): cgroup anon minus the main process's about 0 under the 64d4ba0c fix, so the 5 GiB of "GPU-side
  host anon" in 22764 was the pre-fix store concatenation. Main-process anon peak about 5 GiB, as S1-A's.
- The sync-debug and native py-spy arms run only if blocking fails: they name the wait to fix in the collator.

## 2026-11-22 (later): selection evaluates raw and EMA at every evaluated epoch (850bc74c); chain on snapshot 9159bc384b9b
- Correction to the section above: epoch selection now also evaluates the raw weights, and ema_eval_epochs are
  selected too (lead, from inverse5's check). Each evaluation keeps raw-step*.pt and ema-step*.pt, and best.pt is the
  best of all of them. A 7-epoch arm therefore writes about 2.1 GB of candidates and runs about 7 more evals than
  S1-A. The mode without ema_selection_epochs is unchanged (reviewed).
- Snapshot 9159bc384b9b is built from branch invfast-sel c4618e2f: S1-A's code (2e271c19) plus this commit only, so
  training stays S1-A's. Jobs: b0 22973, b1 22974, S1-P 22975, S1-APF 22976 (held), W2/W8/NC/MP 22977-22980.
- Known limits, unchanged: the cull-reach guard refuses 8+ evaluations at cull_warmup + cull_patience = 8. If
  keep_best writes best.pt and the job crashes before last.pt is saved, the resume refuses.

## 2026-11-22: b0/b1 fold gate FAILS; S1-APF (23014) cancelled
- Selected (oof_mix_mrr, best of raw and EMA at epochs 1-3): b0 raw step 1431 at .1922; b1 raw step 1434 at .1973. Both
  were still rising at epoch 3. fit / val / oof mix MRR: b0 .273 / .264 / .192, b1 .268 / .269 / .197.
- oof_lib MRR, b0: msdial .611, massbank .478, gnps .448, spectraverse .342, riken .224, mona .193, pluskal_ms2 .187,
  **enveda-180 .144**. b1: spectraverse .549, msdial .524, gnps .452, massbank .374, riken .348, mona .261,
  pluskal_ms2 .222, **enveda-180 .140**. val_lib has enveda-180 lowest as well (.149 / .157).
- Gate (Enveda-180's oof MRR clearly above the other libraries'): it fails, with Enveda-180 the lowest for both priors.
  By the registered rule S1-APF doesn't run: 23014 is cancelled. The (library, domain) × fingerprint prior predicts
  Enveda-180's structures less than any other library's. On this read there's no Enveda-specific prior for PF to remove.
  One thing that limits the read: per-library MRR also depends on each library's candidate sets and structure
  overlap, which I haven't controlled for.
- Sources absent from a prior's fit (the lead's question): b_k's source embedding is nn.Embedding at N(0, 1) with no
  weight decay. I rebuilt the seeded init and found 76 of b0's 96 (library, domain) rows exactly at init, and 77 of
  b1's. All "unknown" rows are untouched, as is every Enveda-180 domain except timstof. b1 also lacks gnps/itft,
  which b0 fitted. Even the fitted rows moved only about 2% from init: the library codes are effectively fixed random
  64-d vectors, and h(m) does the learning. So for a source b_k never saw, b = <random code of the same norm (8.0
  against 7.5), h(m)>: a random offset of a fitted source's scale, not zero. In S1-PF that would hit training spectra
  whose (library, domain) is fitted by only one fold (gnps/itft). Board queries are scored by s alone, so b never
  reaches them. If PF comes back, the unfitted rows should give zero: zero-init the table, or mask unfitted rows to 0.
- Probe: data/tmp/invfast/prior_unfitted_rows.py (CPU, from the checkpoints). prior_calibration.py was not run: with
  S1-APF cancelled, its standardisation question is moot.

## 2026-11-22: 22975 (S1-P) stalled under memory.high throttling, not a deadlock; resubmitted on b541074be1f3
- Cause: I declared 6.5G from S1-A's warm-cache anon (5.1 GiB). The snapshot's gpuscope set MemoryHigh at 80% of
  that, 5.2 GiB, and it counts page cache. A cold compile (S1-P's physics conditioning means new graphs) needs about
  6 GiB with hot file pages. 22975's scope peaked at 5.36 GiB (anon 3.81, file 1.40) and stayed pinned there.
  Reproduced in 22991 arm A (cold private cache, 2 compile workers): memory.current 5.65 GB over high 5.58 GB, 2.16M
  high events, memory pressure "full" at 14.6%. Raising MemoryHigh at runtime let the stalled train-step compile finish
  within about a minute, and then steps ran at S1-A's rate (188 ms). Cold-compile anon peak 4.79 GiB, scope peak
  6.2 GiB with cache. The unthrottled cold-compile time is not separable from this run. Warm-cache warm-up and capture
  takes 11-17 s (22966).
- Fixes: main's gpuscope (MemoryHigh 5% below the cap), trainers declared at 7G (MP 7.5G), a stall dump in the trainer
  (CASMI_STALL_DUMP, 600 s under mlq, re-armed at each step and evaluation), and arm A's cold-compiled graphs merged
  into the shared inductor cache.
- Resubmitted on snapshot b541074be1f3 (invfast-sel 69c18ccc = S1-A's code plus selection, stall dump, gpuscope fix,
  blocking sync, reference cull): GPU tests 23012, S1-P 23013, W2/W8/NC/MP 23015-23018 (cull against inverse2-s1-a at
  .015 from epoch 2).
- Prediction (S1-P 23013): warm-up and capture at most 90 s (warm cache); first logged line (eval step 955) within
  8 min of admission; total run about 30 min. No memory.high events beyond the start.

## 2026-11-22: portfolio cut; regional compile priced
- The lead cut W2/W8/NC/MP (23041-23044, about 110 GPU-min for an expected +.002 on the board). S1-P stays as 23040
  (np113 +.04 bears on the domain-gap hypothesis), and its read splits np113 from e180.
- GPU tests 23012 failed 1 of 33: main's staging-reuse test read `batch.staging` before the first load, which is
  where invfast (8e784c93) makes it. Test-only fix 7091a51a; rerun 23045.
- Regional compile, priced on S1-A's train step (bench step, 200 steps, snapshot b541074be1f3; 8 TransformerBlocks:
  6 spectrum, 2 cross). Each arm cold (empty private cache) then warm, ABC CBA (data/tmp/invfast/regional_job.sh,
  regional_bench.py). The arms: full (as now); module (the outer forward eager, each block compiled alone); nested
  (whole-model compile, blocks as torch.compiler.nested_compile_region).
- Prediction: full's cold start to its first replayable step is 200 s [100, 420]. module's cold start is 0.6x full's
  [0.35, 0.9] and nested's 0.75x [0.45, 1.05]; nested fails outright with p = .25. Warm starts take 20-60 s each.
  Step time (copy + replay, pairs normalised): module +4% [0, +10], nested +1% [-2, +4].
- Decision rule: adopt a variant only if its cold saving times the share of jobs that start cold (about half) is more
  than its step cost over a 6,685-step run. Each 1% of step time is about 15 s a run.

## 2026-11-22: S1-P (23088) measured; GPU tests pass
- GPU tests 23175 (snapshot 5b77382eb783, invfast fc77d019): 31 passed, 2 skipped. 23087 had failed at exec because
  the command used a relative `.venv/bin/python`, and snapshots have no .venv. The command is mine, from 23045.
- S1-P on b541074be1f3 (S1-A's code; condition "physics", no library or domain embeddings), run dir
  runs/inverse/inverse2-s1-p, best.pt = EMA .7750.
  - Against its prediction: the first logged eval (step 955) came 4.3 min after start (predicted at most 8). The run
    took 1,461 s, 24.4 min (predicted about 30). Anon peak 5.1 GiB, memory.peak 7.6 GiB with page cache, 12,535
    reclaims at MemoryHigh (no stall). VRAM 24.1 G, as S1-A's (bench 22966: peak allocated 22.40 GiB).
  - Val, best over every epoch (raw and EMA), against S1-A: mix .7750 against .7892, -.014 (against S1-A's selected
    .7838, -.009). By library: enveda-180 -.005, gnps -.011, mona -.014, pluskal -.021, riken -.028, spectraverse
    -.031, massbank -.037. msdial is +.112, but on a tiny set (its fit MRR is exactly .25), so it carries no weight.
  - Taking away library and domain conditioning costs .005 to .037 on every in-distribution library. The registered
    reads (np113 +.04 [-.02, +.10], e180 -.03 [-.06, .00]) are inverse's pack read and are still pending. Val e180's
    -.005 sits inside the e180 interval.

## 2026-11-22: phase-A merge blocked on a main conflict
- Main moved 207 commits past fc77d019. The merge conflicts in train.py, cuda_graph.py, provenance.py,
  test_inverse_lists and test_inverse_loader. The cause is bench's staged batches (1fd8303a, 368dc21c), built on the
  DataLoader path that device collation replaced, and their EMA-only selection (staged_ema_epochs), which overlaps
  epoch selection. I aborted the merge. The open question for bench: are staged inputs for loader speed, or for
  bit-exact refit replay? On this path the pipeline is 185 ms/step against 184 for replay alone (22966), so speed
  can gain at most about 0.5%. If speed, retire them on the contrastive path. If replay, port them.
