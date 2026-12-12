---
date: 2026-12-11
line: v33
arm: response-physics
status: completed
topics: forward-model, neural-ranker, training-recipe, compute-infra
result: "FoldA v10 exported 1,475,125 observed ions on 33,700 development acquisitions in 45.53 scoring seconds. Matched transfer 355,434 ions in 13.23 seconds. All file hashes, repeated global scores and 7,675 duplicate slots verified. No score read."
---

## 2026-12-11 · Independent FoldA response features

[Directional ion training](2026-12-11_v33_ion-direction.md) measured .67146 single on 261 near pairs, with the equal one-cut subset still at .50798. [Reciprocal scoring](2026-12-11_v33_reciprocal-score.md) shows Forward identified both directions in 21/35 supported development pairs. The new learned response model can compare physical support and disagreement at each ion, including cases in which two candidate structures match the same mass but the Forward distributions differ. This export itself has no accuracy read.

Bind the frozen development roster d1911516, signed fold-1 observations and excluded-fold [0,1] Forward-v10 stage-one EMA be0e1c8a. Use the mapped molecule store as the paired study did, no alternative cache or new fragmentation. No target construction, alternative spectrum features, reserved owners or panel. Each call scores one acquisition per pair against ordered columns x and y. Reuse the molecule columns for the next call, reading its own spectrum separately. Preserve the entire packed scan for Forward, then select exactly the study's measured ions, keeping stable weight ties and repeated m/z. Predict 16,850 pairs, 33,700 independent queries, 67,400 likelihoods, 1,475,125 observed rows and five zero-length observed scans. Missing predictions receive an explicit flag and zero log residual. Finite float32 outputs at data/tmp/v34_physics_20261211/obs.npy [1475125,2,16] and global.npy [33700,2,4], with a receipt binding the files, axes, data and code. No fit or grade uses this exporter.

### 2026-12-11 · Before computation

CPU geometry and alignment study through cpujob, 4G cap, 2 CPUs, 61s. Minimum one read of the 33,700 scans, sparse offset reads for 33,700 rows, .6 GiB runtime and ~3 CPU-s. Forecast ~10–22 CPU-s, .9 GiB anonymous and 2.8 GiB RSS with sparse maps. Targeted synthetic and frozen-checkpoint CPU fixtures separately, 3G/2 CPUs/52s, ~5 CPU-s/.65 GiB floor, 9–23 CPU-s, 1.3 GiB RSS. CPU only. The analytic GPU work is exactly one Forward evaluation per structure-acquisition, 67,400 instances and one shared molecule gather per pair. A1 memory, score thresholds, supervision and targets never enter the physical estimates. Based on [training export](2026-12-11_v33_training-slates.md) and [Pass-1 I/O](2026-12-11_v33_pass1-io.md), project ~12–20 busy GPU-s minimum, 40–95 GPU lease seconds with bounded host preparation, 25–85 CPU-s (.024 CPU-h), minimum .85 GiB host plus CUDA runtime and concurrent buffers. Expect 2–3.4 GiB anonymous and 4–5 GiB RSS, ~6–8 GiB VRAM. GPU launch by lead only after CPU geometry.

### 2026-12-11 · Bound preparation and CPU proof

36672 measured 33,700 scans, 3,551,541 original packed peaks, 1,475,125 selected observed peaks and five empty selections. Exact equality with response input q.npy and off.npy under the cd481f51 projection. Source slots digest 651ae1c6 and selected masses digest 7cca6ac4. 16,508,115 fragments, 7,907,408 formula entries and 35 existing two-cut records among 33,700 graphs. CPU 3.56 s, RSS 2.05 GiB, .58 GB anonymous, 2.22 GB with page cache. [The reader](../../scripts/v33/response_physics_inputs.py) does not compute or load co-detection targets.

36686 passed four [synthetic cases](../../tests/test_v33_response_physics.py) and the same independent-call proof with four real scans and the pinned FoldA EMA on CPU. The measured-only features including all four global values matched independent calls exactly both for original and reversed acquisition order. Wall 18 s, .83 GB anonymous, 1.49 GB with page cache. The temporary real-data fixture consumed 876 MB including model and mappings and is excluded from the routine unit suite.

Use [the exporter](../../scripts/v33/response_physics.py) on 139 paired batches of at most 119,995 fragments, each evaluated separately on both sides, 278 Forward calls. Two workers for bounded CPU preparation only. Registered launch request for the lead is 6G host, 3 CPUs, 10 GiB VRAM, 138 s limit allowing for page and compile variance. The first four channels represent a match, signal posterior, clipped log odds and log density. The next four hold predicted intensity after detection normalization, its log, a missing flag and the protected observed weight. The six Forward posterior channels are normalized density lift, log-intensity residual, water-loss support, extended neutral-loss support, expected cuts divided by three, and edge entropy. The last two repeat observed and bilateral likelihoods for that query alone. The global array includes these two in reverse order, unmatched mass and the smooth log absence term.

```bash
mlq submit --json --name casmi-v34-response-physics --cwd "$PWD" --priority 2 \
  --memory 6G --cpus 3 --vram 10G --time-limit 138s \
  --env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus \
  -- "$PWD/scripts/host/gpuscope" --mem 6G --vram 10 --time-limit 138s -- \
  env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PWD/.venv/bin/python" -m scripts.v33.response_physics
```

### 2026-12-11 · Transfer projection registration

Use the same physical estimates on the [signed Direct adapter](2026-12-11_v33_response-transfer.md) receipt 0165946e, exactly 9,212 unlabeled single-scan votes and 355,434 observed rows, preserving both candidate slots on every vote. Never read judge.npz or conditions derived from it, never infer on any reserved questions. The [transfer judge](2026-12-11_v33_response-transfer.md) separately checks ancestral exclusions including FoldA exposure. The presence of physical data is not an eligibility decision. Publish data/tmp/v34_physics_transfer_20261211/obs.npy [355434,2,16], global.npy [9212,2,4] and a hash receipt. Independent API from the CPU proof, using the same source code and checkpoint as 36695.

One CPU-only alignment and fixture check via cpujob, 3G / 2 CPUs / 39 s, 3 CPU-s/.5 GiB floor for projection and fixture, estimate 6–13 CPU-s and 1.2 GiB RSS. Floor at most 18,424 evaluations of a single graph on a single acquisition, reusing grouped graph and scan slots. Estimate ~5 GPU-s minimum, 15–40 GPU-s including import, CPU packing and shape warmup, 10–34 CPU-s (.01 CPU-h), .85 GiB host plus CUDA runtime to at most ~3 GiB anonymous and ~3.8 GiB RSS, 5–8 GiB VRAM. Lead request 5G host, 3 CPUs, 10 GiB VRAM, 79s limit for resource contention and shape tails.

### 2026-12-11 · GPU read and adapter fixture

36695 produced [the physical features](../../data/tmp/v34_physics_20261211/receipt.json) SHA-256 8472ea66bd84962fc88bfa16b485270fb37f37b0f62ad30c49810070eb83549f. Loading 2.49 s, score and extraction 45.53 s. 32.58 CPU-s, 3.62 GiB peak RSS, 2.39 GiB peak anonymous, 4.88 GiB including page cache. CUDA peak 2.69 GiB allocated and 3.46 GiB reserved. 36714 verified both output file hashes, finite dtype and shape, missing prediction flags and every broadcast likelihood against global.npy. Predicted intensity is missing on 24.10% of both graph columns across all observed peaks.

The adapter's repeated-graph, repeated-scan and zero-length fixture passed. The temporary adapter input check in the same test process failed closed on its isolated pytest cache. Keep isolation and re-run the real projection check as a standalone CPU job using the normal mapped source. Same CPU-only 3G 2 CPUs / 39s allocation, ~3–8 CPU-s (2s imports and hash floor), .6–1.5 GiB peak.

### 2026-12-11 · Bind transfer to the training scorer

36716 aligned both original columns and their context for all 355,434 observed rows. 3.07 CPU-s, .99 GiB peak RSS, .52 GB anonymous. [The adapter](../../scripts/v33/response_physics_transfer.py) packs 10,749 distinct graph-scan keys from 18,424 positions. The two-column interface requires one discarded duplicate at the end of 853 odd-width groups. This leaves 11,602 scored slots, 222,094 compact observed rows, and 10,571,123 fragments before within-batch graph deduplication, spread across 90 blocks. 36722 stopped before model loading because 10b4188d7 changed the joint scorer after the CPU proof. Keep the same physical object and validate its bytes. The detached source 12ab76b29 matches all three training source hashes for joint scoring, buffer layout and host gather.

Repeat the adapter from main with CASMI_SRC="$PWD/.worktrees/v34-physics-bound/src" and PYTHONPATH="$PWD/.worktrees/v34-physics-bound/src:$PWD" in the inner command. Given the measured 2.69 GiB allocated, 3.46 GiB reserved and 2.39 GiB anonymous on 36695, declare 5G host, 6 GiB VRAM, 3 CPUs and 79 s. After publishing, verify the file hashes, all slot and repeated vote identities, exact global broadcast, finite values and dimensions in one CPU check. Estimate 3–9 CPU-s, ~1.1 GiB RSS vs .5 GiB imports and one read, 3G/2 CPUs/39s.

### 2026-12-11 · Transfer and independent output verification

36736 published [the transfer features](../../data/tmp/v34_physics_transfer_20261211/receipt.json) SHA-256 8e8652b29982bac24e0511f31ff5a4c8c1a9753d97771979dc1d526901708672 with 9,212 ordered votes, 355,434 observed ions. 13.23 s scoring, 14.05 CPU-s, peak RSS 3.28 GiB, 2.28 GiB anonymous and 4.10 GiB including file pages. CUDA 1.98 GiB allocated and 2.85 GiB reserved. 36741 ran [the independent output verifier](../../scripts/v33/response_physics_check.py) in 2.65 CPU-s at 1.04 GiB RSS, .49 GB peak anonymous. All output and receipt digests, finite entries, channel names, missing flags and every per-ion broadcast likelihood in both studies matched. Every repeated transfer graph on a scan (7,675 slots) had identical global scores and every ion channel across duplicate votes. No grades or target construction. Any use for transfer comparisons still requires the independent exposure and eligibility checks.

The training files total 189,898,378 bytes including the receipt, the transfer files 45,792,706 bytes. The original training root and physical transfer root stay immutable. Reuse those files for model ablations. Retain .worktrees/v34-physics-bound at 12ab76b29 as the exact scoring import tree for independent replication.
