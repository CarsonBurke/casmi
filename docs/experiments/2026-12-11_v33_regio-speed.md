---
date: 2026-12-11
line: v33
arm: regio-speed
status: completed
topics: speed, kaggle-serving
result: "1.49× CPU on six move edits for 80 proxy seeds in 16 fold-1 bags with all 1,498 ordered products identical. Saves 3.7 ms per proxy bag. Excludes learned scoring, keying and other C3 routes."
---

## 2026-12-11: regio-speed (v33)

Training-slates job 36148 spent 58.333 s of 447.021 s in non-IsoRefine C3 across 96 queries. The stage-key-reuse run already identifies a training-only proxy for CPU profiling. The six move edits on each of five pass-one seeds currently parse the same SMILES and repeatedly walk the whole graph. I predict at least a 1.4× CPU reduction for generating these products with the exact same per-seed, per-edit sorted SMILES. Any mismatch fails. This test isolates editing and does not measure retrieval, scoring, identities, or absolute export time.

Compare 6ea2fd4b5's apply_edit in EDITS order against one parse, terminal pattern boundaries, and per-query reuse of reattachment on identical canonical stripped SMILES. Run ABBA on each of 16 bags (ordinals 16,48,…,496) in the same fold-1 train shard 0000 as stage-key-reuse. Use the first five non-generated slots in retained order as seed proxies, without model pass-one logits, targets, panels, or hidden data. Emit ordered SHA256, CPU and wall, RSS and queue peaks from scripts/v33/profile_regio.py. Read the shard once, warm each path once on a synthetic structure and process serially with one worker.

Cost forecast for the profile is 8–45 CPU-s (≤.013 CPU-h), 0 GPU-s, ~.8 GiB RSS. The working floor is ~3 CPU-s of RDKit operations to sanitize and serialize each actual product and ~.5 GiB resident imports plus one 38 MB shard. Tests forecast 5–14 CPU-s with an import floor ~2 CPU-s, .9 GiB RSS (~.5 GiB imports). CPUjob caps 3 GiB, two CPUs, 95 s for profiling and 52 s for tests.

## 2026-12-11 measurement

CPUjob 36488 ran `python -m scripts.v33.profile_regio ../..` from the isolated worktree on the registered shard (SHA256 pinned in script). Ordered seed and product digest 3d172cf31797182d84a223b8db8ae9c19025690ec5921881a2c53bf097e8ceab with 80 seeds and 1,498 per-edit products. No differences for any replicate. Two passes each took .3610 vs .2426 CPU-s and .3624 vs .2437 wall-s. Aggregate speedup 1.49×, median per bag 1.57×, minimum 1.26×. The ~3.7 ms per bag saving is small in absolute terms. Learned seeds could have a different complexity distribution.

Overall 3.38 CPU-s including imports, .964 GiB peak RSS (.52 GB queue anonymous, .66 GB with pages). Editing took just .604 CPU-s, under the anticipated floor. The small products and startup dominate these proxy measurements. CPUjob 36498 passed all 38 regio, stage-key and serve-slate tests in 6.06 s with .52 GB peak anonymous, .76 GB with pages. The new fixture file cost .05 CPU-s and 1 MB over imports. Ruff passed all changed Python files.
