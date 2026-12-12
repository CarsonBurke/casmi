---
date: 2026-12-11
line: v34
arm: nomination-grid
status: completed
result: "37031 scored 85,224 new fit-only FoldA observations in 17.39s. 37035 reassembled 139,808 slots for 27,292 scans and 6,403,104 ion rows, recovering every original value exactly."
topics: forward-model, speed, training-recipe
---

## 2026-12-11: nomination-grid (v34)

### 2026-12-11 · Before execution

[The paired teacher](2026-12-11_v33_paired-ion-teacher.md) selected one matched person-independent acquisition per distinct structure and partitioned formula and skeleton components. 36921 identified 9,018 cells among the 13,646 fit pairs, requiring 139,808 single-acquisition measurements. [The physics projection](2026-12-11_v33_response-physics.md) already contains both original columns for each scan. Preserve all 54,584 existing fit slots bit for bit. Compute the 85,224 missing scan and drawing combinations once, using the [exact measured centroid grid](2026-12-11_v33_physical-grid.md) and the source tree, FoldA stage-one EMA and channel axes used in [Direct](2026-12-11_v34_slate-physics.md). The learned decision and training comparison belong to the nomination study.

Use only the immutable d1911516 paired roster's local folds 1–4. Check the owner and scan mapping, skeleton fold 1, exclusion of skeleton folds [0,1] from Forward, alias embargo from 36159 and fit-only cells. Verify stable ordinal, measured counts and context mapping against cd481f51. Reject wrong or repeated positions, damaged tapes, score nonfinites and misaligned broadcasts. Expect exact CPU agreement on paired extraction at identical shapes. Changing BF16 batches may change rounding, especially when comparing archived and new observations. Never expose reuse, pair membership or scorer order as a feature. No training, held row scoring, confirmation material or grade read. Retain only incremental observations, global scores, positions and receipt under data/tmp/v34_nomination_20261211/physics plus an authenticated CPU proof.

CPU fixtures via cpujob 2G, one CPU, 34s. Minimum .25 GiB and 1 CPU-s imports and tiny arrays, estimate .6 GiB RSS and 2–8 CPU-s. Real CPU proof 5G, 2 CPUs, 76s. Minimum one sparse metadata pass, frozen checkpoint, skeleton index and ~4 CPU-s, .7 GiB active memory plus mappings. Predict 9–28 CPU-s (.008 CPU-h), ~1.1 GiB anonymous and 3.4 GiB peak RSS. Independent readback and assembly 4G, two CPUs, 43s. Minimum two archived observation axes and one merged buffer ~.8 GiB plus imports, 2 CPU-s. Predict 4–12 CPU-s and 1.8 GiB RSS.

GPU by the lead only after CPU proof. Minimum one Forward evaluation per 85,224 new keys and one graph gather per distinct active graph plus block boundaries, ~12–25 busy GPU-s at the previous fragment counts. Prior 36695 measured 33M expanded fragments in 45.53s. Expect 30–70M new fragments, 40–95 GPU lease seconds and 26–80 CPU-s (.023 CPU-h), ~1 GiB minimum host runtime with bounded buffers, 2.5–3.4 GiB anonymous and 4.5 GiB RSS peak. Predicted CUDA allocator 3–5 GiB reserved. Fix packing and admission using measured geometry.

### 2026-12-11 · CPU proof and pinned launch

The independence unit above is the distinct molecular owner. 37000 [verified](../../data/tmp/v34_nomination_20261211/physics-proof.json) 27,292 unique owners on fold 1 using the canonical skeleton map, no training key or alias overlap and exact agreement to the 36159 roster with its external embargo. Matched all 1,194,815 fit ion contexts. On 13,730 scans needing new scores, all centroid ordinals agree, none are empty, and the two-column real CPU extraction matched the flat kernel on all 48 measured rows. 8.41 CPU-s, 3.53 GiB RSS including mappings, .78 GiB anonymous. 37015 passed eight fixtures including non-monotone scan IDs, held rows filled with NaNs, empty selections, reversed ordering, duplicate candidates, swapped assignments, missing values and broadcast rejection. Wall 1s, sampling too short for a useful memory read.

[Graph-first packing](../../scripts/v34/nomination_grid_export.py) gathers 6,766,318 fragments vs 40,876,497 in acquisition order and 6,630,708 minimum. 319 blocks, 41,631,174 expanded fragments, 20,123,520 formulas, 4,013,474 new ion rows. Only new scans and drawings use Forward. Keep 131,071 pairs, 511 instances and at most two CPU workers. Given 36947 measured 49.26s on 81.4M expanded fragments and 628 blocks, predict 24–46 GPU lease seconds including startup, ~11 busy GPU-s minimum. Estimate 22–42 CPU-s, 2.4–3.2 GiB anon plus reclaimable sparse input mappings, 3.5–5 GiB VRAM reserved. Use 5G host, 6 GiB VRAM, 3 CPUs and 81s cap.

```sh
mlq submit --json --name casmi-v34-fit-physics --cwd "$PWD" --priority 2 --memory 5G --cpus 3 --vram 6G --time-limit 81s --env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus -- "$PWD/scripts/host/gpuscope" --mem 5G --vram 6 --time-limit 81s -- env CASMI_SRC="$PWD/.worktrees/v34-physics-bound/src" PYTHONPATH="$PWD/.worktrees/v34-physics-bound/src:$PWD" POLARS_MAX_THREADS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PWD/.venv/bin/python" -m scripts.v34.nomination_grid_export issue 5250386013e6bebd2d58f7108d9900ab8b8699273fc40b594e528990fe757ed5
```

### 2026-12-11 · Publication and readback

37031 issued [the missing slots](../../data/tmp/v34_nomination_20261211/physics/receipt.json), receipt 6e4de7cba2cfd365bbbc0dfbda08fd6e07ce2ef02b926698a80c49b74dc4b28c. Source worktree 12ab76b29 and CPU proof 52503860. Only 85,224 distinct new comparisons entered the model. 1.22s to load and authenticate, 17.39s scoring including device readback, 23.17s whole job, 19.66 CPU-s in Python. Peak process RSS 4.10 GiB, sampled anonymous 2.50 GiB. CUDA 1.41 GiB allocated and 2.37 GiB reserved. The three gpulog samples listing the job averaged 129 W and 23% utilization including startup, maximum 2.8 GiB in use. The short balanced training cells required substantially fewer unique fragments per batch than the Direct proof used for provisioning. An equivalent incremental run could use 4 GiB VRAM.

37035 [verified the assembly](../../scripts/v34/nomination_grid.py) from signed files and independently replayed all 54,584 original fit slots, including both columns and every ion at its original ordinal. No discrepancies. 139,808 slots in 9,018 cells, 6,403,104 measured rows with 16 physical channels and four global values per slot. 4.82 CPU-s, 1.74 GiB RSS, .87 GiB sampled anonymous. Storage 258,916,604 bytes including the proof. The assembler returns only standard offsets, candidate IDs, observations and scores. Physical scores already depend on their own acquisition. Identical recovered archive bytes do not resolve whether a model can detect BF16 batch differences between those slots and new slots. Audit reuse separately before interpreting a learned improvement.
