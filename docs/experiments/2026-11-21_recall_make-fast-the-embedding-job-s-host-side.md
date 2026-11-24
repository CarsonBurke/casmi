---
date: 2026-11-21
line: recall
arm: make-fast-the-embedding-job-s-host-side
status: legacy
result: embedding job 615 s -> 187 s wall (device pair codes exact, 0 of 530M differ; threaded writes; BatchRing loader wait 158 -> 3.4 s); embeddings shift numerically (95.64% bitwise), <=3 rank places in 83 of 3,999 bags
topics: speed, compute-infra, retrieval-recall
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 27859 at b2b89c7b
---
### Make-fast: the embedding job's host side (requested by the lead; before = B0)

- B0 before, measured (615 s wall): catalogue 529.6 s, of which tower 158.3 s (140k molecules/s) and loader wait
  157.8 s; other rows 47.4 s for 4,452 molecules; spectra 13.7 s; startup ~24 s. 1,265 CPU-s, 3.3 GB anon.
  Inferred split of the remaining ~214 s of the catalogue loop: writing 22.8 GB synchronously in the loop. memmap
  stores and pwrite+fdatasync both ran at ~200 MB/s on this host under load, so writes account for ~110 s; the rest is
  unattributed. The 47 s: random reads of the 56 GB shared fp/graph caches, one to two major faults a record at
  ~3 ms each under host memory pressure (PSI memory full ~7%, IO some ~20%, NVMe device). `madvise` read-ahead did
  not help reliably (two alternating runs each: 92 / 64 s with, 107 / 24 s without) and was dropped.
- Changes: (1) the tower's pair codes are built on the device from compact per-row bond lists (`molgraph.graph_pairs`,
  boolean frontier expansion by batched matmul), replacing the per-molecule host BFS and the 18 MB pair array a chunk.
  Parity with the former host build (`scripts/recall/pair_parity.py`): 0 of 530,317,312 codes differ over 100,000
  random catalogue representatives (28 tower chunks) and 0 of 18.9M over edge cases (empty/invalid SMILES, salts and
  disconnected graphs, chains longer than MAX_SPD, fused rings). Shared by `score.py`'s joint path, training collation,
  pre-training and the probe (all collate through `pack_graphs`). (2) `prepare` stages the non-catalogue rows' cache
  records (`other_records.npz`), so the lease does no random cache reads. (3) Embeddings return without a host sync
  and are written from a thread (`RowWriter`, pwrite, commits after fdatasync), overlapping the next item.
- After, job 22525 (head db103d0: the changes above plus the BatchRing loader below; same staged inputs, one slice;
  22519 died at launch on a malformed command, 0 GPU-s): **187 s wall against 615 s**. Catalogue loop 178 s (530),
  tower 168 s (158; the in-graph pair build), loader wait 3.4 s (158), writes overlapped (7.4 s blocked), other rows
  0.46 s (47.4), spectra 2.7 s; 431 CPU-s, 3.2 GB anon. The tower is now within 6% of the whole catalogue loop.
- Parity, B0 against after (`compare_embeddings.py`, `data/tmp/recall_20261121/compare_b0_gpu.json`). The spectrum
  tower is bitwise equal (23,873 of 23,873). The molecule tower is not: 21,262,538 of 22,231,916 catalogue rows
  (95.64%) and 4,241 of 4,452 other rows. **The prediction (>= 99.99% bitwise) failed.** The differing rows have min
  cosine .999984 (median 1 - cos 2.7e-6). About half of each such row's components move, so these aren't output
  rounding flips but a small upstream perturbation. They're spread over all 5,690 chunks (1.6-15% each) and every
  slot position (so not packing), at a rate rising smoothly with size (3.2% at 10-20 atoms to 5.8% at 30-40; 3.4% to
  6.2% from 0 to 7 rings). Consequence, the truth's rank among its window's catalogue representatives: 83 of 3,999
  bags move, by at most 3 places; recall @25 to @1k is identical; @1 moves by -3 (enveda) and -1 (np)
  (`b0_vs_after_window_ranks.parquet`).
- Diagnosis, job 22530 (approved; 374 s), predictions in parentheses:
  - CUDA pair codes against the host build on 100k of the 969k differing molecules (`pair_parity.py --positions`):
    0 of 492,437,504 codes differ eager, and 0 compiled (predicted 0, ~70%). Edge cases: 0 of 18.9M either way.
  - A re-run of 600 random whole chunks with their original spans (`rerun_chunks.py`; 2,348,665 molecules, 103,624
    of them differing from B0) is bitwise equal to 22525 on every row (predicted equal, ~55%).
  So the device pair codes are exact and the after path is run-to-run deterministic. The B0/after difference is a
  deterministic change in the compiled program: the pair codes are now built inside the compiled graph instead of
  arriving as an input, so inductor's fusion and reduction order differ, and an fp32 difference sometimes flips a bf16
  rounding. Which reduction changed wasn't isolated, and B0's own run-to-run determinism wasn't tested (its code path
  is gone). The ">= 99.99% bitwise" prediction assumed identical codes meant identical numerics, which ignored the
  compiled program. Verdict: the device pair codes that score.py, training and pretraining share are exact; the
  embedding change is numerical, and its rank effect is negligible. Every catalogue.npy is deleted.
- Restructure for a fixed-slot ring (BatchRing), before the after run: `prepare` plans the catalogue's tower chunks
  from the export's graph headers and fingerprint offsets (`score.chunk_plan`, the same greedy as `molecule_chunks`;
  5,690 chunks, bound to the export sha256) and the loader serves one chunk per item collated into a given buffer.
  Re-prepared inputs are byte-identical to B0's (bags, other rows, ranges); the CPU self-tests give B0's ranks.

