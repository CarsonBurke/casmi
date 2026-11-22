---
date: 2026-11-20
line: recall
arm: tool-separable-a0-over-full-rosters
status: completed
result: tool record: separable A0 embed/read over 22.2M representatives; 72 of 2,000 np-series truths are outside their served roster (formula window), capping np served recall at .964; selftests pass
topics: retrieval-recall, compute-infra, eval-protocol
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 27756 at b2b89c7b
---
### Tool: separable A0 over full rosters (`casmi.inverse.embed`, CPU-validated)

`prepare` (CPU: bags, dense representative ranges of windows and truth formulas, shared-cache rows of non-catalogue
roster rows; checks coverage) → `embed` (GPU: compiled, CUDA-graphed tower from `score.joint_functions`; catalogue
records from the inverse catalogue export bound to the isomer store's database digest, equal to freshly computed
records on 400/400 sampled rows; fp16 unit embeddings; resumable) → `read` (CPU: per bag the truth's rank among every
provenance row under mean and max over spectra; outrankers by truth formula and origin bits with enrichment;
familiarity bands from the regime's splits; bootstrap 90% CIs; regime recorded). Enveda + np: 22,231,916
representatives in 2,858 ranges (+ 4,452 non-catalogue rows, 23,873 scans).
- Served vs model recall: 72 of 2,000 np-series truths are not in their served roster (71 truth formulas outside the
  +-10 ppm window, 1 empty window; every enveda-series truth is in its roster). `read` ranks such a truth by its own
  catalogue embedding against the roster (`model@K`), and served recall@K (`@K`) counts it a miss, so np's served
  recall is capped at .964. Every bag is read (checked).
- `scripts/recall/selftest_reader.py` (real bags and mapping, synthetic embeddings; 50 enveda bags, the 72 np bags
  lacking their truth, 28 other np bags): oracle spectra (truth's own vector) give model rank 1 for all 150 and a
  served hit exactly for the 78 in-roster truths; with each row's vector a fixed function of its identity (database
  row via the embedder's own mapping; SMILES), ranks recomputed from provenance alone match `read` on 150/150 bags.
- `scripts/recall/selftest_embed.py` (full path on two real bags, CPU, guarded checkpoint, compiled tower): writes,
  unit norms, coverage and manifest checked; truths rank 2 of 3,664 (enveda, with library-only rows) and 8 of 187
  (np); 305 s, 3.1 GB peak RSS.
- Shared changes: `score.molecule_chunks` / `TOWER_SHAPE` (scorer and embedder share collation);
  `data.empty_batch` collate template (byte-identical on the tower and guarded training shapes, ~7% faster).

