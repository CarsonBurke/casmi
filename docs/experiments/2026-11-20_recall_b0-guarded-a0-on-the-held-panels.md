---
date: 2026-11-20
line: recall
arm: b0-guarded-a0-on-the-held-panels
status: legacy
result: pre-registration only: guarded A0 recall on held enveda-series and np-series (2,000 bags each); predicts A0@1k enveda .95-.99, np .85-.93; kill if A0@3k >= .99
topics: retrieval-recall, dev-panels
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 27779 at b2b89c7b
---
### B0 (proposed): guarded A0 on the held panels

- Regime: **strict, HELD_EXCLUDE, series-guard v2 (whole-source v2)**; checkpoint
  `runs/inverse/guarded-w1-whole-source-v2/best.pt` (step 4,805); enveda-series and np-series, 2,000 bags each; roster
  v2 provenance (catalogue window all formulas + library-only; edits stage pending).
- Price: analytic minimum ~1-1.5 GPU-min (7.7 PFLOP); predicted 5-10 GPU-min, bound by host collation of the pair
  matrix (measured on 48 random B0 items: 44.7k molecules/s at 4 workers under nice 19 / load 76 with 1.8 cores;
  ~100k/s at 4 full cores) plus ~1-2 min compile; staged inputs 45 s / 4.3 GB peak; read ~15 CPU-min.
- Predictions (served A0@1k; np's model@1k is at most .036 higher): enveda .95-.99, np .85-.93; far band (< .4)
  .08-.20 below near bands; library-only outrankers at their rival share (enrichment <= 1.2).
- Kill rule: A0@3k >= .99 on both panels in every band -> the line becomes cost-only (smaller K, compression).

