---
date: 2026-11-21
line: ranker
arm: the-release-train-s-integration-harness-method
status: legacy
result: unknown
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 28764 at b2b89c7b
---
### 2026-11-21 · ranker: the release train's integration harness · method

`scripts/ranker/lab.py` refits stage 2 (S2o-nbL's matrices) over a component's inputs (new-lines.md, "Release train",
step 2). A *variant* is a full prep over other inputs, written to `data/tmp/ranker_20261121/variants/<name>/`:

    lab.py variant NAME [--neighbour TABLE] [--extra SCORES.parquet [--extra-train SCORES_TRAIN.parquet]]
    lab.py fit RECIPE:NAME          # e.g. inc:NAME (the current stage 2's recipe), fam-m1:NAME
    lab.py read RECIPE:NAME@K --ref RECIPE@K

- `--neighbour`: a replacement neighbour-analog table, through `readout.candidates(neighbour=...)` (e.g. omni-full's
  anb_mk). The rows must be the base's, in order, with the same held rows.
- `--extra`: a component's per-candidate scores. Format: qid (u32), ik14 (the shortlist row's InChIKey-14; (qid, ik14)
  is unique over the 1,371,319 rows), numeric score columns; a missing row reads as missing. Dev scores must be strict:
  out of fold for the query, under stage 2's guards. Each column becomes `<name>.<col>` plus the five context features
  stage 2 derives for its own scores. These are computed per table as stage 2 does: over the full list for scoring
  rows, over the held-filtered list for training rows. Cleared copies keep them, since they are spectral.
- `--extra-train`: the component's training copy, read on the training rows in place of `--extra` (as readout's
  guarded LR).
- prep.json records each input's sha256, per-pool coverage (rows, truths) and both SHAs; fit.json carries the inputs.

Parity: a variant whose `--extra` is S2o-nbL's own `inv_mean` (source shuffled) reproduces the base exactly, on all
three matrices (scoring, training, copies). The 184 base columns are identical, and the six extra columns equal the
matrix's `inv_mean*` columns. A prep takes about 30-60 s of wall time and writes about 3 GB.

This replaces a13c676's component path. That path derived the context on the full list and reused it for training
rows, which differs from stage 2 for the training rows' query-relative features.

The base for integration reads is the current stage 2 recipe, `inc`, until a ranker recipe is adopted. The adopted
recipe is read too, so a component's gain is never confounded with the recipe change.

