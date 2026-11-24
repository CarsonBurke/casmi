---
date: 2026-11-20
line: recall
arm: q1-what-limits-recall-exposed-evidence
status: completed
result: exposed pool, 2,236 truths: A0@1k .927, A1@1k .955 (@3k .984); plain-edit truths worst (A0@1k .761); misses are whole-truth failures in few bags (10 bags hold 37% of outrankers); familiarity A1@1k -.087 (CI -.160..-.022, n=62)
topics: retrieval-recall, catalogue-prior
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 27727 at b2b89c7b
---
### Q1: what limits recall, exposed evidence (completed, CPU, existing scores)

Regime: **exposed** (v3_frag, trained on all non-eval spectra; eval C2/C3 query spectra withheld), served eval pool
`data/eval_v2g` (41.5M rows, 2,236 in-pool truths, selection-biased by W1-guided rows). Rank = rival identities (ik14,
best copy) above the truth's best copy; counting ties against the truth changes no number at @1k. Scripts
`decompose_exposed.py` (query-chunked, 0.9 GB peak), `drawing_check.py`, `rr_at_risk.py`.

| truth class (eval pool labels) | n | A0 @1k | A1 @1k | A1 @3k | W1 stage-2 RR | lost @1k (A1) |
|---|---|---|---|---|---|---|
| all | 2,236 | .927 | .955 | .984 | | 100 |
| has a catalogue copy | 1,197 | .972 | .983 | .996 | .80 | 20 |
| generated only, W1-guided copy | 859 | .900 | .945 | .981 | .63 | 47 |
| generated only, plain edits | 180 | .761 | .817 | .917 | .40 | 33 |
| familiarity < .4 | 62 | .839 | .871 | .952 | | 8 |

- Lost truths (A1, @1k): median rank 2,342 (IQR 1,402-4,771; 11% of their pool); 10 bags hold 37% of outrankers.
- Outrankers vs rivals (pooled outranker share / rival share / median per-bag ratio): generated .777/.687/1.13; plain
  edit .612/.590/1.04; W1-guided .165/.097/2.14; truth formula .893/.810/1.12.
- Truths whose copy has the corpus drawing's exact fingerprint and graph inputs fail as often (drawing is not it).
- RR mass at risk per query from the cut (W1 stage-2 RR of cut truths; lower bounds for a prior-free B): A1
  .024/.012/.0067/.0023/.0011 at K = 500/1k/2k/3k/5k; A0 .046/.028/.015/.011/.006.

Interpretation (inferred): misses are whole-truth failures in a minority of bags, not near-sibling confusion;
outrankers follow pool composition, so rival origin is not the limiter on this pool. Familiarity is a supported
correlate (A1@1k -.087, 90% CI -.160..-.022, n = 62). Plain-edit truths are hard for the whole W1 stack (W1's guided
writer did not write them, which selects hard bags), so eval-pool origin labels are W1-pipeline artefacts. A first
draft's "lost to generated near-siblings" diagnosis was a base rate and is withdrawn. Origin, negatives and objective
cannot be separated on this pool; the clean read is the held panels on roster v2 provenance.

