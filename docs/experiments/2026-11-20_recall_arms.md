---
date: 2026-11-20
line: recall
arm: arms
status: legacy
result: pre-registration only: recall fine-tune arms C0, R1 (served-roster sampled softmax), R1d (+KL to A1); predicts R1 >= C0 +.02 at np A0@1k, R1d >= R1 +.01
topics: retrieval-recall, training-recipe
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 27791 at b2b89c7b
---
### Arms (proposed, after B0; each re-priced with B0's measured cost)

Fine-tunes from best.pt, 1,000 equal steps, 128 bags x 32 list rows, `casmi.inverse.lists` carrier: C0 (guarded
objective continued), R1 (served-roster sampled softmax, m = 24 uniform window draws offset by log(N/m), + library
rows, no hard stratum), R1d (R1 + KL(A1 || A0) on negatives only, weight 1); Matryoshka {128, 512} on R1/R1d. 8-12
GPU-min each plus 6-10 per read; line total ~50-75 GPU-min. Predictions: R1 >= C0 + .02 at np A0@1k; R1d >= R1 + .01
and closes >= 1/3 of the A0-A1 gap; the far band moves with R1d, not C0. Redirect: C0 ~ R1 ~ R1d -> the objective is
not the limiter; next is representation. B0e (edit products, simulated absence) waits on roster v2 edits; if
edit-reached truths are within .03 of catalogue truths, no simulated-absent training.

