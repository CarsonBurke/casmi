---
date: 2026-11-21
line: bench
arm: guarded-refit-inverse-on-matched-bench-v3-pub-c2
status: unknown
result: unknown
---
## 2026-11-21 · Guarded refit inverse on matched bench-v3 pub C2

Prior2 requested the pub C2 companion to job 22532. Before the
read, predict known-only joint mean .30–.55 and lower all-keys
MRR. Leave the direction against inv_v3 open. The historical
same-formula archive has 769 of the 779 bench-v3 pub C2 bags,
7,207,792 original drawings and 15,865,063 drawing–scan pairs.
Use the frozen f844f216 checkpoint (EMA step 4805), the ordered
bench scans and the same legacy inverse support rule as the NP
read. Catalogue admission uses PubChem, COCONUT, LOTUS or library
provenance plus labelled truth at raw IK14. Expected-tie MRR@25
deduplicates by score-maximal drawing of each metric key.

Price 65 CPU-s for the census, 230–385 CPU-s per pack with one
worker, 340–485 total GPU-s in four exclusive leases, and
80–140 CPU-s for the readout. Analytic GPU floor 264 s at 60k
pairs/s. The score path uses the sealed fit runtime and the
native packed reader. The staging and score receipts record CPU,
memory, pair counts and lease cost. [Predictions](data/tmp/bench_20261120/refit/whole-source-v2/matched-inverse/pub/PREDICTIONS.md)

