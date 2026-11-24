---
date: 2026-11-20
line: legacy
arm: ideation-probe-peak-removal-on-w1-blocker-pairs
status: legacy
result: 10,749 W1 blocker pairs: an exclusive peak falls outside writer top 64 in 36.2% (all exclusive peaks 6.34%), outside physics top 128 24.6%; controlled c2 64-128 comparison warranted, little case for cap above 128; sign of gain open
topics: spectrum-density, forward-model
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 16166 at b2b89c7b
---
### Ideation probe · Peak removal on W1 blocker pairs (2026-11-20, CPU)

The frozen plain-W1 listed-placebo ledger holds 12,870 truth/blocker pairs with truth at rank 2–500.
Of 11,399 same-formula pairs, 10,749 have complete cached D3 records for both issued drawings and readable
native bags. These pairs account for .30310 of the ledger's .32385 allocated judge debit.
The audit uses the positive peak store, which already caps spectra at 512. It applies each reader's mask
to those stored peaks in native order. The analog floor uses the surviving base peak below precursor minus
1.6 Da before centroiding. A difference is an observed native m/z with an allowed D3 item on only one side.
Square-root weights are normalized over the full scan before masking.

| Reader mask or restored band | Any full-law exclusive peak in mask / 10,749 | All full-law exclusive peaks in mask |
|---|---:|---:|
| Outside writer top 64 | 3,891 (36.2%) | 681 (6.34%) |
| Restored on moving from writer 64 to physics 128 | 3,507 (32.6%) | |
| Outside physics top 128 | 2,644 (24.6%) | 275 (2.56%) |
| Precursor peak within the forward m/z tolerance | 0 | 0 |
| Analog precursor exclusion region | 6 | 0 |
| Analog 1% floor, before centroiding | 3,640 (33.9%) | 1,062 (9.88%) |

The top-64 mask affects edges carrying 46.3% of the readable pairs' allocated debit. Rates differ by source
(NP 1,319/1,729, pub 1,981/8,056 and e180 591/964). Debit where every
full-law exclusive peak falls outside the cap drops from .02784 at 64 to .00697 at 128. Under one-cut,
no-H-shift/no-water 10-ppm scoring, only 1,501 pairs (14.0%) have a difference outside 64. The direction
prediction failed under the full law. The mean full-scan sqrt weight dropped by the writer cap is .243%
for truth-exclusive peaks and .362% for blocker-exclusive peaks. The support inventory gives a reason to
run a controlled c2 64→128 comparison. It leaves the sign and amount of any rank gain open. The read
gives a weaker case for expanding the physics cap above 128.

Strict independent measured references cover 32 public pairs and 63 edge–scans after matching source, instrument,
adduct, mode and exact CE and excluding copy groups. A native observed exclusive appears outside 64 on 2/32
pairs, in the narrow precursor band on 5/32, in the broad analog precursor region on 21/32 and under the analog
floor on 12/32. This selected reference subset covers .00172 judge debit. The precursor findings distinguish
measured presence from candidate fragment-mass feasibility. They leave the all-pair frequency and any model
gain unresolved.

Predicted 50 CPU-s, 1.4 GiB process RSS and .65 GiB scope anon (estimated floors 11 CPU-s and .34 GiB anon).
Measured 14.77 scoped CPU-s, 1.24 GiB RSS and .760 GiB scope anon, including the projected reference join.
One process, no new fragment store or GPU.
[Prediction](data/tmp/probes_20261120/preprocessing-plan.md) ·
[Graph and per-cell counts](data/tmp/probes_20261120/preprocessing/graph.tsv) ·
[Independent-reference counts](data/tmp/probes_20261120/preprocessing/empirical.tsv) ·
[Input and resource receipt](data/tmp/probes_20261120/preprocessing/receipt.json) ·
[Physical reference assignments](data/tmp/probes_20261120/preprocessing/references.parquet) ·
[Builder](scripts/probes/preprocessing.py)

