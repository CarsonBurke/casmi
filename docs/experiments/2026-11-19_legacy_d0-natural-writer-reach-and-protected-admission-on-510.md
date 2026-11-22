---
date: 2026-11-19
line: legacy
arm: d0-natural-writer-reach-and-protected-admission-on-510
status: completed
result: writer reach on .510: clean z key missing for .820 of 688, e180 C3 pool-absent .122; reserved-slot admission gains at most +.00115 uniform even with perfect selection; no release change
topics: generation, decision-layer-2q, c3-absent-truth
parent: 2026-11-19: ms-pred multi-CE spectrum weighting on F's np-ex read (CPU, 1 s; null)
moved_from: ABLATIONS.md line 12469 at b2b89c7b
---
### D0 · Natural writer reach and protected admission on .510 (2026-11-19, completed, CPU)

Replayed the exact metric-key output order of 58583159 over all 2,750 archived W1-formula
bags. Joined actual retained c2 writes and f0 step-4737 scalars from eval_lists/v1, and measured
clean z separately using A at 512 draws and its retained 256 prefix with true formula. For clean
z the evaluator is F + .1q on the natural writer/DB union. For serving the evaluator is the
frozen release. Exact issued ranks and expected RR@25 on score ties give the following
decomposition of the gap to a correct rank-one answer.

| Population | n | Emitted / credited | Missing key | Emitted, outside 25 | Within top 25, remaining RR loss |
|---|---:|---:|---:|---:|---:|
| Clean z | 688 | 124 / 114 | .820 | .015 | .081 |
| Clean z NP-like | 171 | 14 / 14 | .918 | .000 | .039 |
| Public C3, W1 pool absent | 136 | 66 / 52 | .515 | .103 | .223 |
| Enveda-180 C3, W1 pool absent | 353 | 310 / 268 | .122 | .119 | .370 |
| NP-ex C3, W1 pool absent | 1 | 1 / 1 | .000 | .000 | .500 |

Clean-z novelty is series-held-out and formula supplied. C3 pool absence in the served
simulation reflects masking and candidate production. It does not establish modern catalogue
absence. The single NP-ex opportunity cannot estimate recovery of private NP truths. The
prediction that reach would dominate clean z and that e180 would split evenly at the cutoff
held. Summing the two judgement components yields a judge-limited e180 rank-one gap.

The released archive has 2,749 full lists and one empty query. Appending into vacant slots is
the only policy in this replay that guarantees every issued rank, and even a label-informed
selector recovered zero. Reserving rank 25 for the best non-duplicate F + .1q write rescued 24
queries and lost five, +.00028 uniform and +.00076 native-judge MRR@25. Eight reserve slots
rescued 48 and harmed 31, +.00037/.00099. Even perfect selection among the saved writes with
rank 24 protected caps gain at +.00115 uniform and +.00137 native judge. No release change.
The deterministic addition rule only admits distinct keys and restores the incumbent suffix
when too few writes are available. Missing scorer values fall back after finite scores in
archived retained writer rank. [Predictions](data/tmp/denovo_20261119/PREDICTIONS.md) ·
[Paired outcomes](data/tmp/denovo_20261119/per_query.parquet) ·
[Counts and costs](data/tmp/denovo_20261119/result.json) ·
[Replay](scripts/denovo/admission.py). One dedicated scope used 1.00 CPU-s, .352 GiB process
peak RSS and .303 GiB anonymous peak. No GPU.

