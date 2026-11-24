---
date: 2026-11-20
line: legacy
arm: d23-fresh-writer-a-tape-stopped-before-ranking
status: legacy
result: decode only: 268,288 raw token paths on 524 C3 <.7 bags (step 15000, 512 attempts each) in 96 s wall; stopped before F0 ranking, no outcome; D19 remains the scored baseline
topics: generation, speed
parent: Frozen-f0 checkout-only merge
moved_from: ABLATIONS.md line 17916 at b2b89c7b
---
### D23 · Fresh writer A tape, stopped before ranking (2026-11-20)

The approved decode had completed when the lead redirected compute to
the existing archive and CPU-only edit search. Job 22036 read 1,377
physical scans on 524 historical C3 bags with nearest-library Tanimoto
below .7. All bags supported 512 attempts. It saved 268,288 raw token
paths under their blind W1 first formula, annotated online from the
measured spectra. The run used A step 15000, BF16 autocast for network
operations and FP32 log probabilities and accumulation.

The lease used 96 s wall, 94 CPU-s, 2.35 GiB process RSS, 1.97 GiB
scoped anonymous and 1.63 GiB peak device allocation. The 14.01M live
positions required 76.25 s elapsed in decode, versus the 14 GPU-s dense
floor projected for 16.4M positions. Load took 2.65 s, annotation 5.24 s,
encode 1.85 s and capture .99 s. First annotation accounted for 5.19 s,
consistent with startup rather than repeated annotation overhead. The
260 s reservation overestimated the observed warm execution. Downstream
CPU preparation was stopped. No F0 or q lease, certified ranked outcome,
or new .510 order was produced. D19 remains the scored archive baseline.
[Predictions](data/tmp/writer_a_baseline_20261120/PREDICTIONS.md) ·
[Decode receipt and tape hashes](data/tmp/writer_a_baseline_20261120/decode.json).

