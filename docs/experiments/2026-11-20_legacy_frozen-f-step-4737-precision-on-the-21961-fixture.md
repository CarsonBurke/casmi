---
date: 2026-11-20
line: legacy
arm: frozen-f-step-4737-precision-on-the-21961-fixture
status: legacy
result: BF16 production reader vs highest-precision FP32 on 43,076 views: p99 .012926, max .052411 nats; no sign change on 740 truth/rival pairs, 7 sampled top-candidate changes; reduction fixes did not recover FP32; keep packed BF16 reader
topics: forward-model, speed
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 19412 at b2b89c7b
---
### Frozen F step-4737 precision on the 21961 fixture

Recreate the 48-chunk-per-bucket 21961 input projection from the
registered holdout instances, with the original packed spectra and
graph cache. Predict 5–14 CPU-s vs 4 minimum, 0 GPU-s and .9 GiB
scoped anon vs .25 minimum. Replay the BF16 production reader and
compare to the existing step-4737 BF16 holdout ledger. On the same
196 wire batches, measure eager FP32 with autocast and TF32 off,
and separate errors inherited from BF16 fragment states from errors
introduced in the BF16 likelihood head. Trace fragment, ion and peak
reduction dtypes. Compare summed candidate bags only for complete
scan sets in the sample, with truth-versus-rival signs on matched
queries. Predict 35–125 s wall, .014–.045 CPU-h vs .012 minimum,
4.2 GiB scoped anon vs .4 minimum and 2.5 GiB device vs 1.2 minimum.
The production BF16 arithmetic takes about 3.27 GPU-s at this packing.
The diagnostic turns off fast matmul and repeats the two head
precisions, with about 14–45 GPU-s combined predicted service.
Cap at 165 s with the allocator override.

22135 took 39 queue wall-s, 64 CPU-s, 3.1 GiB scoped anon and
2.88 GiB device. Fragment log-sum-exp, ion log normalization, fragment
and peak scatter sums and final likelihoods were FP32 in both eager
arms. The head-only BF16 arm already has a .01431-nat view p99
against FP32, versus .00704 for BF16 fragment states with an FP32
head. The 43,076 sample views cover 17,045 complete candidate bags
and 740 complete truth/rival pairs over 62 queries. The archived full
holdout ledger used a different packing. Archive/current view max
is .08290, so recheck the original 21961 reader on identical packing.

Before queueing the two follow-ups, reuse the projected inputs and
packaged output. For the historical BF16 reader on the same batch
geometry predict 12–124 wall-s depending on compiler guards,
3.27 GPU-s sampled service, 0.013–.06 CPU-h vs .006 minimum,
4.2 GiB anon vs .2 minimum and 1.4 GiB device vs 1.1 minimum.
Lease 150 s. For the localization repeat disable BF16 GEMM reduced
precision and separately widen the fragment cut-message sum, emission,
peak-noise and ion-mass head. Predict 28–80 s wall, 14–48 GPU-s of
diagnostic service, .014–.035 CPU-h vs .007 minimum, 3.4 GiB anon
vs .4 minimum and 3.0 GiB device vs 1.2 minimum. Lease 110 s.

22141 replayed the original 0c17a22 BF16 reader on the same 196
batches. Packaged/current vs original per-view p50/p99/max was
0 / 2.38e-7 / 1.19e-6 nats, meeting .001/.006. It took 21 queue
wall-s, 34 CPU-s and 4.1 GiB scoped anon. The earlier archive gap
therefore appears with full-corpus rather than projected packing.

22142 took 51 queue wall-s, 62 CPU-s, 2.4 GiB scoped anon and
2.75 GiB device. Keeping the fragment cut-message sum in FP32
changed eager BF16 scores by at most 1.43e-6 nats and left the
reference deviation unchanged. Disallowing BF16 GEMM partial
reductions left 6,934 views above .006 and increased p99. FP32
emission lowered eager BF16's per-view p99 from .01565 to
.01257 (max .03733); FP32 peak noise reached .01514, and FP32
ion-mass projection .01350. The full FP32 head on BF16 fragment
states reached .00704 p99 and .02115 max. Neural outputs are
already rounded upstream of the FP32 likelihood accumulation.

Before queueing the full-forward alternatives, compare FP32
with highest and high matmul modes and FP16 autocast on the
same 196 wire batches. This prices widening the effective
projection precision after neither isolated reduction passed.
Record event intervals, finite coverage and candidate ranks.
Predict 29–75 wall-s, 14–40 GPU-s at the same packed geometry,
.012–.03 CPU-h vs .007 minimum, 3.0 GiB scoped anon vs .4
minimum and 3.0 GiB device vs 1.2 minimum. Lease 100 s.

| Same 21961 projection | Per-view p50 / p99 / max, nats | Per-bag p50 / p99 / max, nats |
| --- | ---: | ---: |
| Packaged BF16 versus original BF16 on identical packing | 0 / .000000238 / .000001192 | |
| Packaged BF16 versus highest-precision FP32 | .002124 / .012926 / .052411 | .003274 / .033393 / .104267 |
| FP32 with high matmul versus highest-precision FP32 | .000215 / .001221 / .003695 | .000386 / .003868 / .010981 |
| FP16 autocast versus highest-precision FP32 | .000360 / .002026 / .007067 | .000571 / .005657 / .022241 |

The production BF16/FP32 comparison had no sign changes or ties on
740 complete truth/rival pairs over 62 queries and no changed truth
position in 76 complete truth bags. Among 17,045 sampled complete
candidate bags, 850 positions changed over 196 queries and the sampled
top candidate changed for seven queries. These are ranks within the
projected complete bag roster. The old full holdout BF16 ledger had
one truth/rival sign change relative to this FP32 result (qid 141460).
The matching projection controls agree to 1.19e-6, so the historical
score difference is consistent with packing or runtime effects.

22146 took 36 queue wall-s, 48 CPU-s, 2.4 GiB scoped anon and 2.64 GiB
device. All arms read all views. FP32 high passed .006 on every view
and exceeded it on 35 complete bags. It moved 68 sampled positions
over 30 queries and left sampled first candidates and truth positions
unchanged. FP16 missed the view gate once and exceeded .006 on 140
bags. It left sampled first candidates and truth positions unchanged.
Eager device event intervals totaled 11.65 s for highest, 9.61 s for
high, and 9.23 s for FP16. These include eager launch gaps and do not
price an FP32 serving package.

Keep the existing packed BF16 reader and archived values. Its
same-packing consistency gate passes. The separate FP32 gate exposes
upstream neural rounding, and the two eligible reduction changes
failed to recover FP32 accuracy. An alternative precision would need
its own score namespace, like-for-like packing tests over complete
rosters, and validation of the resulting ranking changes. No full
ledger was recomputed.

[Paired BF16 and FP32](data/tmp/f0_precision_20261120/precision.json) ·
[Original reader parity](data/tmp/f0_precision_20261120/legacy.json) ·
[Reduction and projection interventions](data/tmp/f0_precision_20261120/diagnosis.json) ·
[Precisions and sampled ranks](data/tmp/f0_precision_20261120/alternatives.json) ·
[Audit driver](data/tmp/f0_precision_20261120/precision.py) ·
[Original reader and interventions driver](data/tmp/f0_precision_20261120/diagnose.py) ·
[Alternatives driver](data/tmp/f0_precision_20261120/alternatives.py)
