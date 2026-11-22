---
date: 2026-11-20
line: legacy
arm: c2-rank-discriminative-c2-continuation-on-frozen-510-slots
status: legacy
result: unknown
moved_from: ABLATIONS.md line 17762 at b2b89c7b
---
## c2-rank — discriminative c2 continuation on frozen .510 slots

**Keep .510.** The paired same-formula listwise continuation misses the native judge, C2 first-place and C3
deployment gates. Astra's runner uses the full archived W1+2q normalization population and 935,017 compatible
movable .510 slots. All 2,750 historical bags enter evaluation, including 1,750 with native judge weight.
The baseline native judge RR@25 is .59084.

| Checkpoint read | Native judge Δ [95% interval] | Native C2 Δ | C2 firsts won / lost | Native C3 Δ |
|---|---:|---:|---:|---:|
| Untouched c2, FP32/64 peaks | −.00648 [−.01896, +.00191] | −.00999 | 2 / 11 | −.00529 |
| MLE continuation | −.00142 [−.01602, +.00998] | −.00483 | 20 / 37 | −.00192 |
| MLE plus listwise | −.00604 [−.02190, +.00723] | −.01030 | 17 / 41 | −.00903 |

The MLE control point estimate passes its ±.005 tolerance. Treatment minus MLE is −.00462
[−.01071, +.00045] overall, −.00547 [−.01458, +.00242] in C2, and −.00711 [−.01767, +.00114] in C3.
Treatment's C2 rank-two cell gains .05584 while incumbent firsts lose .03533 on their conditional cells.
The far C2 and C3 starting-first cells lose 11 and 7 firsts, respectively. The frozen issuer keeps written
positions and scores neither new proposals nor additional reach.

On Astra's fixed harmful-write crossing panel, the native harm-weighted rival-minus-truth margin after
subtracting the exact-adduct donor mean is +7.892 nats for untouched FP32, +16.362 for MLE and +15.924 for
listwise (1,821 weighted edges). Treatment minus MLE is −.439 [−1.336, +.406]. Over the full crossing set
the formula-only margin is −4.522, −9.037 and −9.050 nats, respectively (3,543 weighted edges, 4,793
unweighted). Treatment minus MLE is −.013 [−.714, +.631]. Both continuations increase the spectrum-coupled
preference for harmful writes on this panel. The added listwise term shows no clear change relative to
matched MLE in either contrast.

Both continuations start at the served c2 step 3000 and perform 512 updates on the identical 1,024 training
bags, including 31,857 exact post-repair physical rows for treatment. Native pack fit and internal control
scan membership pass the S2, mirror, fresh and historical embargo audit. The two fits and three matched
reads use a BF16 encoder and true FP32 decoder and cross-attention memory without TF32. The released model
uses a 118-peak bag quota. Origin-vs-.510 combines the precision and 64-peak quota change. Both effects
are held fixed across the paired continuations.

Jobs 22059, 22062, 22063 and 22065–22067 occupied 10.75 GPU-min through the main read, with 14.40 GiB
peak allocated device memory during listwise training and 2.71 GiB maximum measured anonymous RAM.
All slices were below 15 GPU-min.
[Frozen plan](data/tmp/c2rank_20261119/DISCRIMINATIVE_PLAN.md) ·
[Acquisition embargo](data/tmp/c2rank_20261119/discriminative/embargo_audit.json) ·
[Physical drawing audit](data/tmp/c2rank_20261119/discriminative/drawing_audit.json) ·
[Placement and fixed-pair results](data/tmp/c2rank_20261119/discriminative/result/report.json) ·
[Rank and distance cells](data/tmp/c2rank_20261119/discriminative/result/stratified.tsv) ·
[Mechanism contrasts](data/tmp/c2rank_20261119/discriminative/result/mechanism.tsv)

**Internal continuation holdout.** On all 64 control64 bags, the mean native own-write rival-minus-truth
margin is −11.63 nats at origin, −28.32 with MLE and −28.20 with listwise. Catalogue margins are
−29.94, −72.02 and −70.97. The control bags are absent from continuation but eligible in original measured
TRAIN. Their separation deepens in both continuations while spectrum-coupled harmful-write preference
rises on the historical fixed crossings. Job 22071 adds 10 occupied GPU-s, for 10.9 GPU-min total.
[Same-formula control64 margins](data/tmp/c2rank_20261119/discriminative/control64/margins.tsv)

