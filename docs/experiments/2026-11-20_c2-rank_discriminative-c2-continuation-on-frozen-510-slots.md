---
date: 2026-11-20
line: c2-rank
arm: discriminative-c2-continuation-on-frozen-510-slots
status: legacy
result: keep .510: discriminative c2 continuation fails gates, native judge MLE -.00142 [-.01602, +.00998], MLE+listwise -.00604 [-.02190, +.00723]; the 118 -> 64 peak quota explains 90% of the untouched -.00648
topics: writer, decision-layer-2q, training-recipe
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
**Untouched c2 at the released 118-peak quota.** Job 22077 scores the same original checkpoint on the same
1,347,720 raw finite likelihood requests and 935,017 compatible movable .510 slots with a BF16 encoder and
true FP32 decoder. FP32/118 versus the historical BF16/118 .510 path gives −.00062 native judge
[−.00172, +.00019], −.00121 C2 and +.00009 C3. Holding the current FP32 reader fixed, FP32/64 minus FP32/118
gives −.00586 judge [−.01832, +.00255], −.00877 C2 and −.00539 C3. The quota accounts for 90% of the
−.00648 aggregate point loss, with the paired quota interval spanning zero. The p99 absolute raw q
change is 10.68 nats for quota and .69 nats for the matched-quota read path. The latter comparison
includes possible implementation differences between the archived and current decoder. The experiment
has no BF16/64 cell. Neither 64-peak continuation qualifies for deployment or H1 transfer.

The extra read occupied 182.2 GPU-s, for 13.96 GPU-min across the complete experiment. It used 1.73 GiB
peak allocated device memory and 2.56 GiB anonymous RAM per casmi.usage.
[Quota decomposition and matched support](docs/history/c2rank-discriminative-2026-11-20/quota_precision.json)

**CPU calibration follow-up.** A single scalar on the standardized q score was fitted independently for
each checkpoint across the five sealed formula folds. All occurrences of each truth key stayed in one fold.
The scalar maximized native judge MRR@25 on the four complementary folds over the registered 15-point grid
and was used only on the held-out fold. The calibration matched the original issuer at weight 2 and Astra's
held-out replay exactly. A global positive temperature cancels in the existing query/formula normalization.

| Calibrated arm | Native judge Δ [95% interval] | Native C2 Δ | C2 firsts won / lost | Native C3 Δ | C3 firsts won / lost |
|---|---:|---:|---:|---:|---:|
| Untouched FP32/64 | −.00738 [−.02172, +.00411] | −.00162 | 10 / 22 | −.01580 | 4 / 18 |
| MLE/64 | −.00405 [−.01898, +.00811] | −.01328 | 20 / 47 | +.00205 | 22 / 19 |
| Listwise/64 | −.01740 [−.03674, −.00204] | −.00706 | 16 / 43 | −.03456 | 12 / 25 |

Relative to each arm's fixed weight 2, calibration changes native judge MRR@25 by −.00091 for the untouched
checkpoint, −.00263 for MLE and −.01136 for listwise. The result supplies no deployment candidate and
no basis for the conditional longer fit. The calibration used 59.75 CPU-s, 1.89 GiB anonymous peak, and zero
GPU. [Fold weights and calibrated placement](docs/history/c2rank-discriminative-2026-11-20/calibration.json)

**Listwise CE contribution.** CPU backward on two original 16-list minibatches reconstructs both terms
with the shared truth-token denominator. At initialization CE was 32–38% of combined loss and its
full-parameter gradient L2 was 59–80% of the MLE gradient. The respective gradient cosines were
+.62 and +.88. At final listwise weights the loss share fell to 9–13% and the norm ratio to 16–27%.
Truth softmax probability exceeded .99 on 29 of the 32 probed final training lists, versus 2 of 32
at initialization. The CE term engaged and largely agreed with the MLE direction initially. These
endpoint probes use CPU BF16 encoding plus FP32 decoding, and the original combined-loss logs do
not recover component trajectories or establish sensitivity to CE weight, learning rate or step count.
The probe used 332.64 CPU-s and 5.84 GiB anonymous peak with six threads and zero GPU.
[Loss and gradient probe](docs/history/c2rank-discriminative-2026-11-20/loss_gradient_probe.json)

