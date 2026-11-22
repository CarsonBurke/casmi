---
date: 2026-11-20
line: legacy
arm: d27-original-wave-one-exact-reach-on-the-96-far-c3-dev
status: legacy
result: unknown
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18456 at b2b89c7b
---
### D27 · Original wave-one exact reach on the 96 far C3 dev misses (2026-11-20)

Replayed D14's blind same-W1-formula selection of up to four listed and
four written .510 parents per query on the 96 D24 far C3 full-roster
misses. The one rate-ordered wave sees at most 768 exchanges per query.
Only the development cohort gate and the exact competition key match
use evaluation labels. No second wave, spectral analogue parents or
candidate scoring enter the pass.

| Materialized drawing cap | Novel key cap | Mean realized keys | Exact hits / 96 |
|---:|---:|---:|---:|
| 24 | 16 | 14.24 | 10 |
| 128 | 14 | 13.51 | 9 |
| 128 | 16 | 15.40 | 10 |
| 128 | 32 | 30.40 | 13 |
| 128 | 64 | 59.40 | 13 |
| 128 | 128 | 104.43 | 15 |

The original D14 budget reaches 10 truths, one above the predicted
3–9. The wider version reaches another five at 104.43 mean keys.
D24's broader two-wave search reached 21 under the same 128-key cap.
That comparison does not isolate the contributions of analogue parents,
cross-formula parents and the continuation wave.

The pass used 761 parents, inspected 14,742 constructions and
shortlisted 11,137 drawings with zero fallback products.
The registered caches left three chunks of new metric keys to
certify. The job used 47.94 scoped CPU-s, about 38 s wall, 1.64 GiB
main RSS and 1.36 GiB scoped anonymous. CPU use was below the
cold-work floor forecast because the proposed drawings largely
reused exact certificates. No sealed-panel access or GPU work.
[Predictions](data/tmp/denovo_wave1_reach_20261120/PREDICTIONS.md) ·
[Exact reach receipt](data/tmp/denovo_wave1_reach_20261120/result.json).

The public raw-reader check 22097 passed on all 43,076 views and all
four archives, with identical slots and masks. The shared-execution
reader took 9.74 s versus 9.62 s for the integrated control, at
1.19e-6 nats maximum error and zero median. The job occupied 26 s
including both processes, with 62 CPU-s and 3.1 GiB anonymous peak.
The final checkout passed 55 focused CPU tests. The native F wrappers
share `fread.Stream` and `fread.score_batches`, and the rerank wrapper
imports its own checkout's tracked challenge module.

[Cold checkout breakdown](data/tmp/f0_one_reader_20261120/panel/baseline-profile.json) ·
[H2D and steady launch intervals](data/tmp/f0_one_reader_20261120/device.json) ·
[Archive build](data/tmp/f0_one_reader_20261120/build/build.json) ·
[Staged parity](data/tmp/f0_one_reader_20261120/qualified/verify.json) ·
[Automatic dispatch](data/tmp/f0_one_reader_20261120/dispatch/dispatch.json) ·
[Public raw paired read](data/tmp/f0_one_reader_20261120/raw-verify.json)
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
