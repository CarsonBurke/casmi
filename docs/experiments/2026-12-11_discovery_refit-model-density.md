---
date: 2026-12-11
line: discovery
arm: refit-model-density
status: completed
result: "TRAIN family fold 0, 18,038 owners. Removing the family-specific active-count term from Stage A drops wide .35309→.07383 and M2 .42077→.27146. Pure cosine .00288 wide and .00369 M2."
topics: inverse, retrieval-recall, eval-protocol, metric-key
code: scripts/discovery/refit_model_density*.py, tests/test_discovery_refit_model_density.py
scratch: data/tmp/discovery_refit_model_density_20261211
---

## 2026-12-11: refit-model-density (discovery)

### 2026-12-11 · Before frozen decomposition

[38073](2026-12-11_discovery_refit-model-history.md) measured −.06768
for adding three families to the historical Stage-A retrieval head but
+.04866 under the joint architecture. [A previous normalization test](2026-11-27_specworld_substructure-v7-frozen.md)
reduced null-score magnitude dependence on active-bit count but increased
right/null rank correlation. A subsequent retrieval hypothesis must keep the
query fixed and examine the actual scoring terms.

Use only the two frozen 38062 Stage-A components, no re-fit. Their exact
raw score is the learned weighted cosine plus a learned positive scale
times the sum of clamped logits at active fingerprint positions. For each
query and fingerprint family separately, subtract that family's mean
clamped logit from each active term. This removes precisely the sum over
families of mean logit times count and preserves the within-family
logit contrasts. It removes neither count dependence in the cosine nor
count correlations in the remaining contrasts. Also remove the entire
logit contribution as a second fixed treatment. Neither treatment changes
the slate, training or supplied composition. No mixing, data fit or use
of receiver outcomes to choose a weight. Descriptive after 38073.

Prediction for all 18,038 TRAIN owners including misses. Wide centered
score improves by +.035 to .388, M2 changes by <.03 in magnitude, and
cosine alone on wide improves by +.02. Assign .7 probability that removal
of the count term helps wide more than M2. If both centered scores fall,
test whether the channel counts are a useful prior or the residual query
scores favor dense structures by construction. Report frozen results only,
with paired family-cluster intervals conditional on the fit. Keep the ≥.80
closest-rival control. Don't use the outcomes to tune a weight.

Reuse the exact streaming axes and score receipt from 38069. Require full
native reproduction or explicit discrepancy diagnosis before interpreting.
Predeclare the order across both inputs as original, centered, cosine.
Synthetic CPU checks via cpujob 2 CPUs 3G 33s, forecast 2–7 CPU-s / .7 GiB
RSS versus 1 CPU-s and .4 GiB import minimum. GPU cost based on 38068
and 38069, same frozen models and smaller encoded work, one additional
per-family count projection. mlq + gpuscope priority 2, 2 CPUs, 6G host and
8G VRAM. 39s limit. Forecast 12–24s, .0067 CPU-h, 3.9 GiB RSS, 5 GiB VRAM,
floor ~8s / 3 GiB host / 3.5 GiB device for 24 GB packed transfer and
2.12 GB six-arm tape. CPU-only paired grade via cpujob 2 CPUs 6G 63s.
Forecast 14–31 CPU-s, .0086 CPU-h / 3 GiB RSS, floor ~10s / 2.4 GiB
using the precomputed 38041 geometry and 38073 measured reduction time.
Retain compact reports, checksums and orders only.

### 2026-12-11 · Frozen before grading

38077 passed exact synthetic channel decomposition and equal-count contrast
checks. 38079 sealed SHA256
`7533b8bf22f9b785f41c20265468ceda9e1e4552faaa83c8a07a1b3cc25e16d3`,
scores `4d82d400f68f5821d2d7567e7248f82c6dfa283709ec37c3e491c57626762477`.
13.09 wall s, 10.95 CPU-s measured before writing the output, 3.83 GiB
RSS, 6.11 s stream including 3.22 s reading candidates. Before touching
outcomes require bitwise reproduction of both entire native score rows
from 38069. Reuse 38041 controls and 4,096 paired family draws. Repeat CPU
fixture checks with the published reader and declared CPU bounds.

### 2026-12-11 · 38082 read

38081 passed three tests. 38082 exactly reproduced all 176,342,868
native scores **bitwise** before opening any target. The forecast failed.
Wide decreased by .27926 instead of improving by .035. M2 fell by .14931,
exceeding the .03 forecast. No evidence from these interventions supports
the proposed remedy. Neither shows the standalone value of a count prior.
The learned terms can compensate each other.

| Input | Native RR | Remove count | Δ paired family 95% | Cosine only | Closest win ≥.80 native / centered / cosine |
|---|---:|---:|---|---:|---|
| M2 | .42077 | .27146 | −.14931 [−.15538, −.14324] | .00369 | .58140 / .51308 / .51841 |
| Wide | .35309 | .07383 | −.27926 [−.28674, −.27178] | .00288 | .58624 / .48547 / .47432 |

Signed `grade/grade.json` SHA256
`25d394c18966ed9720fb2be6b56681ca2da116aa49533bef53e4a97ed411d71b`,
ordinal order `4ac137fe93306ad4819da0cd406ae3db01b3fe993d51e1743c8111061a31ec26`.
7.85 CPU-s and 3.75 GiB mapped RSS, .45 GiB peak anonymous. Mapping the
two original tapes together for exact hashes explains the extra .75 GiB.

### 2026-12-11 · Before checking interaction among terms

The near-zero cosine-only result motivated one further decomposition.
No record directly testing cancellation in this score was found. Use the
already published 38079 score rows only. Recover NB as native minus cosine,
count as native minus centered, and residual as centered minus cosine.
Use float64 differences of published float32 values and check original
native, centered and cosine means. Predict the raw NB branch will be
weaker than native by at least .03 at either width, despite near-zero
cosine RR, and median within-query NB and cosine correlation below −.5.
Expect count-only RR under .03 and negative correlation of count and
residual, especially wide. Measure the ratio of native score variance
to sum of branch variances. No optimized mixture or new observation.
CPU only, cpujob 2 CPUs 5G 48s, expected 9–24 CPU-s (.0067 CPU-h),
2.8 GiB mapped RSS vs ~4 CPU-s/2.4 GiB floor scanning the signed 2.12 GB
tape, aggregating 176M comparisons and scalar products. Fixture budget as above.

### 2026-12-11 · 38089 cancellation read

38087 passed four tests. 38089 reproduced the native, centered and cosine
aggregates exactly. Every column below uses all 18,038 owners and the same
expected tie rule. The raw NB component is recovered by subtracting the
cosine branch from the published sum. Last two columns are medians across
18,030 owners with nonconstant branch scores, computed within each formula
slate separately. Ratios divide variance of the sum by the sum of variances.

| Width | Count alone RR | Residual RR | NB RR | Cosine RR | Native RR | NB / cosine correlation | Variance ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| M2 | .00903 | .32788 | .27890 | .00369 | .42077 | −.8292 | .1990 |
| Wide | .00903 | .20044 | .22677 | .00288 | .35309 | −.9400 | .0734 |

Adding the cosine term to NB improved M2 by .14187 [.13501, .14874]
and wide by .12632 [.11901, .13362]. Both changes exceeded the forecast.
The count contribution and residual also covary negatively (median −.342
M2 and −.616 wide). The cosine term has almost no retrieval power in
isolation yet cancels substantial variation in the NB scores. These trained
branches must be judged together. This cancellation could leave rankings
sensitive to transfer, but these correlations do not establish what caused
the weaker wide grade. No mixture was chosen from these data.

38089 used 4.91 CPU-s and 2.76 GiB process RSS. `terms.json` SHA256
`2fe4342ae23e2727300993749bb2bc8216dcdb276f89dcc58252adb5fb742058`.
Retain 10,934,680 bytes of receipts, ordinal orders and summary statistics.
The full 38069 and 38079 diagnostic score files have completed their last
reads. Recheck their SHA256 and retained receipts by bounded sequential
reads before retirement. CPU cap 1 CPU 2G 24s, estimate 2–5 CPU-s and
.1 GiB RSS, floor ~1.5 CPU-s for 3.17 GB of SHA256 and .02 GiB working set.
Leave the 38008 tape and shared catalogue available for current experiments.

38098 verified both tape digests, seals and compact order hashes before
retiring only the two temporary score files. Retained sizes confirmed at
10,934,680 bytes here and 286,160,905 bytes for [38073](2026-12-11_discovery_refit-model-history.md).
Sampled .93 CPU-s and .01 GiB anonymous.

Host gpulog sampled 38079 at 122 W and 2.1 GiB. Its sampling window
includes setup and serialization.
