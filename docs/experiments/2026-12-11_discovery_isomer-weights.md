---
date: 2026-12-11
line: discovery
arm: isomer-weights
status: completed
result: "38151 TRAIN ≥.65 measured drawings, 441 pairs. Learned score matches 305/308 same winners. Subtracting FIT mean changed both correct 115→119, Δ+.0091 [−.0089,.0274]. Matched n=175 median pooled cosine .933, learned query .929, both 47→47."
topics: inverse, architecture, checkpoints-ema, eval-protocol
code: scripts/discovery/isomer_weights.py
scratch: data/tmp/discovery_isomer_weights_20261211/
---

## 2026-12-11 · Where does the shared winner enter the catalogue score?

### Predictions before opening weights

The [static weight reading](2026-11-07_legacy_weight-first-checkpoint-reading.md)
found strong common directions in other models. The [subsequent probes](2026-11-08_legacy_weight-space-reading-of-inverse-forward-readouts-and-poe.md)
showed that seemingly physical domain inputs could identify a library.
[38072](2026-12-11_discovery_isomer-mechanism.md) found little net change
from removing the contribution of shared explicit bits in near pairs.
[38122](2026-12-11_discovery_isomer-exchange.md) showed catalogue assigned
313/438 ≥.65 measured pairs correctly but got both rows right in 118.
It chose the same candidate on both observations in 304, including 195
positive exchanges. Other measured owners at the same formula gave a
weak centering correction. No prior measurement found isolating the
38057 spectrum mean and nonlinear structure path on these pairs.

Read only the frozen catalogue scorer from the authenticated
[38057 fit](2026-12-11_discovery_isomer-fit.md) and its physical training
projection. Compute an owner-weighted mean normalized query on the
70,902 fitting owners, before loading the separate TRAIN fold-0 receivers.
Use [weight_pairs](../../scripts/discovery/weight_pairs.py) on
`refit_model_data.receiver(plan)` with all 18,038 owners. Here the candidates
are the actual recorded owner drawings, including keys missing from the
large database. This changes both the drawing and eligibility relative to
38122. No catalogue rebuild, extra candidate, new fit, parameter search,
held-panel contact or deployment. Establish the denominators anew.

Primary set is every unordered same-formula pair of recorded Morgan-2
Tanimoto ≥.65. Include the broad population, ≥.80 and a full recorded
acquisition-bundle match at ≥.65 as controls. Replicate the 38122 exact
assignment, strict both-correct and same-winner conventions. For margin
u of A over B on A and v of B over A on B, call (u + v) / 2 the exchange
and (u − v) / 2 the intercept. The latter includes any shared spectral
features as well as a possible structure-only bias. Compare equal-weight
pairs, joining pairs through either endpoint's family. Use 4,096 paired
whole-component draws with at least 20 effective components. Report
diagnostic, conditional intervals without multiplicity adjustment.

Read the actual masses-to-hidden, explicit readout, learned query,
first structure map and residual weights. Report matrix energy ranks and
alignment of linear query-to-bit maps. Compare measured spectral,
hidden, normalized query and learned structure directions. Use the
checkpoint's exact log-odds projection L and Gram LᵀL to compute the
explicit score via a 256-dimensional representation. Keep the original
BF16 rounding of observed sparse coefficients and FP32 encoders. Verify
the compressed scores against native full-vector forward scores on close
pairs. Compute the exact contributions of the two heads to exchange and
intercept. Decompose the structure residual after the last normalization,
holding its actual denominators fixed, and distinguish that attribution
from rerunning with the residual bypassed.

Primary intervention subtracts the fitting-set mean query from both
endpoints. Test the change to both correct, holding exchange fixed. Also
subtract the deterministic no-input query or the pair-average query
using just precursor neutral mass and acquisition channels. The latter
is a privileged metadata control. Measure exact preservation of exchange.
Separately compare explicit-only, learned-only, bypassing the structure
residual, removing the learned query bias, omitting precursor/context
inputs, context alone and equalizing the two explicit bit-count denominators.
These can change exchange. Compare candidate preferences to fingerprint
cardinality and the checkpoint's fitting bit prevalence. The stored BCE
prior does not enter the ranking score directly.

Forecast 450–580 close pairs and 45–75 very close pairs. At ≥.65 predict
assignment .72, both .28, same winner .68. I expect the learned branch to
have ≥3× the RMS intercept of the explicit branch. Expect query cosine
>.75 on the learned branch. I predict the global fitting mean removes
<15% of intercept mean square and changes both correct by +.01. Removing
precursor/context inputs may shift assignments by less than .03. I expect
the nonlinear structure branch to increase intercept RMS by ≥15% compared
with bypassing its residual, with at most .04 gain in assignment. A large
positive change from subtracting a spectrum-independent direction would
motivate a different study from a loss localized to observation-dependent
interactions. A paired diagnostic cannot predict a full-ranking gain.

### Compute declaration

CPU only. Synthetic fixtures via cpujob 2 CPUs 3G, 32s, predicted
2–7 CPU-s, .68 GiB RSS, imports floor 1.5 CPU-s and .4 GiB. Main assay
via cpujob 2 CPUs 5G, 63s, estimated 9–40 CPU-s (.0111 CPU-h) and
2.2 GiB RSS. Minimum ~5 CPU-s and 1.35 GiB for signed checkpoint and
physical projections, ~49 GB sparse weight traffic and ~0.2 TFLOP on
the query and structure networks. Use a representative input slice
inside this single job for a measured projection rate, then consume those
same activations. No repeated dense structure or score store. Keep only
the aggregate and integrity hashes. Total grant .08 CPU-h.

### 2026-12-11 · Prior to the checkpoint read

38150 passed all five synthetic checks including rank-deficient explicit
matrices, exact native scores and cosines, nonzero normalization biases,
decomposition and paired counterfactuals. Peak .45 GiB anonymous. The
shared score-independent roster 75c64b8c reports 42,765 pairs and 441
at ≥.65, below forecast. Retain all thresholds. Use the original assay
limits and two granted CPU threads with single-thread NumPy reductions.

### 2026-12-11 · Checkpoint and outcomes

[38151 report](../../data/tmp/discovery_isomer_weights_20261211/report.json)
34daa8395015a838e66d1611394c4e9d56e3cb9c302cafa54332942f8d14e366,
[script](../../scripts/discovery/isomer_weights.py) 3d53d5d6. Frozen 38057
weights 4f5c38a4bfd522b706d83be69086e5f54b71732094404df8a7f35455a710a4c6,
catalogue arm only. Independent reference means on the 70,902 authorized
training owners have hashes 43fb13e2 and 8a052fbb. The role boundary
preceded any receiver read. On all 823 receiver owners in the ≥.65 set,
the native full-vector forward agreed with the compressed calculation
on every direction and assignment. Maximum absolute margin error 3.67e−6.

| Measured drawings on TRAIN fold 0 | Pairs | Assigned correctly | Both independent choices correct | Same winner | Positive exchange among same winners |
|---|---:|---:|---:|---:|---:|
| All compositions with peers | 42,765 | 42,531 | 41,128 | 1,600 | 1,403 |
| Morgan-2 ≥.65 | 441 | 319 | 115 | 308 | 204 |
| ≥.65, matched entire acquisition bundles | 175 | 130 | 47 | 125 | 83 |
| ≥.80 | 47 | 33 | 13 | 31 | 20 |

The 441 rows span 376 formulas and 330 connected family components
(171.35 effective). Assignment .72336 [.67835,.76651], both correct
.26077 [.21889,.30230]. The matched 175 have 154 components
(122.01 effective). Assignment .74286 [.67647,.80769], both correct
.26857 [.20468,.33520]. Only 1.09 effective components remain after
linking the broad population. Comparing this 441 with 38122's 438 as
if three rows were added would be invalid. Changing from the indexed
representative to the recorded drawing can change similarity and score.

### 2026-12-11 · What the matrices actually do

The 65,536 × 256 spectral input map has squared-singular-value
participation rank 161.3. Its first four modes carry 7.25% of weight
energy. Median row norms were .903 for fine fragments, .980 fine losses,
.614 nominal fragments, .626 nominal losses, .610 precursor, .847
isotopes, .752 polarity and .711 context. These are parameter scales.
Activation frequency and intensity matter for realized influence.

The 9,216 × 256 log-odds map L has participation rank 135.5, the
256 × 256 learned query map Q 135.0 and the 256 × 9,216 first
structure matrix W 99.0. Their first four energy shares are 9.1%,
5.0% and 9.6%. The flattened cosine of L and WᵀQ is .362. These
two linear contributions share some directions before normalization
and residual transformations. The query bias norm is .690.

For explicit fingerprint b and hidden spectrum h, the explicit score is
40 times the inner product of h and Lᵀ(b / ‖b‖), divided by ‖Lh‖.
LᵀL gives the denominator and preserves the geometry of Lh in 256
coordinates. The second term is 24 times the cosine of Qh plus its
bias and the learned structure representation. The prior buffer affects
the training BCE logits. It is absent from the deployed score expression
of this research model.

| Median pair cosine | Pooled input | After mass projection | Hidden | Explicit query | Learned query | Full fingerprints | First structure projection | Final learned structure |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | .170 | .194 | .171 | .556 | .077 | .334 | .090 | .025 |
| ≥.65 | .847 | .866 | .846 | .914 | .834 | .824 | .778 | .749 |
| Matched ≥.65 | .933 | .941 | .934 | .964 | .929 | .819 | .776 | .743 |

For the learned score alone let d be the difference of the two normalized
structure vectors. To solve both choices, (qA − qB) · d must exceed
the absolute value of (qA + qB) · d. Learned queries have norm 24,
so the common-to-difference norm ratio is √((1 + r)/(1 − r)), where r
is their cosine. At these median cosines the ratios are 1.08, 3.33 and
5.21 respectively. Thus on the matched median geometry the difference
direction needs over five times the absolute angular alignment of the
common direction, and the correct sign. The explicit score has an
analogous requirement with ratio 7.37 in the matched group. The full
decision combines the two signed scores.

Close observations already share most of their direction at the input
to this network, after peak processing, pooling, token truncation and
normalization. This measurement cannot say which of those steps lost
information, or whether the original acquisitions contain recoverable
peak differences. The learned query retains approximately this high
cosine on close pairs while it has very low cosine on broad pairs.

### 2026-12-11 · Shared winner and the structure path

The following contributions on 441 close pairs use the actual terminal
normalization denominator. For the first structure path and residual,
center each term over the hidden coordinates, then use the realized
final layer normalization gain and standard deviation and the realized
output norm. Keep the final normalization bias separate. This gives an
exact additive score decomposition. A projection share is the dot product
of a part with the total divided by the total squared norm. Correlated
parts can share the same evidence. These shares describe the fitted
scores and are not unique causal variance allocations.

| Term | Intercept RMS | Exchange RMS | Intercept projection | Exchange projection | Signed agreement on 308 same winners |
|---|---:|---:|---:|---:|---:|
| Full score | 1.7745 | 1.4602 | 1 | 1 | 308 |
| Explicit score | .4007 | .2486 | .1111 | .1415 | 220 |
| Learned score | 1.6155 | 1.2612 | .8889 | .8585 | 305 |
| Within learned, first affine map and normalization | 1.4728 | 1.1698 | .7869 | .7942 | 290 |
| Within learned, residual update | .4198 | .1473 | .1020 | .0643 | 210 |
| Within learned, terminal normalization bias | .0004 | .0001 | ≈0 | ≈0 | 126 |

The learned contribution dominates both the shared preference and the
successful exchange. At matched ≥.65 its intercept sign agrees with
124/125 shared winners. In the primary 441, the denser fingerprint wins
155/296 same-winner comparisons with unequal counts. The larger mean
active-bit fitting logit wins 161/308. Neither proxy explains most choices.

### 2026-12-11 · Counterfactuals

| Intervention | Assigned / 441 | Both / 441 | Both gained | Both lost |
|---|---:|---:|---:|---:|
| Frozen | 319 | 115 | 0 | 0 |
| Subtract fitting mean | 319 | 119 | 11 | 7 |
| Subtract zero-input query | 319 | 91 | 25 | 49 |
| Subtract pair-mean metadata-only query | 319 | 99 | 28 | 44 |
| Explicit alone | 308 | 99 | 37 | 53 |
| Learned alone | 317 | 108 | 8 | 15 |
| Recompute after bypassing structure residual | 322 | 121 | 17 | 11 |
| Remove learned query bias | 319 | 115 | 2 | 2 |
| Remove precursor and context channels | 323 | 114 | 9 | 10 |
| Precursor and context only | 245 | 23 | 17 | 109 |
| Equalize the two explicit bit-count denominators | 316 | 111 | 3 | 7 |

On the training complement the squared norm of the mean normalized
query takes 41.27% of explicit query energy and 1.55% of learned query
energy. The predeclared combined subtraction removed 2.99% of total
intercept mean square and changed both correct by +.00907
[−.00891,.02737], close to the forecast but unresolved. On the matched
175 it changed 47 to 47 [Δ−.02976,.03261]. Exchange stayed fixed in
all three subtraction probes. The zero-input response increased
intercept power and reduced both by .05442 [Δ−.08776,−.02040].

Recomputing the structure output without its residual reduced learned
intercept RMS from 1.616 to 1.439. Including the residual thus increased
RMS by 12.3%, below the predicted 15%. Bypass changed both by +.01361
[−.01159,.03944], and changed the matched subset from 47 to 44. These
results do not establish a beneficial component deletion. The large
shared direction appears especially within close observed pairs. A
model that learns the *difference* between close observations still
needs to calibrate the two individual choices against that local common
direction. The broad fit mean and a synthetic null spectrum failed to
remove most of it.

38151 used 12.38 process CPU-s, 8.07 s measured execution, 1.982 GiB
peak RSS and 1.490 GiB anonymous. The first 4,096 fit projections took
.060 s, full fit projection 1.123 s and receiver projection .204 s.
No GPU. The aggregate report is 53,700 bytes. No new candidate, model
or dense score artifact was stored.
