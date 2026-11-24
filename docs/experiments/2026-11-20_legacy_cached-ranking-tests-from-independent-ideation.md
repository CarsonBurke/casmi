---
date: 2026-11-20
line: legacy
arm: cached-ranking-tests-from-independent-ideation
status: legacy
result: cluster-hedge rerank null (.510 judge MRR -.00038 [-.00124,+.00023]); LSE vs arithmetic f0 +.00070 judge [-.0127,+.0122], both lose to raw f0 on weighted headline; standalone substitutions closed
topics: ranker-gbdt, popularity
parent: Centred-f0 fixed lookup packages
moved_from: ABLATIONS.md line 15280 at b2b89c7b
---
### Cached ranking tests from independent ideation

**Predictions before CPU reads.** For #9, candidate truth events are mutually exclusive. Conditioning on the failure of earlier slots rescales every remaining calibrated probability by the same denominator. Diversity can help here only by correcting miscalibrated scores. Try a cluster-size adjustment and a separate repeated-cluster penalty, including the no-change arm. Build greedy non-chaining Morgan .7 clusters from registered arrays. Test the exact .510 issued keys with rank-derived scores and the W1 top-100 roster with served scores. Choose strengths on four formula-family folds and evaluate on the fifth. Expect −.003 to +.006 judge MRR on .510, with many ties near the no-change arm. Estimated .009 CPU-h (minimum .003 for projected FP reads, one cluster pass and candidate ranks), .72 GiB scope anon (minimum .19), 0 GPU.

For #1, match rival and truth on the same complete exact placebo donor bags and equal-weight donor identities. Compare native f0 against arithmetic adjustment and log-mean-exp adjustment at a fixed beta grid (nats per view). This cached edge diagnostic is conditional on listed W1 blockers and uses corpus donors. Expect beta near 1 to change the arithmetic correction by under .02 nats on average, and large beta to be noisier. Estimated .004 CPU-h (minimum .001 for the physical pair joins and segmented reductions), .65 GiB anon (minimum .22), 0 GPU. Full fixed-bank LSE can reuse the eventual f0 scalars.

The first cluster run passed .510 rank parity and stopped at a duplicate aggregation alias. For the corrected replay predict the same results and memory envelope with up to .009 CPU-h (minimum .003), 0 GPU. The compiled reorder kernel is reused.

**Cluster-hedge outcome.** No useful ranking gain. The exact .510 top-25 rerank gives −.00038 judge MRR (90% formula-family interval [−.00124,+.00023]) and −.00020 uniform. W1 top-100 gives +.00015 judge [−.00349,+.00439] and −.00047 uniform. No-change replays both archived orders. The .510 test uses rank-derived scores and can only reorder existing 25 keys. W1 can move keys out of or into its top 25. There are 38 unmatched registered fingerprints on .510 and none on W1. CPU was 8.86 s with .646 GiB scope anon. Sparse mmap faults also charged 12.52 GiB file pages. Use random-access advice for the repeated fit. Predict .009 CPU-h at most (minimum .003), .72 GiB anon and less irrelevant mapped file traffic, 0 GPU.

**Cached exact-donor LSE outcome.** On 7,138 paired edges over 611 queries the arithmetic reconstruction matches the frozen fit. At beta 1 the judge-weighted rival-minus-truth offset for the 2,000 same-origin far edges grows .09036→.10531. The extra corrected wins are +.0178 [−.0201,+.0528] by formula-family cluster. Across all edges the win change is +.0121 [−.0080,+.0301], and absolute individual margin change is .122 nats per view despite near-zero signed mean. Beta 4 changes same-origin far wins +.0328 [−.0136,+.0756]. Earlier selection of W1 blockers limits this assay to paired relative margins. It does not price full-list MRR. The cached read used .265 CPU-s, .152 GiB anon and 0 GPU.

**Prediction before fixed-bank LSE replay.** 21840 finished with 395,895 reads, zero unread, six archived controls at .0003985 median and .0014241 maximum, 135.62 s scoped and 2.95 GiB anon. Compare frozen beta 1 to arithmetic on the identical fixed bank and available W1 formula slots, using the same two-observation shrinkage in each recipe's own moment space. Expect −.005 to +.005 judged MRR for beta 1 vs arithmetic, based on the exact-donor edge noise and the frontier's four-donor cap. Estimate .006 CPU-h (minimum .002 for projected joins and rank reductions), 1.2 GiB anon (minimum .27), 0 GPU.

An import-time syntax error stopped the first fixed-bank replay before loading data. Corrected the call and retained the original forecast.

**Prediction before analog cap replay.** Build 64/128 peak variants on the exact registered 21,931-donor roster, with both query and donor capped separately after the same cleaning as the main bank. Retain chemistry, acquisition order, and conditions. The original 1% floor may leave few rows affected above 64. Estimate .008 CPU-h (minimum .002 for one clean per physical acquisition and two deterministic match passes), .58 GiB anon (minimum .16 for selected peak/pointer payload and reusable cleaning), 0 GPU. This read prepares matched judge inputs.

**Fixed-bank outcome.** The matched slot replay gives judge RR@25 .55437 W1,
.39130 raw f0, .36123 arithmetic and .36192 beta-1 LSE. Uniform values are
.57237, .39522, .34144 and .34801. LSE gains +.00070 judge [−.01273,+.01217]
and +.00657 uniform [.00143,+.01150] against arithmetic, with identical raw
control and complete-coverage counts. The eligible slot subset still sits
in the full incumbent roster and every query counts. In NP C3, raw and W1
are .31529 and .31604. Enveda-180 C3 uniform is .15456 raw and .16504 W1.
Arithmetic and LSE lose to raw on the weighted headline. Close the standalone
substitutions. Use raw f0 alongside centre and support in the fitted
PairTable arms. The pure-frontier arm controls the serving-selection bit.
The comparison used 9.09 CPU-s, 1.36 GiB scope anon and 0 GPU. The compact
joins exceeded the 1.2 GiB anon forecast by .16 GiB, with both query-feature
frames and rank arrays alive during the paired read. [Results by pool/class](data/tmp/cached_rerank_20261120/fixed_lse.json)

The cluster replay with random-access advice matched every saved result.
It used 9.27 CPU-s and .541 GiB anon, with 4.10 GiB file pages charged at the
anonymous peak. The first pass charged 12.52 GiB at its anonymous peak.
Page residency varied across the two runs.

**Analog cap outcome.** Both banks retain the same 21,931 donor rows and
conditions in their original order. With identical 1% cleaning, the caps
differ in 2,651 donor alignments. There are 509,462 and 600,889 query-side
peak rows in the 64- and 128-cap banks. The CPU comparison cleaned each of
the 25,308 distinct acquisitions once and used 5.30 CPU-s, .416 GiB scope
anon and 0 GPU. [Peak cap receipt](data/tmp/judge_analog_20261119/peak_caps.json)

**PairTable handoff.** Job 21852 succeeded after the CPU publisher moved to
priority 3. The canonical symlink and the frontier path resolve to the same
table. All 1,382,499 keys match PairTable. All 123,690 frontier bits match
the frozen selection, including rows with missing f0. Raw is available for
1,382,497 rows, direct centre support covers 102,447 rows, and 1,199,484 have
direct or family support on at least one native acquisition. Publication
used 3.66 scoped CPU-s and 1.25 GiB anon. The full-cache gate remains the
matched fitted judge comparison. [Publication receipt](data/tmp/f0_centre_20261119/frontier/publish.json)

