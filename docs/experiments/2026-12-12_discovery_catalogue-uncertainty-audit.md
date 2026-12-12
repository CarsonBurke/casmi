---
date: 2026-12-12
line: discovery
arm: catalogue-uncertainty-audit
status: completed
result: "39691 exact synthetic subsets. Moment removed all 84 sign reversals across 919 cells and cut median L1 gradient bias .03029→.00977. Individual gradient MSE increased .04745→.05166."
topics: inverse, neural-ranker, training-recipe
code: scripts/discovery/catalogue_uncertainty_audit.py, tests/test_discovery_catalogue_uncertainty_audit.py
---

## 2026-12-12 · Can a variance correction reward a wrong answer?

Search for 38318, 38328, 38350 and 39580 found the [rare-rival pressure bound and high-variance failure](2026-12-12_discovery_risk.md), [limited replay](2026-12-12_discovery_adaptive-fit.md) and [full family-blind FIT tape](2026-12-12_discovery_fit-structure-issue.md). A search for sample variance found no prior record of this correction. Test the [proposed retrieval loss](../ideas/crossfit-catalogue-mass.md) as a mathematical estimator on synthetic finite inventories. No model, catalogue, grade, split or protected inputs here.

### Formulation

All logits are current scores. The exact part A includes the target, measured rivals and up to eight retrieved unmeasured identities. The other M unmeasured identities have exponentiated scores w. A size-32 simple random sample without replacement over both unmeasured groups contains k residual identities after duplicates with the exact head are removed. Conditional on k these k form a uniform residual subset. Its partition estimate Z = A + (M/k) sum w has conditional variance estimated by V = M² (1−k/M) s²/k using unbiased sample variance s². The head membership and logits are fixed for this expectation. Actual optimizer weights depend on earlier draws.

Compare three negative-log-likelihood normalizers against exhaustive log mass. The target subtraction is identical in all three.

- Ordinary log Z.
- Delta correction log Z + r/2, r = V/Z².
- Moment correction log Z + log1p(r)/2. This equals log(Z²+V)/2 and matches the same first-order Jensen correction. The sample ratio remains noisy.

Let p denote each sampled tail contribution (M/k) w / Z, P their sum and b = 1−k/M. Then r = b (k sum p² − P²)/(k−1). Use r=0 for exact enumeration, including an empty tail. Under production geometry either the draw is exhaustive or k≥24. The delta gradient on sampled rival j is p_j times [1−r+b(k p_j−P)/(k−1)]. A single huge term can push this below zero for smaller rivals. The moment gradient is p_j times [1+b(k p_j−P)/(k−1)]/(1+r), nonnegative for k≥2. Its exact-term gradient is the ordinary exact-term probability divided by 1+r. In Z²+V all exponential coefficients are nonnegative, as the diagonal factor is 1+b and the off-diagonal factor is 1−b/(k−1). Hence the moment normalizer is convex in logits. Both corrections vanish with constant residual masses.

### Test and predictions

Compress all subsets by two hypergeometric counts, overlap with the eight exact identities and observations of a strong stratum in the residual population. Compare expected log errors, L1 distance of expected gradients to exhaustive gradients and mean squared Euclidean gradient error on individual logits. The exact part is one aggregate logit of mass one. This preserves expected-gradient L1 distance and upper bounds its contribution to squared error. For a small heterogeneous fixture, independently enumerate literal subsets and differentiate all sampled logits by finite differences. Include an empty tail, single-element and full enumeration, equal masses and a rare dominating rival.

Use M in 25, 48, 128, 256, 1024 and 10000. Strong counts are the distinct values 1, 2, 4, 8, 16, floor(1%, 5%, 10%, 25%, 50% of M), at least one. Cross the two total masses in .01, .1, 1, 10, 100, retaining stronger per-rival mass in the strong stratum. These are stress cases without a data-frequency interpretation. Predict moment strictly improves expected-gradient L1 bias in at least 70% of unequal-mass cells versus ordinary, with some cells showing worse gradient squared error. Predict at least one reversed delta gradient and no moment reversals. For one residual rival tying the exact mass with 9,999 weak masses of one millionth each, expected strongest-rival gradient under the moment rule must stay below .65% of exhaustive. A nonnegative normalizer gradient with unit sum can charge at most unit mass on inclusion and zero otherwise.

One CPU via cpujob. Fixtures 2 GiB cap, 22s, estimated 2–4 CPU-s, .85 GiB peak RSS, .45 GiB anonymous versus 1.4s, .4 GiB import floor. Full synthetic sweep 2 GiB cap, 17s, estimated .5–3 CPU-s, .14 GiB RSS vs one NumPy import plus under 1,500 cases and at most 297 count states per case, .12s and .04 GiB minimum. Combined below .002 CPU-h, zero GPU-s. No persistent data outputs.

### 2026-12-12 · Exact finite subset results

39690 passed all 11 [fixtures](../../tests/test_discovery_catalogue_uncertainty_audit.py) in .13 pytest seconds with .01 GB sampled anonymous. 39691 [sweep](../../scripts/discovery/catalogue_uncertainty_audit.py) used .166 process CPU-s, .037 GiB peak RSS and .018 GiB sampled anonymous. Across 919 unequal-mass cells both corrections reduced absolute mean log error and L1 bias of expected gradients versus ordinary in every cell. Both increased expected squared error of individual logit gradients in every cell. The grid gives each synthetic inventory equal weight.

| Median | Ordinary | Delta | Moment |
|---|---:|---:|---:|
| Absolute mean log error | .021344 | .002344 | .002658 |
| Expected-gradient L1 error | .030291 | .007326 | .009775 |
| Expected squared gradient error | .047448 | .052225 | .051658 |
| Cells with a negative rival derivative | 0 | 84 | 0 |

The most frequent sign reversal occurred with M=10,000, 100 rivals totaling 100 and 9,900 totaling .01, probability .23483. The derivatives there were tiny, down to −3.63e−8. The largest moment improvement in L1 was .23995→.14188 at M=256 and eight high rivals, total mass 100 per stratum. With 1,000 high rivals among 10,000 and .9 per stratum, expected strongest-rival pressure rose from 94.31% to 99.39% of exhaustive. A single tied rival amid weak alternatives got .6406%→.6416%, near the inclusion ceiling. The stress cases support explicit coverage of rare rivals and a monotone correction for diffuse competition. They do not establish training gain. Head selection, parameter-space gradient correlations and the actual score distribution remain material.
