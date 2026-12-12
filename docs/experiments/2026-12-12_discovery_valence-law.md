---
date: 2026-12-12
line: discovery
arm: valence-law
status: completed
result: "41050 among 4 newly reached genuine targets, 40125 median rank 87→5.5, top25 0→3, firsts 0→1 with chemistry + products. Separate additional proposal lists only."
topics: generation, writer, c3-absent-truth, dev-panels
code: scripts/discovery/valence_law*.py, tests/test_discovery_valence_law*.py
scratch: data/tmp/discovery_valence_law_20261212/
---

## 2026-12-12 · Rank newly reachable graphs by all neighborhoods and all ion assignments

Searches for environment frequency and physical kernel found no measured prior on the least familiar neighborhoods of each whole proposal. [40877](2026-12-12_discovery_valence-junction.md) evaluated association at a particular created bond. [40733](2026-12-12_discovery_rel-branch.md) verified relative changes after measured product projection on legal edits. [41012](2026-12-12_discovery_valence-exchange.md) reached four extra genuine prospective answers in the new recombination menus, none among the first 25 of the joint generated arm. Compare the existing signed 40125 scores to a frozen estimate of structural plausibility and carrier-aware products on the same 692,090 drawings. Use exact skeleton checks as before. No individual prospective output reaches training or scoring.

For each position generate WL environment labels for radius 1,2,3 and 4 from exact element, hydrogen, formal charge and bond orders. The three donor populations are both original opposite FIT halves and the whole of FIT at transfer. Count atom-environment occurrences. Measure unseen formats, minimum, rare tail and log support. Compare these to 26 exact K1 and K2 central product and neutral loss measurements [as in 40721](../../scripts/discovery/rel_completion_placement_evidence.py). Include whole graph native score. Train L2-regularized conditional logit on all truth-supported 40770 FIT portfolios, training responses by 40792 distinct metric target over original direct and hub, treating interchangeable positive slots uniformly. Include supported indexed controls as generated-only supervision. No FIT generalization result claimed. Compare frozen native, conditional model with chemistry, with products or with both. Prespecified primary both. Predict +2 top-25, +1 first among four incremental unindexed. Distinguish losses on all eight new answers and opportunities among the natural tims. Exploratory read, no deployment inference, no source interventions.

Fixture budget 2 CPUs 3 GiB 42s .005 CPU-h and 1.2 GiB RSS vs .002 CPU-h and .6 GiB imports+Numba. Feature build 4 CPUs 6 GiB 155s, .04–.085 CPU-h, 3.6 GiB RSS 2.4 anonymous vs .02 CPU-h 1.5 GiB for signatures and streaming 2.39M graph and spectral projections with three support indexes. Profile each role at 1/64 and reuse; stop if warm cost exceeds projection envelope. Fit and grader costs after release. No GPU until fit decision.

### 2026-12-12 · Evidence projection and choice of estimator

41034 passed the radius, family exclusion and permutation-invariance fixture, .56 GiB anonymous. 41038 [features](../../data/tmp/discovery_valence_law_20261212/evidence/receipt.json) bacb13b3. 831,785 distinct WL environments, at transfer use both halves at half-count to preserve the reference sample scale. Profile after first owner .110 FIT and .059 prospective seconds with four workers, completed 1,698,999 FIT and 692,090 prospective placements in 45.32 scope CPU-s, 1.96 GiB process / 1.37 anonymous, comfortably below forecast. No ungraded queries.

Center by owner and scale by pooled within-owner RMS at train, L2 penalty .5 × 2 × sum(beta²) on the summed per-owner conditional cross entropy. Use CPU double precision L-BFGS with frozen training labels only. Native score is a learned covariate in each alternative. Retain native score unchanged as reference. Fixture one CPU 2 GiB 27s .0015 CPU-h and .9 GiB RSS against .0007 CPU-h/.5 GiB imports, finite-difference gradients. Fit two CPUs 4 GiB 57s .005 CPU-h and 2.4 GiB RSS 1.65 anonymous vs .002 CPU-h and 1.1 GiB imports+authenticated features and one pass through supported positions each loss iteration. No GPU overhead justified at this sample size. Grade after sealing only, two CPUs 5 GiB 46s .005 CPU-h and 1.9 GiB RSS, 1.1 anonymous vs .002 CPU-h and .8 GiB from the 41012 cache.

### 2026-12-12 · Transfer read

41047 finite-difference test passed .55 GiB anonymous. [41048](../../data/tmp/discovery_valence_law_20261212/prices.json) 97182dc9 26.42 scope CPU-s 1.91 RSS 1.23 anonymous. 1,270 supported FIT members, 641 indexed and 629 genuine. Conditional regularized objectives per training owner 3.442 chemistry, 3.677 products, 3.001 both. No tuning on transfer.

[41050](../../data/tmp/discovery_valence_law_20261212/grade.json) 6c210d89 4.67 scope CPU-s, 1.85 GiB process and 1.14 anonymous, using persistent sparse exact comparisons. 41012 reached four new genuinely missing and four indexed targets absent from 40890. Count every alternative including aliases, no cross-source interventions.

| Among 4 new genuine | Median rank | Top 128 | Top 25 | First | RR@25 sum |
|---|---:|---:|---:|---:|---:|
| Native | 87 | 3 | 0 | 0 | 0 |
| Chemistry | 13.5 | 3 | 3 | 0 | .5788 |
| Products | 70.5 | 3 | 1 | 0 | .0909 |
| Both | 5.5 | 4 | 3 | 1 | 1.3667 |

On three tims Enveda-180 among them, median rank 76→5, one first. The four newly reached indexed had zero top 25 with native, one after both at rank 9. No incumbents or catalogue scores included. The rank shift is encouraging but small counts and different generated populations leave the scale unresolved. Test chemistry transfer to all sources before considering operational cost.
