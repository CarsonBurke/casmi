---
date: 2026-12-11
line: v35
arm: hard-nominees
status: completed
result: "Stable vs uniform MRR +.001667 [−.000525,+.004807] on 530 ambiguous scans. Strict 845-owner RR25 +.003994 [.000334,.008230], simultaneous [−.004404,+.012392]. All slots .422194 vs .415943."
topics: forward-model, training-recipe, shortlist, eval-protocol, prior-shift
code: scripts/v35/hard_nominees.py
scratch: data/tmp/v35_hard_nominees_20261211/
---

## 2026-12-11 · Ambiguity-weighted measured choices

### 2026-12-11 · Predeclared comparison

[37221 and 37240](2026-12-11_v35_difficulty.md) measured a gap ≤1 nat on .1081 of fit and .8361 of Direct choices after retaining the highest raw FoldA score and three uniform alternatives. Full K≥4 gave .1750 and .9912. Neither intervention establishes shared label conditionals. The gap persists after matching acquisition and measured support. [37097](2026-12-11_v34_nomination-hold.md) favored full cross entropy over binary, [nomination](2026-12-11_v34_nomination.md) and its biased marker did not improve that loss on measured choices. Records searches for difficulty, ambiguity and winner margin found no matching [proposal](../ideas/ambiguous-measured-choices.md).

Use [uniform fit 01677907](2026-12-11_v35_provenance.md) only, with the anonymous shuffled [training interface](2026-12-11_v35_fit-inputs.md). No alternate acquisition, identity, assignment position, nomination marker, fitted scores, 845 labels, 992 or grade in the design. Use the 108 centered physical columns, per-choice RMS, clipping ±8, raw offset, ridge 12 and summed cross entropy of the complete nomination arm. Reconcile measured weights by binary64 mean cast to float32 for all comparisons. Measure scan-level difficulty before reading targets. Score all slates with this same feature map and one vector of coefficients per arm. No reruns to select hyperparameters.

Each scan has probability z of a rounded raw top gap ≤1 nat, retaining the leader and drawing three uniform other candidates without replacement, evaluated exactly. Use both choices at width two. Round candidate scores individually to millinats before taking differences. Within binary and multiway separately, weight by .8 z/mean(z) + .2 (1-z)/(1-mean(z)). The .8 stresses a high-ambiguity population consistent with the scale of observed shift, without fitting the target prevalence. This changes the sampling probability of the latent event. Soft membership and limited overlap mean the reweighted scan's next random draw may achieve far less ambiguity. Report that difference, effective scan counts and observed full-gap rates.

* **uniform** gives every scan unit weight. **gap** applies this tilt directly.
* **stable** averages z over 64 fixed orthogonal sign patterns on the top 48 reported measured-peak contributions. For each candidate perturb its raw score by half the signed sum of weight × peak log likelihood. Equal measured weights rounded to 1e-6 share a sign. Distinct descending weight ranks use nonconstant columns of the 64-row Sylvester Hadamard matrix. This is a sensitivity intervention. Unobserved terms and absence stay fixed. The signs have balanced marginal and pairwise moments and do not simulate an independent acquisition.
* **placebo** assigns the same multiset of stable weights by a fixed permutation within binary or multiway on the anonymous shuffled fit axis. No label or difficulty in permutation. **censored** uses stable weights and retains the top two raw scores with all boundary ties. The remaining scores form one outside option by exact log-sum-exp. An answer outside those two has only the pooled tail as target. No winner or candidate drops from the denominator. This probes censoring of the tail identity. Actual absent answers remain unsupported. The pooled loss need not be convex. Initialize all arms from zero.

Primary held comparison is stable minus uniform on the independent local-zero K≥4 scans with full rounded raw top gap ≤1, expected MRR with paired component intervals. Secondary top-one, NLL, complement, all K≥4, binary, and controls. Predict −.002 to +.007 MRR on that hard stratum, <.002 absolute on all multiway. Independent transfer primary is stable minus uniform strict canonical .85/.15 RR25 on corrected Direct slates, one arithmetic mean across every candidate's available acquisitions. Predict absolute transfer change <.01 given the measured support gap, with no directional claim. Both judges agreed before fitting. Independent agents run separate CPU grades. No promotion or interpretation as board estimates.

CPU-only, one native BLAS thread, 0 GPU. Fixtures 1 CPU/2G/25s, imports and arrays floor ~.8 CPU-s/.2 GiB, predict 1–6 CPU-s/.55 GiB. Fit 2 CPUs/4G/91s. One 6.4M ion feature pass and 140k × 108 designs plus 64 projected logits per slot. V34 fit measured 7.74 CPU-s, 1.04 GiB RSS. Minimum ~5 CPU-s and .68 GiB for mapped input, features and optimizer. Expect 9–32 CPU-s (<.009 CPU-h), 1.5 GiB RSS. Issue 1 CPU/3G/36s, minimum ~1.8 CPU-s and .4 GiB, expect 3–12 CPU-s, .95 GiB. Retain frozen fit and issued predictions only.

### 2026-12-11 · Signed fit and support limits

37321 caught a string/path mismatch in the fit checksum reader. Corrected before fitting. 37327 passed all six [fixtures](../../tests/test_v35_hard_nominees.py), including exact enumeration, paired ion and candidate permutations, singleton tail, gradients and role mismatches. 37329 produced [fit 4f2d8856](../../data/tmp/v35_hard_nominees_20261211/fit.json), 6.75 process CPU-s, 1.01 GiB peak RSS and .63 GiB anonymous. Measured feature and treatment construction 4.21 CPU-s. All five fits converged in 47–93 iterations. 37332 issued [receipt 1c34d14b](../../data/tmp/v35_hard_nominees_20261211/slate/receipt.json) on 84,107 instances and all 34,615 slots, no empty. Queue observed 2 s wall, .09 GiB anonymous, .27 GiB including page cache. This issue reported no separate process RSS or CPU total. Files total 1,409,100 bytes.

| Fit K≥4, 13,730 scans | Kish effective scans | Leader + three ≤1 | Perturbed leader + three ≤1 | All rivals ≤1 | Answer below second |
|---|---:|---:|---:|---:|---:|
| Uniform | 13,730 | .10806 | .11525 | .17502 | .00335 |
| Gap | 2,919 | .62394 | .59066 | .81501 | .01950 |
| Stable and censored | 3,468 | .55277 | .55584 | .72684 | .01837 |
| Placebo | 3,468 | .10974 | .11718 | .17284 | .00251 |

All weights average 1 within each width stratum. On 13,562 binary scans stable moved clean ambiguity from .13117 to .73872, effective count 3,065. Only 46 of 13,730 multiway answers fall strictly below the first two raw positions. Their conditional identity is the only potential target difference between stable and censored. This does not model retrieval failure.

**Derived support bound.** Let q be a scan's exact raw leader-plus-three ambiguity probability. For any signed fit above, the reweighted mean of q is linear in the nominal mixture fraction. Extrapolating the two measured points (unweighted, .8) to 1 gives .77305 gap and .68267 stable. Even total emphasis on the latent event cannot reproduce .8361 on a fresh rival draw under either weighting law. Also, from the gap tilt formula, var(q) = (.623938 − .108062) × .108062 × (1 − .108062) / (.8 − .108062) = .07186. For any scan weights w averaging one, the squared change in mean q equals cov(w,q)² ≤ var(w) var(q). Reaching .8361 by **any** scan reweighting thus costs a Kish effective count of at most about 1,640 of 13,730, before clustering. The bound assumes fixed rivals and this sampling protocol. New scans or different proposals can alter it.

### 2026-12-11 · Independent local grade

[37333 and 37336](2026-12-11_v35_hold-hard.md) issued anonymous scores twice, restored identical weak orders, then graded [55dde38e](../../data/tmp/v35_hold_hard_20261211/grade.json). On 530 ambiguous multiway scans from 173 components, expected RR uniform .963270, gap .962956, stable .964937, placebo .959182 and censored .963742. Stable minus uniform +.001667 [−.000525,+.004807] with 4,096 component resamples. Three changed winners, two rescues, zero harms and one wrong-to-wrong, all width four. Secondary NLL .182347 → .175984, Δ−.006364 [−.009927,−.002510]. All 2,998 multiway scans +.000295 [−.000100,+.000827]. The 2,468 clear scans had one error and no winner changes. Binary 3,410 scans +.000440 [−.000434,+.001327]. The sign of the primary rank change remains uncertain.

### 2026-12-11 · Transfer to anonymous Direct proposals

[37341](2026-12-11_v34_slate-judge.md) graded [735d5a45](../../data/tmp/v34_slate_judge_20261211/hard.json). Strict eligibility exchanges incumbent positions only among supported keys passing both ancestry screens. All 845 development owners still score, and ineligible positions retain Direct ordering. Thus strict RR25 depends on the incumbent. On this comparison stable .588827 versus uniform .584833, Δ+.003994 [.000334,.008230]. Simultaneous interval [−.004404,+.012392] across 1,256 contrasts. There were 64 improvements and 46 losses, seven first-place rescues and one first-place harm. Member Δ+.003696 and masked Δ+.005683. Same-formula restriction Δ+.004721 [.000813,.009259]. Unweighted on 247 fully eligible owners Δ+.009882 [.000353,.020652], on 156 strict timsTOF Δ+.021780 [.005178,.039733]. Those subgroup changes are exploratory.

Against strict uniform, gap +.003310, placebo −.003644 and censored +.002761. Stable minus placebo +.007638 [−.000849,+.016511]. The shift may improve the handling of hard alternatives. The particular perturbation's incremental value over the raw tilt is unresolved. A change in loss weighting also changes effective regularization in different parts of the design.

On all 34,615 slots without these ancestry screens, stable .422194 versus uniform .415943, Δ+.006251 [−.001035,+.012879]. Stable minus conditional +.001430. Versus raw +.037080, simultaneous [.002797,.071362]. Uniform versus the older complete arm +.000200, versus neural full +.005964 [−.002735,+.014591]. Even stable is far below Direct .787209. Complete measured competitions lack frequent absent answers and the candidate selection process of this proposal archive. Validate by preserving the actual rivals from an independent retrieval run under a held scoring policy. No submission claim.

### 2026-12-11 · Reproduction

Use `scripts/host/cpujob --mem 4G --threads 2 --name v35-hard-nominees-fit --time-limit 91s -- env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 .venv/bin/python -m scripts.v35.hard_nominees_fit` then `scripts/host/cpujob --mem 3G --threads 1 --name v35-hard-nominees-issue --time-limit 36s -- env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.v35.hard_nominees_issue --fit-sha 4f2d88561d564260e02c4fa32b98ae33b8e9d0c0584d770514401f607c7bbf6b` in a clean output area. Both programs protect existing artefacts. The two cited grade records cover independent authentication, issuance and judgment.
