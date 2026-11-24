---
date: 2026-11-21
line: ranker
arm: fit-to-fit-noise-of-the-incumbent-result-and-the-fix
status: legacy
result: LightGBM seed SD of incumbent at 600 rounds: np/C2 .0126, np·member .0089, pub/C2 .0021, e180/C2 .0027, clearing the bar; inc-nosub moves np·non +.021 [+.005,+.040] so not adopted (read in where-dev-s-guided-route-gap)
topics: ranker-gbdt, eval-protocol
moved_from: ABLATIONS.md line 28928 at b2b89c7b
---
### 2026-11-21 · ranker: fit-to-fit noise of the incumbent · result, and the fix · pre-registration

Here `inc`, `inc-s1` and `inc-s2` are the incumbent recipe at LightGBM seeds 0, 1 and 2, identical otherwise. The
table gives the SD across the three seeds (2 df) of each population's mean RR (+2q, best-of), and the share of queries
whose +2q RR changes across the seeds. A single-seed paired delta has SD √2× this.
e180 was read for this, logged as "fit-to-fit noise of the incumbent; no candidate is read". It does not draw on the
three-candidate budget.

| population | n | SD @200 | SD @600 | changed @600 |
|---|---:|---:|---:|---:|
| np·member | 153 | .0011 | **.0089** | 7.8% |
| np·non | 97 | .0022 | .0016 | 25.8% |
| pub·member | 902 | .0012 | **.0021** | 12.9% |
| pub·non | 598 | .0020 | .0015 | 13.7% |
| e180·non | 1000 | .0015 | .0011 | 4.0% |
| np/C1 | 40 | .0084 | .0017 | 2.5% |
| np/C2 | 113 | .0029 | **.0126** | 9.7% |
| pub/C1 | 136 | .0040 | .0036 | 15.4% |
| pub/C2 | 779 | .0019 | **.0021** | 12.2% |
| e180/C2 | 536 | .0017 | **.0027** | 5.4% |

The one-representative bound moves with best-of to within .0006 everywhere. File: `seed_noise_inc.json`.
`inc` has no 1,000-round rung.

**Material by the pre-registered bar.** That bar was ≥ .0017 on the large populations or ≥ .005 on np. At 600 rounds
np·member (np/C2 .0126), pub·member and e180/C2 clear it. My predictions were right for pub and e180. They were too
high for np·non and too low for np/C2.
- The guard's bars are −.010 on e180 C2 and −.015 worst. Against them a single-seed delta has SD .0038 on e180/C2 and
  .018 on np/C2.
- So np/C2 alone can fail or pass an arm on the seed. The guard is decided partly by noise unless that is fixed.
- No guard verdict so far changes: inc-noguide's FAIL is −.032 on np·non, whose single-seed delta SD is .0023.
- The np/C2 swing is a handful of queries (113, 9.7% changed). An SD of .0126 there means about one to two truths
  moving between rank 1 and 2–3.

**The fix: two arms, read before any further tier-2 arm.**
- `inc-s3` … `inc-s7` complete eight seeds of the incumbent. Their score means (`A&B&…@R`, a seed bag) give bag-2 SD
  from four disjoint pairs and bag-4 SD from two disjoint quadruples. Prediction: SD falls as 1/√k within a factor
  1.5, so bag-4 np·member ≈ .0045 and e180/C2 ≈ .0014. A bag of k costs k× the fit (about 400 s wall each) and k×
  the serving trees. Serving stage 2 is 20k rows, .3 s for one model.
- `inc-nosub` keeps the incumbent's rows and features (bagging and feature_fraction 1.0). The seed then plays no role:
  SD 0 by construction, one fit per arm.
  - Prediction: its level is within ±2 seed-SD of the inc seed mean on every population.
  - Caveat: no subsampling removes the seed's variance, not the fit's sensitivity to small perturbations. An arm's
    delta then carries an unmeasured chaos term. Only a perturbation read, the fresh-fold refit, sizes it.
- Decision rule: if `inc-nosub` holds level, the lab moves to nosub, cost 1×. Otherwise every arm and its reference
  are read as bag-4, cost 4×, reported with the bag-4 SD.

