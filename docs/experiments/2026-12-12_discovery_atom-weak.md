---
date: 2026-12-12
line: discovery
arm: atom-weak
status: completed
result: "41648/52 physical support below 1% conditional on stronger peaks, .25 adds .00442 prospective [+.00169,+.00741] and .00038 W1 [−.00173,+.00180]."
topics: inverse, neural-ranker, forward-model, dev-panels
code: scripts/discovery/atom_weak.py
scratch: data/tmp/discovery_atom_weak_20261212/
---

## 2026-12-12: atom-weak (discovery)


Search weak peaks found [Omnirow](2026-11-22_omnirow_isomer-discriminator.md) W1 loss .056 for removing all but top five on close pairs, [41206](2026-12-12_discovery_atom-measurement.md) 60.17M FIT peaks below 1% base and [41540](2026-12-12_discovery_head-contest.md) 41/86 high-intensity two-cut aliases. [41625](2026-12-12_discovery_atom-placebo.md) physical contribution −.00219 W1. [41642](2026-12-12_discovery_atom-triad.md) .15342 internal RR loss after removing matching. Can the contribution of physical matches to weak ions alone give transferable evidence?

Hold all global spectrum and graph information, peak sampling, normalization and price unchanged. Remove physical matches to weak or strong ions by setting charge to zero only at the physical lookup. Strong = sampled abundance ≥1% of the largest sampled peak in each owner view, across acquisitions. A threshold on sampling context, not a scan base. Compare contribution of weak (intact minus strong), strong (intact minus weak), additive identity using equal-order Shapley average with the other held off then on. Physical group channels can be dependent. Controls for weak matches alone (weak minus empty), all physical, and real untouched replay. Label mapping graph = intact, global = all physical, joint = conditional weak, independent = conditional strong, uniform = marginal weak, isolated = Shapley weak. Eight views. .25 additions primary. Expect +.001 W1, +.004 H1, .000 NP500, +.002 history +.003 prospective weak conditional, better than strong on H1 and NP500. No training.

5G host 9 GiB device 2 CPUs 55s, expect 17 GPU-s .005 CPU-h 3 GiB RSS vs 6s setup 2 GiB anon and 41623 reference 12.7 CPU-s. Grader 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs 10s ~1 anon.

### 2026-12-12 · Issued measurements

Intact exact. Prospective simultaneous interval [+.00026,+.00858]. All five improve retained NLL. Full-strength conditional update loses .00059 history, .00188 W1, .00167 NP500. Six auxiliary changes below in original declared order.

**weak** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.000961 [-0.001675, +0.004688] 1/2 | -0.00345 +0.00065 +0.00096 +0.00112 +0.00094 +0.00097
- prospective +0.004418 [+0.001693, +0.007407] 2/13 | +0.00775 +0.00667 +0.00442 +0.00456 +0.00475 +0.00482
- w1 +0.000375 [-0.001730, +0.001795] 1/1 | -0.00339 -0.00219 +0.00038 -0.00262 +0.00028 +0.00035
- h1 +0.003218 [-0.002251, +0.011401] 0/1 | +0.00166 -0.00203 +0.00322 -0.00428 +0.00318 +0.00318
- np500 +0.001482 [-0.000018, +0.003909] 0/1 | -0.01036 -0.00810 +0.00148 -0.00779 +0.00115 +0.00115

issue 12.53 CPU-s 2.92 GiB RSS 2.10 anon 2.24 device reserved.
grade 10.40 CPU-s 2.43 GiB RSS 0.86 anon.

