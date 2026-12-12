---
date: 2026-12-12
line: discovery
arm: atom-weak
status: planned
result: unknown
topics: inverse, neural-ranker, forward-model, dev-panels
code: scripts/discovery/atom_weak.py
scratch: data/tmp/discovery_atom_weak_20261212/
---

## 2026-12-12: atom-weak (discovery)


Search weak peaks found [Omnirow](2026-11-22_omnirow_isomer-discriminator.md) W1 loss .056 for removing all but top five on close pairs, [41206](2026-12-12_discovery_atom-measurement.md) 60.17M FIT peaks below 1% base and [41540](2026-12-12_discovery_head-contest.md) 41/86 high-intensity two-cut aliases. [41625](2026-12-12_discovery_atom-placebo.md) physical contribution −.00219 W1. [41642](2026-12-12_discovery_atom-triad.md) .15342 internal RR loss after removing matching. Can the contribution of physical matches to weak ions alone give transferable evidence?

Hold all global spectrum and graph information, peak sampling, normalization and price unchanged. Remove physical matches to weak or strong ions by setting charge to zero only at the physical lookup. Strong = sampled abundance ≥1% of the largest sampled peak in each owner view, across acquisitions. A threshold on sampling context, not a scan base. Compare contribution of weak (intact minus strong), strong (intact minus weak), additive identity using equal-order Shapley average with the other held off then on. Physical group channels can be dependent. Controls for weak matches alone (weak minus empty), all physical, and real untouched replay. Label mapping graph = intact, global = all physical, joint = conditional weak, independent = conditional strong, uniform = marginal weak, isolated = Shapley weak. Eight views. .25 additions primary. Expect +.001 W1, +.004 H1, .000 NP500, +.002 history +.003 prospective weak conditional, better than strong on H1 and NP500. No training.

5G host 9 GiB device 2 CPUs 55s, expect 17 GPU-s .005 CPU-h 3 GiB RSS vs 6s setup 2 GiB anon and 41623 reference 12.7 CPU-s. Grader 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs 10s ~1 anon.
