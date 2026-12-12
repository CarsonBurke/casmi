---
date: 2026-12-11
line: discovery
arm: density-collisions
status: running
result: unknown
topics: writer, metric-key, eval-protocol, shortlist
code: scripts/discovery/density_collisions.py, tests/test_discovery_density_collisions.py
---

## 2026-12-11 · How many rival keys look identical to the writer?

[37707](2026-12-11_discovery_density-input.md) authenticated the spelling and formula arrays. Its 34,454 supported positions leave 161 unsupported on 25 owners. [37334](2026-12-11_discovery_system-incumbent.md) binds the ordered Direct owner/key axis and channel assignment. [37642](2026-12-11_v35_relation-input.md) found 1,755 exact within-owner physical collisions on the same occupied positions. The [V5 density experiment](2026-12-11_discovery_density.md) generates evidence from a different representation. Distinct inputs are a necessary condition for the same deterministic scorer to separate two keys with the same query. Distinct inputs alone say nothing about learned resolution.

### Before comparing input classes

Reuse the grouped preparation for 37707. Reconstruct the original slot-owner, formula, length and token arrays and assert each digest. Use only the candidate-only choice projection to recover canonical metric keys and channels, requiring unique keys per owner and exact approved slot order. No outcomes, grade files, eligibility derived from answers, reserve data, fitted scores, new chemistry or GPU. Keep every retained position and all 845 owners including the original contact families. Use keys solely for validation and counts. Compare full token sequences with BOS, EOS and zero tails, formula alone, then both at once. Count exact class sizes and pairs by grouping. Separate cross-owner reuse of a spelling from within-owner rivalry. Check multiple spelling choices for a single metric key and unsupported keys having a spelling elsewhere. For hypothetical prefix-only representations add formula to the first 16, 32, 64, 96 and 128 positions of the supported sequences. This tests loss from an input shortcut and does not recover the overlength rows.

Use [expected_rr](../../src/casmi/metric.py) at rank 25. Suppose an oracle identifies just the class containing the correct retained key and places that class first. For m keys the rank spans 1 through m, with mean (m+1)/2 under random tie order, first probability 1/m, mean RR25 H(min(m,25))/m and pessimistic RR25 zero beyond 25, otherwise 1/m. Bound the effect by minimum and maximum over the possible retained targets in each owner, then average owners equally. Add a uniform-retained-key reference within each owner. Use two explicit policies. Standalone spelling gives zero to unsupported keys. A hypothetical distinguishable missing indicator allows all unsupported positions for an owner to form one class. Also measure appending them tied after the usable keys. These counterfactuals concern only lost distinctions conditional on a retained answer. An absent answer has zero effect. No empirical accuracy or competition-weighted claim.

Predict fewer than ten supported pairs indistinguishable in token space and zero after formula, more than 500 ties at 16 tokens with formula, and at least one owner with fewer than 25 usable rows. Predict a worst-case owner-mean standalone RR25 deficit below .035 and substantially lower under uniform retained targets. The pure zero-for-missing contribution cannot exceed 25/845 before the read.

Synthetic fixtures via cpujob 1 CPU, 2 GiB, 24s. Floor .5 CPU-s and .14 GiB imports, expect 1–4 CPU-s (.0012 CPU-h) and .45 GiB RSS. Real analysis via cpujob 2 CPUs, 3 GiB, 28s. Minimum one authenticated candidate projection, pinned ~8 MiB arrays, one exact grouping for each representation and counted class widths. Estimate floor .8 CPU-s and .35 GiB from [37334](2026-12-11_discovery_system-incumbent.md), forecast 1.5–6 CPU-s (.0017 CPU-h), 1 GiB RSS. No new persistent data product. Keep aggregate results in this record.
