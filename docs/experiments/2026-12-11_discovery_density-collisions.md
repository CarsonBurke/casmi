---
date: 2026-12-11
line: discovery
arm: density-collisions
status: completed
result: "Zero collisions in 687,378 supported pairs. The 161 missing slots tie 1,247 pairs under one missing class per owner. At 64 tokens plus formula, 1,388 supported pairs tie."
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

### 2026-12-11 · Signed results

Job 37740 reproduced the raw bytes of 37707 and 37334 using [37736's grouped preparation](2026-12-11_discovery_density.md), SHA-256 f32c8ef004988237938c3f1ad2a04d02defe3768c66f0e81d4bd4891620fa5b4. All 34,615 retained positions were unique canonical keys within owner. 687,378 of 691,871 pair comparisons had two supported endpoints. Every supported key was distinguishable from its rivals by spelling alone. Even across owners none of 34,226 distinct supported spellings belonged to two different keys. Seven of 34,219 supported keys had two spellings. None had more than one formula. No missing key had an alternative supported appearance here.

The 161 missing positions comprise 132 search-only, six shared and 23 Writer-only. Six fell at the first retained position and 134 in positions 1–25 of the input order, before reranking. Missing class widths by owner were 0 × 820, 1 × 11, 2 × 3, 3 × 2, 4 × 2, 9 × 1, 17 × 3, 23 × 2, 24 × 1. The largest six classes account for 121 missing positions. There were fewer than 25 supported keys on six owners, as few as two, leaving room for 55 appended entries through rank 25. As one missing class per owner, 150 slots tied across 14 owners or 1,247 pairs in total. All other ties below compare only represented keys. Prefix length includes BOS and excludes every later position including the total length.

| Inputs | Supported pairs tied | Slots tied | Owners affected | Distinct classes |
|---|---:|---:|---:|---:|
| Formula | 459,505 | 33,675 | 845 | 2,898 |
| Plus 16 positions | 57,441 | 18,303 | 843 | 21,062 |
| Plus 32 | 13,905 | 7,819 | 668 | 29,276 |
| Plus 64 | 1,388 | 1,173 | 149 | 33,730 |
| Plus 96 | 176 | 194 | 34 | 34,341 |
| Plus 128 | 11 | 19 | 6 | 34,444 |
| Full, with or without formula | 0 | 0 | 0 | 34,454 |

Under the stated oracle the equally weighted mean RR25 deficit lower bound is zero for every full-spelling policy. Upper bounds vary the possible answer over each owner's slate. The middle column uses a uniform slot within each owner. The final two columns also vary tie order. They each show a maximum over possible answers.

| Policy | Max deficit, random tie | Uniform, random tie | Max, best tie | Max, worst tie |
|---|---:|---:|---:|---:|
| Abstain on unsupported | .029586 | .005367 | .029586 | .029586 |
| Append them after supported | .029369 | .005189 | .028822 | .029538 |
| Recognize the missing class perfectly | .009565 | .003874 | 0 | .012920 |

The largest missing class spans ranks 1–24 if ranked first, mean 12.5, top-1 chance 1/24 and full top-25 coverage. The last policy unrealistically recognizes which owners need that class. A separate ranker could also use other evidence to order within it. Comparing prefixes at 16, 32, 64, 96 and 128 positions with abstention, uniform deficits are .271235, .099453, .017747, .007205 and .005516. Distinct spellings remain sensitive to traversal convention even when no keys collide.

A post hoc counting consequence of [37656](2026-12-11_v35_relation-input.md) is that the two physically indistinguishable 41-key slates each have at least 17 supported spellings, one at least 18. At minimum 136 + 153 = 289 physically tied pairs therefore have two distinct supported token sequences. This is a counting bound only. No intersection with graded or individual physical rows was made.

37740 took 1.16 process CPU-s and .81 GiB RSS. Scope measured .88 CPU-s and .64 GiB peak anonymous. Initial script SHA-256 a49f4219ef2d33a2eb6a9e7a0f12856153a3367045d34f11e9a4f576f19a6d6b. After the read the [tool](../../scripts/discovery/density_collisions.py) gained the same pinned in-memory input route for use after scratch cleanup, stricter framing guards, equivalent ordinal indexing and reuse of the joint groups. 37757 passed all 25 [fixtures](../../tests/test_discovery_density_collisions.py) in .42 pytest seconds including brute-force rank placements across the cutoff. Wrapper sampled only .01 GB anonymous on this short job. Ruff passed. No new data written.
