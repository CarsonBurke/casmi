---
date: 2026-12-12
line: discovery
arm: biosynthesis-support
status: completed
result: "41004/05 truth-directed recovery +.02202 [.01440,.03161] historical and +.00981 [.00629,.01372] prospective among one-move substitutes. Whole atom-state classes allow +.06227 and +.01846. Retrospective ceilings only."
topics: np-chemistry, catalogue-prior, dev-panels
code: scripts/discovery/biosynthesis_support.py
scratch: data/tmp/discovery_biosynthesis_support_20261212/
---

## 2026-12-12 · Can perfect attachment placement recover meaningful credit?

Search for same scaffold, positional, reattachment and formula found [40958/59](2026-12-12_discovery_biosynthesis-positions.md), [ranking morphology](2026-11-22_omni-scale_np-far-scaffold-misses-and-where-omni-s-np-ranking-comes-from.md) and [one scaffold, two measured answers](../protenix-review-2026-12-11.md). The [conditional placement claim](../ideas/biosynthesis-positions.md) needs a support measurement. Hold 40569/70 fixed, use the two graded exposed panels only. Never use the answer-conditioned calculation for inference. Measure the RR@25 ceiling by assigning to the correct answer **all** the scalar probability within (a) its direct one-swap alternatives, (b) the entire matching atom-state multiset, including all transitive closure of those swaps, (c) its close neighborhood per 40958/59, (d) its entire composition. Only (b,d) are equivalence classes. Rivals outside each set keep their own prices. This bounds schemes moving only probability from the indicated substitutes to truth and keeping other candidates unchanged. A global joint rearrangement could also demote rivals elsewhere. Compare with simply exchanging the best eligible price for the answer's. Report paired family 95% intervals and key source strata. Estimate direct transfer ≤+.010 historical / +.005 prospective and whole atom-state class ≤+.030 / +.010. Compare synthetic and measured head accuracy restricted to ambiguous direct swaps. No fitting, no reserve or competition labels, no public inference.

2 CPUs 4G cap, 45s each role based on 40958/59, .006 CPU-h/role, 3 GiB process RSS 1.5 anonymous vs ~7 CPU-s and .8 GiB anonymous minimum for 40569/70 signed grade, site reads and paired resampling. Zero GPU.

### 2026-12-12 · Support fixtures

Recheck exact class sorting, singleton and missing targets, permutation and pooling on small arrays alongside the eight existing fixtures. 1 CPU 2G 28s cap, estimated .003 CPU-h and 1.2 GiB process RSS vs 40950 twelve seconds/.66 anonymous for imports and JIT.

### 2026-12-12 · More credit outside direct swaps

[41004](../../data/tmp/discovery_biosynthesis_support_20261212/history.json) 74064bce 845 history (.85/.15), [41005](../../data/tmp/discovery_biosynthesis_support_20261212/prospective.json) 0b6408bb 1,438 prospective. Scalar .57383 / .76289. No inputs or predictions changed. 41008 passed nine fixtures, 9s, .63 GiB anonymous. Grade process RSS 2.87 / 2.87 GiB, 1.19 / 1.28 anonymous, 12.38 / 10.99 scope CPU-s, 22,304 total retained bytes.

| Truth neighborhood | H swap RR | H pooled RR | H pooled gain family 95% | P swap RR | P pooled RR | P pooled gain family 95% |
|---|---:|---:|---|---:|---:|---|
| One exchange | .59200 | .59585 | .02202 [.01440,.03161] | .77102 | .77269 | .00981 [.00629,.01372] |
| Atom states | .62359 | .63611 | .06227 [.03354,.09562] | .77815 | .78135 | .01846 [.01350,.02392] |
| Close | .66021 | .67024 | .09641 [.06208,.13549] | .78281 | .78742 | .02454 [.01865,.03082] |
| Whole formula | .73971 | .74049 | .16665 [.13277,.19938] | .85590 | .85677 | .09389 [.08173,.10569] |

These neighborhoods overlap. In particular, matching atom-state counts does not ensure high one-hop environment overlap. Direct exchanges must preserve all states, and all 357/505 such witnesses passed this check. On 66/102 exposed owners with a direct witness within two scalar nats, owner-balanced pair accuracy .657/.781 scalar, .474/.526 position, .521/.546 retrieved. For matched atom-state multisets 142/161 owners have such ambiguity, accuracies .705/.784, .478/.503, .470/.468. The synthetic advantage on all direct witnesses is absent descriptively in the near-margin subset.

| Cell | Scalar | One exchange | Atom states | Close | Whole formula |
|---|---:|---:|---:|---:|---:|
| C2 NP | .6155 | .6325 | .7008 | .7522 | .8525 |
| Oxygen rich history | .4362 | .4556 | .5388 | .6042 | .7082 |
| Oxygen rich prospective | .5525 | .5683 | .5738 | .6116 | .7556 |
| E180 | .8441 | .8549 | .8636 | .8656 | .9271 |
| Enveda NP examples | .7552 | .7552 | .7665 | .7932 | .9474 |

The direct-exchange ceiling is larger than predicted. However even perfect direct placement would recover only .017 of .237 conditional headroom on historical C2 NP, and none on the 38 Enveda NP examples. The combination of spectrum and priors needs to distinguish a wider set of alternatives than single attachments. These data never estimate a public score.
