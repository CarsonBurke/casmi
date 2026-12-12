---
date: 2026-12-11
line: board
arm: isomer-hard-support
status: completed
result: "Fit-only mixed support raised ≥.80 exposure from 389 to 3,630 of 3,630 eligible owners and ≥.65 from 1,887 to 21,698 of 22,622. Exact full-bit ties with a sampled rival 0. No model evaluation."
topics: inverse, eval-protocol, training-recipe, metric-key, shortcut-leakage
code: scripts/discovery/isomer_hard_support.py
scratch: data/tmp/isomer_hard_support_20261211/
---

## 2026-12-11: isomer-hard-support (board)

### 2026-12-11 · Design and forecasts before projection

Records search for 38066, isomer-support, v20-unified-np and Tanimoto-hard found [the current comparison](2026-12-11_discovery_isomer-energy.md), [uniform support](2026-12-11_board_isomer-support.md) and [earlier SpecUni mining](2026-12-01_specuni_v20-unified-np.md). On a supplied-formula TRAIN comparison the uniform bank lifted .50233 to .52845 overall. Among the 1,032 closest ≥.80 cases the observed difference +.01163 had a roughly −.018 to +.039 interval. That leaves appreciable uncertainty about any mechanism specific to near twins.

Use only the [fixed teacher (0,)](2026-12-11_board_panel-nested.md) fitting projection and unchanged catalogue. Authenticate 38043 and reproduce its positive identity exclusions before constructing any new set. Read the existing 2,048-bit Morgan radius-two table and [approved target bit projection](2026-12-11_discovery_refit-structure.md) only for this teacher. No receiver keys, model outputs, scores, held inputs, training, tuning or GPU. This experiment counts exposures and feature distinguishability only.

For every fitting formula with M eligible identities after the exact prior exclusions, take H=min(16,M) nearest representatives by the following rounds. In round j each fitting owner nominates its j-th closest eligible representative by exact Tanimoto. Traverse the round in descending similarity, breaking ties by lower native row. Deduplicate across owners and rounds and stop at H. The first 16 ranks per owner suffice because any one owner's list has min(16,M) distinct entries. Select T=min(32,M)−H uniform remaining identities using a new formula-specific domain, without replacement, from the original uniform sample after those H have been removed. There are always at least T left. Under the original uniform design the surviving pool conditional on size is exchangeable across M−H identities. The second uniform sample therefore has marginal inclusion probability T/(M−H). This argument averages over the original draw. Conditional on the already realized old draw, tail inclusion is restricted to that pool. Hard rows have zero correction. Add log((M−H)/T) only to sampled tail logits. Preserve all original offsets, group-level counts and fitting conditions, with candidate-level corrections. Reuse old features for every overlapping address.

**Predictions and precision.** Among 70,902 fitting owners expect 2,100–5,000 with some eligible non-fit rival at ≥.80. Expect fewer than 500 exposed by the original 32, over 70% of eligible owners exposed under the intervention, and at least a twofold rise at ≥.65. Report absolute counts of owners and pairs eligible, exposed by each, lost, gained and still reachable by rotation. Among the eligible, count exact maximum-similarity coverage and measure remaining opportunities. Predict fewer than 80 fitting owners with an identical full 9,216-bit rival, despite an increase over the uniform sample's zero. Such collisions bound feature distinguishability, while different bits do not establish learnable separation. These exposure counts are a census of a fixed finite pool. No IID uncertainty bars apply. For planning a subsequent paired ≥.80 score read, the previous half-width ~.0285 suggests SE ~.0145 and about .041 effect for 80% power at ordinary two-sided 5% under unchanged variance. A genuine .01–.02 gain could remain unresolved. Predict substantially greater exposure but no confident forecast of a resolved ranking gain.

**Economics.** Budget .2 CPU-h, up to 4 CPUs, no GPU. Exact census needs one streamed pass through 31,766,682 eligible packed rows and one popcount reduction per candidate–fitting-owner pair, keeping 16 ranks and two threshold counts. Analytical floor ~3 CPU-s for ~8.1 GB selected and ~300M contiguous 256-byte comparisons in memory plus ~25 CPU-s for authenticated source hashes. Profile a contiguous representative range including role reproduction, compile and signed prefix comparison before full issue. Estimate 6–20 CPU-s and 5.2 GiB RSS vs ~4 CPU-s/.4 GiB anonymous plus mapped files, cpujob 4 CPUs 8G 65s. Full issue use one authenticated Morgan map for ranking and projection, then check all touched inverse shards once. Predict 56–155 CPU-s (.043 CPU-h), ~5.5 GiB mapped RSS and 1.3 GiB anonymous. cpujob 4 CPUs 8G 246s covering 38043 measured I/O and the extra stream. Independent validation 1–6 CPU-s, ~1.65 GiB RSS vs 1 CPU-s and .2 GiB anonymous plus mappings, cpujob 2 CPUs 3G 27s. Synthetic fixtures .8–6 CPU-s/.5 GiB vs ~.5 CPU-s/.25 GiB imports, cpujob 1 CPU 2G 26s. No new persistent arrays except the new hard bits and compact release beside 38043.

### 2026-12-11 · Before full issue

38075 profiled 35,355,847 actual fitting comparisons in 1,514 formulas, 8,437 owners. Warm nearest selection cost .534 CPU-s over three bounded physical spans. 47,713 old uniform rows agree exactly on bit orientation and 8,164 candidates in an independent dense arithmetic check reproduce the nearest order and scores. Role rebuild, exclusions, profile and compilation used 8.14 CPU-s, 4.43 GiB RSS, .473 GiB anonymous and 7.61 GiB including cache. Proceed with the single prespecified 16+16 test, using the same 8G cap and releasing source pages after each physical span. Include measured exposure counts in the signed receipt, with no owner-level scores or keys.

### 2026-12-11 · Issuance before independent recount

38083 passed ten synthetic checks including exact boundary comparisons, round order, reuse and small populations. 1.61 CPU-s, .398 GiB RSS. 38084 streamed 359,521,298 eligible comparisons across 18,957 formulas. Warm nearest search cost 8.36 CPU-s. Whole issue including feature authentication 58.06 CPU-s, 5.55 GiB RSS, .646 GiB anonymous, 7.65 GiB including page cache. The [mixed bank](../../data/tmp/isomer_hard_support_20261211/receipt.json) occupied 307,966,019 additional bytes with SHA-256 `770c0e639346b68550bbef18839061798e200dca0407b17c5af4164dd21edf94` on the receipt and `909d6705ab3621abd8248be93b363e7f49afaad7baeafc5b0cdb656ffe9c2ae9` on new packed rows. Keep 38043 as an explicit dependency. 38092 validated the complete [consumer](../../scripts/discovery/isomer_hard_support.py), all inclusion weights, group intervals and both packed maps. Gathered bytes in training order SHA-256 `a985023389025465f3c9e8c7f5a7b8cf821f9961ae5ba7658597d271ae22f3fc`. 1.32 CPU-s and 1.12 GiB RSS. 38094 passed 20 synthetic checks in .790 CPU-s, .327 GiB RSS.

The compiled comparison reports all 3,630 fitting owners with eligible ≥.80 competitors now exposed, vs 389 originally. This exceeds the 70% forecast. Before reporting, independently recheck both banks from the consumer's physical bit rows and verified fitting structures with NumPy packed Boolean intersection and union counts. Require exact agreement at both boundaries, and exact unit inclusion sums per formula up to float32 roundoff. Minimum one consumer read plus ~1.2 GB selected Morgan pair comparisons, ~1.5 CPU-s/.35 GiB anonymous. Predict 2–6 CPU-s, ~1.75 GiB RSS. cpujob 2 CPUs 3G 29s. No further model evidence or data products.

### 2026-12-11 · Finite-catalogue exposure

38103 verified both banks independently with NumPy bitwise intersections and unions and recovered every sampled count below. The exponential weights summed to the correct eligible cardinality per formula with worst relative discrepancy 2.38e−7. 2.53 CPU-s and 1.47 GiB RSS. Across six jobs 72.46 CPU-s, .0201 CPU-h, zero GPU.

| Morgan2 threshold | Eligible owners | Uniform owners | Mixed owners | Gained | Lost | Eligible owner-rival pairs | Uniform pairs | Mixed pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ≥.65 | 22,622 | 1,887 | 21,698 | 19,815 | 4 | 42,440 | 3,096 | 33,912 |
| ≥.80 | 3,630 | 389 | 3,630 | 3,241 | 0 | 4,273 | 511 | 4,210 |

All 70,902 fitting positives participate, including 23 without an eligible catalogue alternative. Among the 70,879 with any eligible alternative the uniform and mixed draws attain the maximum available similarity on 3,974 and 57,112 owners. Mean maximum .30536 uniform, .52305 mixed and .56671 available. Of 109 fitting owners with an exact Morgan2 tie in the mixed bank, zero tie on all 9,216 bits. Presence-only distinctions can be much smaller than measurement noise. No discrimination gain follows from exposure alone.

At ≥.80 rotation could add 63 owner-rival encounters across 51 already exposed owners. At ≥.65 it could add 8,528 encounters across 4,708 owners, of whom 924 currently see none at that threshold. This is an inventory limit. Fixed assignment per formula correlates the exposures across owners. The tail corrects only its share of eligible non-fitting mass, leaving the existing in-batch training-positive limitation. At unchanged precision the previous closest-isomer study would struggle to resolve effects much below .04.

### Consumption

The [issuer](../../scripts/discovery/isomer_hard_support_issue.py) reused 330,966 original samples and stored only 257,306 new packed rows. The 298,249 targeted positions precede 290,023 sampled tail positions within their respective groups. [20 synthetic tests](../../tests/test_discovery_isomer_hard_support.py) cover representative exclusion, nearest ordering, exact threshold ties, empty and exhaustive groups, and rejected source and inclusion substitutions.

```python
from scripts.discovery import isomer_hard_support

bank = isomer_hard_support.load()
g = bank.group[fit_owner_position]
rows = slice(bank.off[g], bank.off[g + 1])
packed = bank.bits[rows]
logit_adjustments = bank.log_weight[rows]
```

The verified loader SHA-256 is `0bbe931928e40cbcb003001043850537361f51256962475a81e49c057da229a0`. The input order, formula grouping and owner offsets match 38043. The new corrections are indexed by candidate. Apply each once to its corresponding training logit and mask all padding. Keep `data/tmp/isomer_support_20261211/` intact beside `data/tmp/isomer_hard_support_20261211/`. The two read-only maps are gathered in bounded slices. This release confers no evaluation or promotion authority.
