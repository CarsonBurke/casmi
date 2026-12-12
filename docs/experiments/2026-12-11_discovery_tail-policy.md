---
date: 2026-12-11
line: discovery
arm: tail-policy
status: completed
result: "37777, synthetic only. Exact solution at all six caps. Cost 4 raises expected RR from .257986 to .289097. Wrong recoverable mass gives .287986. Conversion regret bounded by 1.365e−11 there."
topics: decision-layer-2q, shortlist, metric-key, eval-protocol, compute-infra
code: scripts/discovery/tail_policy.py, tests/test_discovery_tail_policy.py
---

## 2026-12-11: tail-policy (discovery)

### 2026-12-11 · Before synthetic fixtures

[Decision calibration](2026-12-11_discovery_decision-calibration.md) estimated retained search, writer-exclusive, discarded search and unsupported mass. [Route value](2026-12-11_v35_route-value.md) priced possible search outcomes with unknown information. Test [a deterministic forecast action](../ideas/forecast-tail-allocation.md) using their actual interfaces. Every alternative and score is already in the pre-action forecast. A purchase exposes the whole discarded primary tail to ranking, preserving all earlier scores and probabilities. The caller supplies an integer marginal cost per owner and a hard total cap. Sunk retrieval, evidence and prediction cost must be counted separately. No inference about the cost or value of discovering unknown keys.

Bind the forecasts, key order, evidence and fit receipt digest supplied by the caller, explicit costs and budget requests before deciding. Verify widths, canonical uniqueness, mass normalization, impossible events and completeness of the cost axis. Never accept a later ranking or answer. Preserve original log scores for all comparisons. Convert the full key and missing distribution once to counts on a 2^40 grid by largest remainders. The retained-only missing mass must exactly equal the exposed primary mass plus still missing mass. Give a conservative mean RR and decision-regret bound from the exact discrepancy against supplied binary64 probabilities. The requested allocation objective uses the repository expected-tie convention. Emit the calibrator's literal descending log probability then canonical key for the selected slate. Check both against their corresponding references including rank 25.

Use a generated calibration packet with event probabilities .50 retained search, .25 exclusive writer, .20 pruned and .05 absent and a uniform law within each. Encode 200 equally weighted possible answers per menu and grade through actual repository metric functions. Each of three synthetic menus has 25 retained search keys. Owner A has one writer and one pruned key, owners B and C each two writer and two pruned keys. Prices are 3, 2 and 2. Predict exact unrounded individual gains .09 and .0466667 twice. At budget four choose B and C instead of the largest single gain. Compare all eight purchase combinations at six budgets. Include near-indifference below a probability tick, structural zeros, no support, cutoff ties, stale binding, malformed calls, subnormal masses and a sensitivity to false supplied probabilities. The latter changes beliefs only, using the same constructed answer frequencies.

Synthetic cpujob only, 1 CPU, 2G cap, 27s, zero GPU. Floor one interpreter plus NumPy, SciPy, Polars and the small metric cases, .6 CPU-s and .15 GiB RSS. Estimate 1–5 CPU-s and .4 GiB. No measured or historical inputs, real fitted weights, saved outputs, calibration or deployment claim.

### 2026-12-11 · Decision and negative control

Job 37777 passed all six [fixture groups](../../tests/test_discovery_tail_policy.py), .423 process CPU-s (.0001175 CPU-h), .179 GiB process peak RSS. The one-second queue sample reported .01 GB anonymous memory. The small grouped metric calls and numerical imports completed below the rough CPU floor. No GPU, data artifacts or outside scores.

The generated calibration coefficients were packed and loaded through the actual weight contract. Per-key probabilities within each source were equal. The search keys each have mass .02. For A the new key has mass .20 at position two, gaining (.20 − .02) / 2. For each of B and C, two keys with mass .10 enter positions three and four, gaining (.10 − .02) × (1/3 + 1/4). With tied search keys beyond position 25 the true cost includes moving an existing key out. Every budget matched exhaustive choice over the eight possible purchases using [grouped RR and individual submitted orders](../../src/casmi/metric.py). The 200 outcomes per menu encode prescribed probabilities and supply no independent sampling evidence.

| Budget and spend | Expose | Mean RR@25 | Gain |
| ---: | --- | ---: | ---: |
| 0 | None | .257986 | 0 |
| 2 | B | .273541 | .015556 |
| 3 | A | .287986 | .030000 |
| 4 | B and C | .289097 | .031111 |
| 5 | A and B | .303541 | .045556 |
| 7 | All | .319097 | .061111 |

At cost four, keeping outside probability .25 but reducing the judged recoverable share on B and C from .20 to .001 spends three on A and leaves one unused. The constructed paid score falls by .001111 to .287986. This is a cost of wrong assumptions about which omitted answers can be ranked. The ranking of known alternatives before exposure stays fixed. This example cannot identify actual gains or hardware savings.

### 2026-12-11 · Caller and numerical guarantees

Call [fingerprint](../../scripts/discovery/tail_policy.py) with an owner-to-Forecast mapping, the same owners' integer costs, budget tuple and authenticated source receipt hash. Pin that digest before allocating. Pass the same fields and the pinned digest to `allocate`. It verifies exact owner, cost, key, order, coefficient-output bytes, event support, normalization and budget identity. The source receipt must independently bind eligible acquisitions, winner evidence for every key, pre-cut distinct counts, upstream models, family exclusions and the coefficient packet. A caller inventing both the inputs and expected digest can defeat this boundary. No answer, realized ranking or later revision is an input. Prices must be marginal, additive and fixed. All prediction and evidence costs are already incurred. If there is no resource constraint on admitting a key, its correct price is zero. A downstream search or charge dependent on a realized outcome needs a different action forecast.

For each owner normalize the joint binary64 probabilities once, including the unresolved event. Largest remainder rounding maps that law onto 2^40 equally weighted units. The same key retains the same unit count and original log score in both rankings. Missing mass equals the sum of all excluded counts plus unresolved counts. Under exposure only the unresolved counts remain missing. This exactly conserves mass even when a very small probability rounds to zero.

Let d be total variation between normalized and rounded mass and e the magnitude of the raw total's departure from one. With credits in [0,1], d + e bounds absolute expected value error and 2d + e bounds the loss from choosing an optimum under rounded probabilities. The latter follows by evaluating the difference of the two credit vectors in [−1,1]. Both d and e are computed with exact integer arithmetic and rounded up to whole units. Average over all owners, counting zero decision regret when a second action is unavailable. At cost four these bounds were 7.276e−12 and 1.365e−11. A deliberate probability change of 1e−14 reversed which owner paid best while equal rounded counts maintained the original decision. Its exactly evaluated mean loss was 2.498e−15.

The bound refers to binary64 probabilities after exponentiation and the repository's expected tie rule on original log scores. Literal issuance orders ties by canonical key. Literal and expected aggregate scores agree for these equal-mass ties. Near-tied unequal probabilities, prediction errors and wrong prices are outside the numerical guarantee. Empty support, subnormal mass, a below-cutoff shared key, aliases, tied cutoff and malformed or changed inputs have explicit fixtures.
