# When should assembly beat the Direct tail?

[Insertion helpers](../../scripts/discovery/insertion_cost.py) · [Exhaustive checks](../../tests/test_discovery_insertion_cost.py) · [Assembly issue contract](../experiments/2026-12-11_discovery_system-assembly.md)

For any two fixed orders, mixture M and tail T, set w = 1/rank at the first occurrence of each metric key through slot 25 and zero elsewhere. The exact expected difference is **Σₖ P(k | evidence) × (w_M(k) − w_T(k))**. This covers shared keys and reranking. Count a shared answer once. Preserve charged gaps and repeat slots when auditing issued lists.

## One new key, Direct order fixed

Let qᵢ be the unconditional probability of Direct key i given both channels, and u = 1 − Σqᵢ. A fresh key has mass p = u × P(key correct | Direct misses, evidence). For a full list, inserting at r instead of keeping Direct costs

    Cᵣ = Σᵢ₌ᵣ…₂₄ qᵢ / (i × (i+1)) + q₂₅ / 25
    Δᵣ = p / r − Cᵣ

[The curve](../../scripts/discovery/insertion_cost.py) returns r × Cᵣ as the break-even p. If this reaches u, strict gain is impossible. A pure append behind 25 changes nothing. Replacing slot 25 pays (p − q₂₅)/25. Moving that offer from r+1 to r adds (p − qᵣ)/(r × (r+1)).

**Worked example.** Take q = (.50, .16, .08, then .005 each at 4–25). Direct covers .85. Assume the new key explains .20 of misses, giving p = .030. The remaining .12 earns zero. Here mixture means ordering by these joint masses while preserving Direct order, and tail means replacing slot 25 with the same offer.

| Insertion rank | Break-even p vs Direct | Expected RR@25 change vs Direct |
|---:|---:|---:|
| 2 | .069167 | −.019583 |
| 3 | .023750 | +.002083 |
| 4 | .005000 | +.006250 |
| 25 | .005000 | +.001000 |

At 4 the equal tail telescopes to .005/4. Promoting to 3 still beats Direct but costs (.080 − .030)/12 versus 4. Mixture at 4 beats tail by **.005250**. These are illustrative orders, with no claim about the ranks a frozen score rule produces.

## What can reverse the comparison?

- **Correlated evidence.** Agreement from related ballots can repeat one signal. If the conditional rescue probability is .10 instead of .20 at fixed q, p falls to .015. Rank 3 now loses to Direct while 4 still gains. With calibrated joint masses, dependence needs no extra term in expected RR.
- **Direct calibration.** For hit probability h and within-hit probabilities dᵢ, use qᵢ = h × dᵢ. At fixed d and rescue rate, raising h both increases displacement cost and shrinks p. Normalizing each channel separately to one obscures both effects.
- **Disjoint support.** For disjoint Direct and fresh menu keys, their answer events are mutually exclusive. Menu masses sum to at most u. For a fixed merge, sum pⱼ/rⱼ over issued new keys and subtract Σᵢ qᵢ × (1/i − w_M(i)). Every evicted key loses its full reward. With 25 incumbents, k distinct insertions evict exactly k. Adding independent single-insertion gains can charge the same eviction twice.

Use `optimal_merge(direct, menu)` on compact, disjoint ordered mappings of up to 25 keys each. Its DP can skip offers, preserve both orders and keep Direct unchanged. Simultaneous menu lower bounds give an exact worst case only when Direct is fixed and all residual mass may lie outside both lists. The [739-owner assembly read](../experiments/2026-12-11_discovery_assembly-rank.md) does not estimate rescue conditional on Direct missing. The [development mix](../validation.md) weights the 607-control mean by .85 and the 238-masked mean by .15. Those weights supply no per-query hit probabilities.
