---
date: 2026-12-11
line: discovery
arm: bridge-marginal
status: running
result: unknown
topics: architecture, generation, writer, training-recipe, retrieval-recall, toy
code: src/casmi/v35/bridge_marginal.py, tests/test_v35_bridge_marginal.py
---

## 2026-12-11 · One product can teach every valid two-piece derivation

[Compact reach](2026-12-11_discovery_compact-reach.md) found just three exact keys before nomination on 304 source-held questions. All three require ring closures. Zero of those questions admitted any exact single-bridge path in the existing menus. This is a sharp limit on a vocabulary even with a good local attachment learner. [Bridge supervision](2026-12-11_discovery_bridge-supervision.md) exercised the missing-bond objective on two supplied pieces. [The independent writer](2026-12-11_discovery_free-writer.md) already generates whole graphs. Can a normalized model of generating two parts learn from arbitrary connected product labels without choosing a privileged cleavage or requiring a donor vocabulary?

### Prediction before tests

For every connected synthetic product in the neutral C/N/O domain, reverse all single-bond bridges. A latent event is generating a distinct unordered pair of capped, unmarked components followed by an attachment. Collapse identical input questions, regardless of how many bonds would give that question. Keep endpoint symmetries inside their conditional probability. Sum the product probability over all valid questions. Preserve the probability spent on questions incompatible with this product. Test both external globally normalized pair probabilities for an open writer and a complete finite choice over a blind menu plus an outside event. Only the latter provides an explicit finite loss for missing support. Mark exact misses as probability zero.

Predict a four-carbon straight chain has three single bridges but two distinct questions. With equal product probabilities within each question and a common blind menu containing the two questions and one outside event at equal logits, its probability should be 1/2. The branched product should receive 1/6 and the outside event 1/3. A selected cleavage would undercount, duplicate cuts would overcount. The only recovery from a finite empty menu is the outside event, giving zero exact coverage. A ring or connected product with no single bridges should remain unsupported even under exhaustive pair generation.

Check values, gradients, permutation and exact grouping against tiny independent enumerations. Confirm a missing product cannot change the blind menu and that a competitor's logit remains in the denominator. Exercise repeated products with different support, extreme logits and empty groups. CPU synthetic fixtures through cpujob, 2 CPUs, 3G, 48s per file. Floor ~2 CPU-s, .4 GiB for imports and cached Numba. Forecast 3–11 CPU-s (.0031 CPU-h), .8 GiB resident. No spectra, graph stores, models, held labels, GPU or persistent data. No change to training, search or submission.
