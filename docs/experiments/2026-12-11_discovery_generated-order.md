---
date: 2026-12-11
line: discovery
arm: generated-order
status: planned
result: unknown
topics: writer, generation, decision-layer-2q, eval-protocol
code: scripts/discovery/generated_order.py
scratch: data/tmp/discovery_generated_order_20261211
---

## 2026-12-11 · Frozen score order within generated positions

### Registration after 37803, before this order is graded

[37789 and 37803](2026-12-11_discovery_origin-density.md) held catalogue/generated probability mass fixed. Generated-only reweighting G preserved every catalogue logit, but changed 21 member ranks by moving generated rivals. Four of five rescued firsts changed the identity of a generated winner. [Earlier historical work](2026-12-11_discovery_edit-transfer.md) distinguished generated order from odds. Searching 37789 with position allocation found no preceding test of [this policy](../ideas/generated-order.md). [37804](2026-12-11_discovery_uniform-grade.md) finds substantial sensitivity to the selected spelling. This test inherits that limitation.

**One intervention.** Freeze [37789](../../data/tmp/discovery_origin_density_20261211/receipt.json) and [37803](../../data/tmp/discovery_origin_density_20261211/frozen_parts.json), authenticated through the same code and release. No new proposal, likelihood, data, fit, adaptive policy choice, promotion or protected read. Construct the complete ordered Direct list D by descending original score with ascending canonical key on ties. Keep every catalogue position with its original key. In generated positions only, install generated keys sorted by the already fitted 37789 raw N ordering, also breaking ties by ascending key. Include all candidates, including below position 25 and every generated key with unchanged logit due to unavailable spelling. Call this S. Every key inherits the Direct score at its new position. Treat the explicit assignment as the issued order, since sorting the new score-key pairs from scratch could alter catalogue positions on exact ties. Report any such discrepancy and any difference between literal reciprocal rank and expectation under the canonical relative tie rule. Validate original orders, every source position, catalogue key, mass, score multiset and canonical identity. Identity when the ordering evidence is Direct itself.

Primary S−D expected canonical RR@25 on the 839 known-contact-family exclusions under whole-library transfer weighted .85 members / .15 masked. Also grade full 845 and original five-family-fold comparisons. Secondary S−G and S−B (the generated-only and two-source frozen likelihood updates), with G−D and B−D as controls. Use 8,192 paired draws of merged families per population, pointwise intervals for cells with at least 20 families, simultaneous exact intervals over all ten contrasts across both split types per population. Grade exposures, absent answers, writer-exclusive, shared NP, all original diagnostic groups and the small subset of members with generated answers separately. Gross changes, first and paid saves and losses. Source probabilities are the original group softmax shares before truncation, conditional on a retained answer and additionally with Direct's learned outside score on nonfallback owners. They express the scorer's beliefs. Count how often the first slot is generated, how many such slots are paid, and the theoretical upper bound from placing any retained generated answer into the best available generated slot on its owner's list. This oracle uses the answer only in the external judge. Missing targets stay zero, catalogue targets keep their exact position. Compute canonical expected and literal bounds. No target in the issuer. The small member subset is the only possible source of member rank movement.

**Lead's point forecasts** on 839 held libraries, separate from interval evidence. Δ+.0019 exact, +.0127 masked, exactly zero on members with 95% confidence for absolute change below .0001. Seventeen of 31 writer-only RR gains and zero new writer-only firsts. 80% chance of at least +.005 masked. These are post-37803 forecasts. Assessment remains exploratory on reused exposed populations. No inference of leaderboard gains.

**Resources.** Reconstruct the frozen signed scores once, one-pass grouped sorting and scoring per variant, no fitting. [37803](2026-12-11_discovery_origin-density.md) required 3.64 CPU-s. Forecast 3–10 CPU-s, .9 GiB peak RSS vs ~2 CPU-s and .65 GiB for authenticated controls, sort and family statistics. CPUjob 2 CPUs 3G 31s. Separate synthetic tests under a single cpujob with 1 CPU 2G 25s, .8–4 CPU-s, .4 GiB peak against .6 CPU-s and .2 GiB import floor. Zero GPU. Persist one aggregate only.
