---
date: 2026-12-12
line: discovery
arm: reaction-supply
status: completed
result: "41724 B4 deployment-only training, 1100 O4 N-free with usable sites. FIT→pooled conditional NLL .8881→.6474, local only .6481, exposure only .8758. Discrimination on 465 shared changed .4860→.5860."
topics: library-matching, inverse, forward-model, instrument-shift
code: scripts/discovery/reaction_memory_supply.py
scratch: data/tmp/discovery_reaction_memory_20261212/
---

## 2026-12-12 · Conditional reaction training diagnostics on supplemental chemistry

Records find 41329, 41331, reaction-transfer and reaction-shift. [Deployment-only measurements](2026-12-12_discovery_atom-measurement-deployment.md), [post-menu target and graph suffix](2026-12-12_discovery_atom-deployment.md), [bridge suffix](2026-12-12_discovery_atom-bridge-store.md), [strict donor estimate](2026-12-12_discovery_reaction-transfer.md), [unanswered problem](2026-12-12_discovery_reaction-shift.md), [idea](../ideas/reaction-memory.md).

Strictly deployment-only internal training diagnostics. Use the B4 signed 70,662-owner supplement and its post-menu assignments, including forced cases, no rival needed for site estimation. All receiving B4 components exclude their entire hashed quarter from donors. No score publication, protected or exposed comparison, evaluation, inference, row-wise outputs, model selection or promotion. FIT-only arm reads only the frozen 41688 conversion of strict 61,952 donor counts and the signed chemistry stores needed for suffix addressing. The [39714 chemistry and recording guard](2026-12-12_discovery_deployment-measurements.md) covers contact with FIT. Scaffolds and differing measured members can still relate.

Use 41672 measured K1 outcomes, including joint missing responses. Internal conditional cross-entropy, empirical donor coverage, and paired discrimination where the highest native same-formula rival offers the same ion partition under a changed R2 environment. Compare FIT alone, B4 alone, both, exposure-only supplement (additional B4 opportunities but FIT-only endpoint rates), local-only supplement (FIT exposure base, pooled local rates), and local-only supplement with B4 donors pooled across acquisition bins within polarity, size and side-fraction. For an acquisition stress test force B4 donor and recipient scan-density or repetition classes to disagree within those fixed bins, condition on polarity and chemistry. Compare retained and forced, rich and sparse, nitrogen-bearing and nitrogen-free ≥4 oxygen. The design is observational and detector/energy remains confounded with chemistry. Report changes by donor availability.

Prediction B4 N-free ≥4 O at least 1,000 usable owners, at least 300 matched. FIT-only R1 donor coverage <.30, combined >.50. Mixture improves site NLL ≥.04 nats over FIT, local-frequency augmentation materially larger than exposure adjustment. Matched direction may improve only slightly with noisy assignments or scarce changed contexts. 3 CPUs 6 GiB 114s cap, predict .011 CPU-h 3.75 GiB mapped RSS/1.8 anonymous. Minimum from 41658 chemistry ~9 CPU-s plus 41329 measurement ~2s plus 41672 counts ~7s, reading one chemistry shard at a time and releasing before measurement. Additional conditioning reuses projected sites and group maps. No GPU. Synthetic frequency exclusion fixture 1 CPU 3 GiB 35s .003 CPU-h/.7 anonymous vs 41685 6s/.65. Keep only aggregate record.

### 2026-12-12 · Site coverage increased, but many owners still unrepresented

41723 passed 7 fixtures incl fold and donor count exclusion, 7s/.62 GiB anonymous. [41724](../../data/tmp/discovery_reaction_memory_20261212/supplement.json) b37d3d6a, 10.77 process CPU-s, 2.65 GiB RSS/1.53 anonymous. 392,696 opportunities across 70,662 B4 targets. Results are solely internal production training summaries.

| Group | Owners | With sites | Sites | R1 FIT→mix | R2 FIT→mix | Site NLL FIT→mix | Shared changed owners | Match accuracy FIT→mix |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| N-bearing | 67550 | 64251 | 379125 | .859→.946 | .591→.765 | .9239→.8417 | 50941 | .6036→.6324 |
| N-free | 3112 | 1427 | 13571 | .322→.903 | .129→.825 | .8797→.6579 | 649 | .5015→.5747 |
| N-free ≥4 O | 2614 | 1100 | 11512 | .279→.913 | .087→.845 | .8881→.6474 | 465 | .4860→.5860 |
| Same, retained | 1711 | 809 | 8872 | .258→.912 | .087→.845 | .8595→.6290 | 388 | .4742→.5889 |
| Same, forced | 903 | 291 | 2640 | .349→.916 | .084→.846 | .9843→.7091 | 77 | .5455→.5714 |

N-free ≥4 O owner-averaged NLL change −.21008 SE .01115 over 824 recording/skeleton families. Internal shared discrimination .4860 SE .0232 vs .5860 SE .0229 on 386 families, ties 44→15. B4 alone .6471 nats and .5935. Exposures added to FIT alone .8758, local counts alone .6481. Local counts pooled over scan repetition and intense-peak density while conditioning on sign, mass and fraction .6685, .6054 discrimination. Restricting added donors to the opposite repetition or density bin .7508 and .5645. Combined model NLL .9247 exposure, .7236 endpoints, .6666 shell one, .6474 shell two. For 7,298 newly supported shell-one events .9081→.6279, 3,207 with FIT support .7692→.5597 and 1,007 unsupported 1.1221→1.0683. Negative mode 8,060 sites .8104→.5683 and positive 3,452 sites 1.0695→.8322. Only .282 of these opportunities had an active side.

Local-specific frequencies carry most improvement. This does not identify a pure chemistry effect. Acquisition conventions may track compounds, and 84.5% R2 support in a small oxygen-rich subset raises the possibility of repetitive series dominating the positive read. Composition blocking is warranted. No inference, evaluation, promotion or score export.
