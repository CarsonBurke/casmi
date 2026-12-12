---
date: 2026-12-12
line: discovery
arm: atom-nested
status: planned
result: unknown
topics: inverse, neural-ranker, instrument-shift, training-recipe
code: scripts/discovery/atom_nested.py
scratch: data/tmp/discovery_atom_nested_20261212/
---

## 2026-12-12: atom-nested (discovery)

[41652](2026-12-12_discovery_atom-weak.md) erasing low-amplitude matches at inference changes W1 by .00038, H1 .00322 and NP500 .00148. Weak ions still participate in learning and all global embeddings and in the competition for total peak influence. [41756](2026-12-12_discovery_atom-repriced.md) mixed K2 .84147 intact and .44498 recovered, harms incumbent. [40362 and correction](2026-12-12_discovery_recurrence-contrast.md) concern windowed rates on repeated fragments. Search conditional weak, peak thinning and scan trajectory found no twin posterior experiment on these inputs. Latent-collision-energy and 2026-11-29 Forward-v5 physics-v3 treat missing energy. Here the signed quadrature carries the measured summary per scan but omits which peaks were seen together.
Learn conditional posterior increments on real observations as they are revealed. Train the same physical classifier twice at shared prices and shared structure embeddings. Keep major peaks above or equal to 1% of sampled maximum and their scan context, then use the full sample. Preserve the common acquisition frame, sample size, threshold and induced sampling of stronger ions. Suppress all information from the weak sampled positions in the first branch after sampling. Learn per-scan contextual interactions including cross-scan mass agreement, comparing within-scan and pooled attention. Recompute visible statistics and ion weights on just the included ions. The logit difference predicts conditional evidence if both posteriors are calibrated. No independence assumption between the two measurements. This conditional ratio need not be incremental over v13 which can itself see low-abundance signals.
Use [41740](2026-12-12_discovery_atom-repriced.md) prices and K2 geometry. Select on joint NLL across 16 passes with the same decay schedule. Predict within schedule RR gain over strong .017 and NLL drop .05. Predict .846 intact .457 recovered. Exposed assessment on exact frozen 15-way slates, compare .25 conditional, full and strong updates with default and no external price. Predict +.002 W1 +.003 H1 +.002 NP500 +.005 prospective +.002 history for conditional, larger full gain prospective, smaller W1. Distinguish coordinate evidence from preserving learned embeddings while suppressing matching only. CPU tests masking and attention, 3G 2 CPUs 38s .003 CPU-h ~1 GiB RSS vs .55 imports. Profile and budget after scan integration.
