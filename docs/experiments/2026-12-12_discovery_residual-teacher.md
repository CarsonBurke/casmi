---
date: 2026-12-12
line: discovery
arm: residual-teacher
status: planned
result: unknown
topics: training-recipe, neural-ranker, inverse
code: scripts/discovery/residual_teacher.py
scratch: data/tmp/discovery_residual_teacher_20261212/
---

## 2026-12-12: residual-teacher (discovery)

Search cross-fit triad found [donor-mask](../ideas/donor-mask.md). [41740](2026-12-12_discovery_atom-repriced.md) improves intact .64441→.84147 and withdrawn .27062→.44498. [41773](2026-12-12_discovery_atom-mixedtriad.md) increases to .84568/.46016 yet applying to an incumbent costs .00608 W1. Give the second network a first pass strong enough to make similar errors. Two independent K2 paired event teachers, same 23 real rivals, 12 fixed epochs each. Train on one family half of 67,741 training observations, score every intact, control and withdrawn observation of the other half plus one matched half of validation. No checkpoint choice and no validation gradients. Re-estimate the marginal on included training families only. Family-disjoint promise applies to these readers, with common upstream OOF prices and retrieval unchanged. The first reader can use all responses. A separate output masks physical support below 1% relative abundance, keeping learned embeddings. Use view zero throughout issuance. Predict .814 intact and .39 withdrawn on 4,411 validation (including controls), .80 and .39 out of partition on train. Predict small NLL advantage for keeping weak observations. Each assignment validated against the same examples; never use target to determine family split.
Fixtures 3G host 2 CPUs 34s .003 CPU-h ~1 GiB RSS vs .55 imports. First production fold 96 steps and high water on training, all validation widths example only, from 41740 and 41788, expect ~14 GPU-s .005 CPU-h 3 GiB RSS 2.1 anon vs setup 7s incl shared inputs and ~1s warm updates, 6G host 16 device 2 CPUs 56s. Full estimate follows.
