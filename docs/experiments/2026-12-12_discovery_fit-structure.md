---
date: 2026-12-12
line: discovery
arm: fit-structure
status: running
result: unknown
topics: training-recipe, inverse, dev-panels, eval-protocol
code: scripts/discovery/fit_structure_bank.py, scripts/discovery/fit_structure_train.py, scripts/discovery/fit_structure.py, tests/test_discovery_fit_structure.py
scratch: data/tmp/discovery_fit_structure_20261212/
---

## 2026-12-12 · Does a matched FIT producer still learn with the opposite family's catalogue rows available?

Search for 38515 and 39469 found [the original matched Structure producer](2026-12-12_discovery_rel-oof.md) and [the selection dependency](2026-12-12_discovery_fit-prior-exposure.md). The two donor pools were disjoint in positive families. Their common catalogue sampler removed positives of the recipient family too. Correct the training input to synthetic menus. Neither this dependency nor the refit measures leakage in external evaluation or the public score.

Hold fixed 38515's TRAIN FIT roles, model initialization, physical spectra, composition grouping, owner permutation, optimizer, width partition algorithm, 24 complete passes, PCG64 domains and population weighting rule. A sampler per route receives the complete public catalogue intervals at the supplied formulas plus only its own donor witness slots. Remove just those slots. Preserve the 32-way first draw, then the disjoint rotated draw with explicit wraps. Unsupported formulas emit zero draws. Bind donor identities, support, population weights, all 24 address maps, source digests, nested roles, weights and priors. No held labels in the proposal, no receiver measurements, no protected evaluation data, no prior-model initialization. Score each owner with the replica trained on the opposite fold pair. Independent exact reconstruction and FIT menu generation are separate records.

Predict the 39469 counterfactual exactly, including 54,003,408 unshared comparisons and 15,885 opposite-family contacts. Predict identical ordered physical draws on every unaffected donor formula, identical positive batches and priors, and final sampled training NLL .017–.027 compared with .02062 and .01899. Prediction for independent downstream supplied-formula FIT RR@25 is .469 ± .007 vs .471986. The observed .987 best-wrong exposure ratio offers limited evidence for actual memorization of exclusions. This prediction concerns internal training menus only.

### Admission and floor

CPU through cpujob with two threads. Fixtures 3 GiB and 22s, forecast .001 CPU-h, .9 GiB peak RSS vs .5 GiB imports. Issue both schedules from existing complete FIT catalogue, 4 GiB and 36s, forecast 8–16 CPU-s, 1.5 GiB RSS, 1.2 GiB anonymous. A minimum of one import, 25,124 composition samples and roughly 19M signed ordinal writes, .8 GiB RSS and 3s. Nested source plan forecast .001 CPU-h and 1 GiB RSS vs 1.4s and .8 GiB in 38500. No duplicated structure features. Use the existing packed catalogue, compact ordinals and bounded DMA buffers.

Profile real optimizer, both complete physical roles, two epochs per role, no checkpoint. Verify gathered addresses including boundaries above 2³² bytes. Priority 2 mlq and gpuscope with 2 CPUs, 5 GiB host, 25 GiB device and 40s limit. Forecast 18–30 GPU-s, .007 CPU-h, 3.2 GiB RSS, 2.7 GiB anonymous and 17–24 GiB reserved vs 38506's 13.8s. Minimum includes 36.7 GB physical catalogue stream at ~5 GB/s, 2.4s replay, two roster and projection checks, .4 GB parameters plus optimizer, gradients and 1,152 bytes per distinct drawn row. Forecast full 49–61 GPU-s, .016 CPU-h, 3.8 GiB RSS (controller physical role verification), 2.7 GiB anonymous vs ~30s optimization and one bank read. Revisit after profile.
