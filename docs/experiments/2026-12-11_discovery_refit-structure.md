---
date: 2026-12-11
line: discovery
arm: refit-structure
status: running
result: unknown
topics: inverse, eval-protocol, training-recipe, metric-key, shortcut-leakage
code: scripts/discovery/refit_structure.py, tests/test_discovery_refit_structure.py
scratch: data/tmp/discovery_refit_structure_20261211/
---

## 2026-12-11 · Physical training targets for spectrum-to-structure refits

[37883](2026-12-11_board_panel-nested.md) fixes the nested family complements. [37611](2026-12-11_board_panel-allowlist.md) authorizes 88,940 TRAIN owners through 530,024 physical scan pairs. [37681](2026-12-11_board_panel-spectra.md) orders those bags by physical owner and scan. Restrict all source lookups to approved owners before collecting structure fields. Exclude all other owners, all assessment or grade inputs, pre-trained structure encoders, external roles and new parses. A target cache does not confer training authority on an owner outside the current teacher complement. Only matching approved fit rows may supply labels, counts, class frequencies, formula rivals or negatives.

[Member structures](2026-12-11_discovery_member-structures.md) found 11 of 91 close endpoint pairs tied under Morgan radius two. [SpecWorld](2026-11-27_specworld_substructure-v3-families.md) showed that larger neighborhoods and atom-pair presence are available on a second, wider fingerprint scale. [The registry](../data.md) identifies the 2048-bit Morgan CSR and the 4096+2048+1024 count CSR. Neither uses learned parameters. Their concatenation should split most exact same-formula ties, though no fingerprint fully specifies an arbitrary graph.

### Before cache coverage

Read the independently pinned 37611 pairs first. Authenticate the approved structure namespace. Select only those authorized owner IDs before materializing literal SMILES and formula. No corpus gradient roles or archived OOF packs. Inspect exact literal hits and nonempty lengths in morgan_cache and inverse.fingerprint.fp_cache via the read-only found and arrays interfaces. Predict 100% Morgan coverage, >99% radius-three/atom-pair coverage, less than 0.1% invalid or charged formula literals. Fail closed on a missing owner or unresolved target. No reads of owner identities or unapproved scans outside this filter. No report of owner identities.

This needs one authorized key projection and two sparse index lookups. Estimate .7 CPU-s and .18 GiB anonymous minimum. Forecast 1.3–9 CPU-s (.0025 CPU-h) and .9 GiB RSS plus read-only index pages. cpujob 2 CPUs / 4 GiB / 38s. CPU only, zero GPU. Synthetic consumption checks via cpujob 2 CPUs / 3 GiB / 35s, minimum .6 CPU-s / .16 GiB for imports and tiny fixtures, forecast 1–7 CPU-s (.002 CPU-h) and .52 GiB RSS. Build budget and independently trusted owner→target bindings follow coverage.
