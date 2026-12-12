---
date: 2026-12-12
line: discovery
arm: rel-sites
status: running
result: unknown
topics: inverse, architecture, speed
code: scripts/discovery/rel_sites.py, scripts/discovery/rel_sites_profile.py
---

## 2026-12-12 · Preserve attachment neighborhoods at the reader

Records searches for rotation, opt-structure and rooted-ion-credit found [38456](2026-12-12_discovery_structure-envelope.md), [38206](2026-12-11_discovery_rotation-support.md) and [the site proposal](../ideas/rooted-ion-credit.md). Even an answer-assisted choice of weights on the two pooled channels only achieves .27346 on 845 exposed offers. Does the original graph of every candidate admit a cheap direct atom representation, and what is lost through finite width?

Read only the pre-existing drawn cache pinned to the catalogue isomer-store generation. Preserve each atom's local chemistry and its bonded neighbors at 48 sites. Prefer contracting repeated carbon environments for larger structures. Tag merged sites and neighbor overflow. Compare exact representability at 24, 32 and 48 sites using graph sizes, and compare retained neighbors and atom labels with original CSR columns. Before looking up graphs I predict all catalogue rows have usable atom data, at least 97% have at most 48 atoms, over 99% of their bond endpoints can be represented, and 32 atoms loses at least 8% of molecules. These are conditional coverage predictions. The reader's paired rank effect is separate. This diagnostic has no access to answers or held negatives.

Fixture and integration tests via cpujob, 2 CPUs 3 GiB 40s. Predict 4–8 CPU-s (.0023 CPU-h) and .65 GiB process RSS including JIT vs .4 GiB and 1.5s import floor. Profile representative drawing lookups in dense physical windows from the 20,785,817-drawing supplied-composition receiver bank, with sparse group-stratified draws, duplicates and padding. Compare endpoint chemistry and physical order against the columns. No labels. CPU only, 4 CPUs 4 GiB 76s. Expect .003–.009 CPU-h, 2.5 GiB peak RSS including mapped files and .65 GiB anonymous. Import and read floor ~2 CPU-s, .35 GiB plus the touched output and CSR pages. At 384 bytes/drawing and 40 GB/s CPU bandwidth, the 8,848,807-position write floor is .085s before touching source pages. Record the sample density and separate elapsed and CPU costs before extrapolation. No new graph cache or GPU work.
