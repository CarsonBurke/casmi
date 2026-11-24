---
date: 2026-11-11
line: legacy
arm: featurisation-and-generator-cost-changes-before-s0
status: legacy
result: decision to graph rows as the store drawing, not canonical tautomer: 0.26-0.39 vs 6.1-8.4 ms/row (7-10 vs 150-210 core-h for the full pack), graphs identical for 93.6%; generator row builder 0.62 -> 0.113 CPU-s per owner
topics: speed, generation
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10508 at b2b89c7b
---
### Featurisation and generator cost changes before s0 (2026-11-11; lead decision, measurements by e2s-serve, e2s-build, e2s-reach)

Decision: database rows are graphed as the store's stored drawing ("drawn"), not the metric's canonical tautomer;
generated rows as coupled by the generator; the truth as its store row's drawing when the store holds it. Identity
(labels, masks, dedup of the output) stays on exact metric keys. No checkpoint is trained on canonical graphs.
- Store sample (3,000-6,000 representatives across the mass range, three samples; e2s-serve): canonical graph
  6.1-8.4 ms/row (under 300 Da 1.2 ms, 450-600 13.6, over 800 94; rows with >= 20 tautomers are 5.3 % of rows and
  82 % of the time), drawn 0.26-0.39 ms/row; graphs identical for 93.6 % (3,730 of 3,984). The store kept metric
  keys for 3,045,218 of 90,821,723 rows only. Full pack: 150-210 core-hours canonical, 7-10 drawn; about 23 GB.
- One-edit generated rows (300; e2s-build): 14.91 ms/row canonical (median 1.76, max 760) against 0.36 drawn.
  Job 19590 (canonical graphing) cancelled with about 70 core-hours left; drawn index about 1.9 core-hours.
- Generator (12,776 products of 150 library owners; e2s-reach): metric canonical tautomer 9-12 ms mean per product
  (median 1.5, p99 384), about 90 % of product cost. Product as coupled is the canonical tautomer for .955 (.978 on
  a 300-owner sample); plain InChIKey equals the metric key for .974. A product's skeleton hash is unique against
  other products, owner and same-formula database rows for .843, so the exact key is computed for the rest only.
  Rejected: capped enumeration (cap 64 exact for .977 at 1.4x; cap 16 drops .09), screening by seed cost (loses 11
  of 91 truths). Row builder 0.62 -> 0.113 CPU-s per owner with seed cuts made once (630k distinct seeds, about
  4 CPU-h); 74 rows per owner; made .54 of owners; rows in a database .044. Serving: about 1.1 ms per product.
Unmeasured: the effect on ranking of seeing a non-canonical tautomer for a few percent of rows (no canonical-graph
checkpoint will exist to compare against). Test set: all 400 visible masses are 246-439 Da.
Kaggle limits read from current docs (e2s-serve): 200 GB per dataset, T4 x2 session 4 cores / 29 GB RAM,
/kaggle/working 20 GB, GPU notebook <= 9 h, internet off. Visible test at 10 ppm: 13,402 (query, formula) cells,
4.0M unique structures, median 10,439 rows per query; truth within 10 ppm e180 1000/1000, np 250/250, pub 92.9 %.

