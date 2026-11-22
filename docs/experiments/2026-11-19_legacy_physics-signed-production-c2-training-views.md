---
date: 2026-11-19
line: legacy
arm: physics-signed-production-c2-training-views
status: legacy
result: infrastructure: 122 of 128 fit bags are fragment- and scan-complete at both depths; measured fragment bank at 128 attempts has 9,060 views, 2.763M edges, 85.8 MB; no fit read
topics: forward-model, data-sources
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 15902 at b2b89c7b
---
### Physics · Signed production c2 training views

Astra's first128 held a fixed 64+64 source split and retained all 65,536
native trajectories. Among the 128 attempted fit bags, both the 128- and
512-attempt prefixes retained the same 122 fragment- and scan-complete
bags, all with at least four distinct c2 negatives. Join each curated
native roster to the sealed R2 joint spelling store by exact SMILES and
metric key. Eight shorter-depth and seven longer-depth rows had no sealed
canonical spelling, including three and two c2 negatives respectively.
Excluding those rows left all 122 bags at both depths, with 1,700 versus
1,712 lists' candidate occurrences and 9,060 versus 9,088 distinct physical
drawing/scan requests. The exact spelling bindings used .040 total scoped
CPU-s and .079 GiB maximum anonymous peak. Astra's combined physical
preparation and publication used 18.58 CPU-s and .575 GiB anonymous.

Build the shared Judge's measured fragment bank at the cheaper 128-attempt
depth. All 9,060 native views were readable and produced 2.763M edges and
444,220 fragment entries. The four packed column streams total 85.8 MB.
Scoped CPU was 3.084 s, anonymous peak .389 GiB and process RSS .931 GiB.
No GPU was used. The formula-disjoint control and simulated training
bindings remain separate inputs to the paired Judge fit.
[Astra prefix read](data/tmp/hardneg_20261120/physics/first128/price.json) ·
[Measured roster receipt](data/tmp/physics_20261119/measured_prefix128/usage.json) ·
[Bank receipt](data/tmp/physics_20261119/measured_prefix128/bank/build.json).

