---
date: 2026-11-20
line: legacy
arm: d10-fixed-graph-spectrum-interaction-in-f-and-a
status: legacy
result: fixed-graph clean-z donors, 132 queries: F own-minus-donor preference +.330, A -.038, F surplus +.367 [.271,.464]; supports first value-head prototype (5 NP cases only)
topics: forward-model, inverse
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 16827 at b2b89c7b
---
### D10 · Fixed-graph spectrum interaction in F and A (2026-11-20)

Freeze the clean-z archive misses which have T-C dissimilar donors and exact
common support. Match library, domain, adduct, resolution flag and CE mean
within five units. All retained pairs also match ion mode. Donors share the
formula, differ at Morgan Tanimoto <=.30, do not reuse a donor molecule across
queries, and do not match a retained rival key. The direct copy screen applies
the stored mirror peak/mass rule to the selected own/donor row pair. CE means
leave vector-level acquisition differences open. Native corpus row IDs map to
the same wpack2 acquisitions used by A. Each reader uses the same fixed physical
drawings, and the two A conditions use identical tokens.

| Cell | Complete queries | F own − donor preference | A own − donor preference | F surplus |
|:---|---:|---:|---:|---:|
| All | 132 | +.330 | −.038 | +.367 |
| F-readable | 119 | +.378 | −.042 | +.420 |
| Far from training | 128 | +.328 | −.041 | +.369 |
| NP-like | 5 | +.350 | −.100 | +.450 |

All formula-cluster bootstrap interval [.271,.464]. F wins .820 own/.491 donor,
A .472/.509. A's formula mask leaves those fractions unchanged. The arithmetic
score-margin interaction cancels additive per-drawing offsets. Its sign favours
the truth on .748 of 528 pairs for F and .475 for A, with similar values when
small interactions are given half credit. F's positive surplus persists within
both archived rival-role groups, +.329 on T-C's F-top and +.363 on its random-rest
draws. Both roles were conditioned on the T-C F ranking. The result supports the
predeclared first value-head prototype on this roster. Five NP cases supply
weak evidence for NP transport. Crossed scans use native F step 4737 own GPU
views and archived donor CPU views. The T-C numerics bridge is truth-only.

Initial binding used 2.32 CPU-s and .114 GiB anonymous. RSS was 1.36 GiB versus a
.35 GiB forecast. The lookup took the full eligible T-C string set through the
registered native draw index, which touches file-backed hash and key pages before
reducing to 660 physically identical rows. Scope recorded 3.63 GiB file memory
at its anonymous peak. The scorer used 28.58 CPU-s, 1.549 GiB process RSS and
1.038 GiB anonymous, .049/.038 GiB above forecast respectively. The two phases
held mmap F array pages and one batch of repeated A memory/attention tensors
alongside the model. No per-allocation trace is available. The extra summaries
used saved scores. Zero GPU was used.
[Predictions](data/tmp/denovo_crossed_20261120/PREDICTIONS.md) ·
[Parities and scope](data/tmp/denovo_crossed_20261120/result.json) ·
[Rival-role and margin checks](data/tmp/denovo_crossed_20261120/sensitivity.json).

