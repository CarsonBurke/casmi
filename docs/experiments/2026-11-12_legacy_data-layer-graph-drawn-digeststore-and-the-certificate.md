---
date: 2026-11-12
line: legacy
arm: data-layer-graph-drawn-digeststore-and-the-certificate
status: legacy
result: data layer: graph_drawn for 90.8M rows in 27 min at 8 workers, DigestStore 8.6 min and 28.8 vs 1,364 CPU-s; certificate skeleton masks gain 3 leak-closing blocked rows, lose 0; certificate-v1 approved
topics: data-sources, compute-infra
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10945 at b2b89c7b
---
### Data layer: graph_drawn, DigestStore and the certificate skeleton masks (2026-11-12, agent data-core; jobs 19881/19882/19886/19887/19888/19891; `data/tmp/datacore_20261112/{predictions.md,attribution/}`)

graph_drawn (one graph per isomer-store row, 90,821,723 rows, RDKit bond order): 27 min wall at 8 workers (pred
30-40), 36 GB, 0 of 100k sampled rows differ from RDKit's `drawn_graph`; worker CPU unrecorded (<= 3.4 CPU-h, min
2.0). DigestStore (skeleton + identity by sid): 0.97 CPU-h, 8.6 min (pred ~1.0 / ~8), 66,894 RDKit rows, 28.8
CPU-s (was 1,364), 0 duplicate disagreements, peak RSS 11.6 GB (pred 6: chunk copies uncounted); equal to the
interim arrays on all rows and to reach's `db.npy` on its 59.7M. Mask attribution: today's code on the old
skeleton reproduces the live masks byte for byte (code drift 0); the certificate definition gains 3 competitor /
blocked rows (32661968, 32662240, 37653091: tautomers of listed structures that the RDKit skeleton hash split
into separate classes, i.e. leaks under the old masks), loses 0; skels +632 (634 listed decoys RDKit cannot
sanitise, previously hashed to 0 and dropped; they block 0 store rows). Outside the store: 16,586 corpus truths
by identity, 910,195 of 1,858,642 listed candidates by SMILES (both get sids). Switch to tag `certificate-v1`
approved.

